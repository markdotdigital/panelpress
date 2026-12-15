"""Tests for RunPod Serverless adapter and hardened OpenAI-compatible Cloud Image adapter."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from panelpress.adapters.base import AdapterInpaintRequest, AdapterRenderRequest
from panelpress.adapters.openai_image import OpenAIImageAdapter
from panelpress.adapters.runpod_serverless import (
    RUNPOD_PUBLIC_IMAGE_MODELS,
    RunPodServerlessAdapter,
)
from panelpress.app import create_app
from panelpress.charsheet_kit import classify_charsheet_model
from panelpress.models import EngineConfig


def _png_bytes(color: tuple[int, int, int] = (200, 40, 80), size: tuple[int, int] = (128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeHttpResp:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def test_engine_config_validates_runpod_serverless_constraints() -> None:
    eng = EngineConfig(
        id="runpod-serverless",
        name="RunPod Serverless",
        role="image",
        adapter="runpod_serverless",
        endpoint="https://api.runpod.ai/v2",
        api_key_env="RUNPOD_API_KEY",
        default_model="qwen-image-t2i",
    )
    assert eng.adapter == "runpod_serverless"
    assert eng.role == "image"

    with pytest.raises(ValidationError):
        EngineConfig(
            id="bad-role",
            name="Bad Role",
            role="writer",
            adapter="runpod_serverless",
            endpoint="https://api.runpod.ai/v2",
        )

    with pytest.raises(ValidationError):
        EngineConfig(
            id="bad-endpoint",
            name="Bad Endpoint",
            role="image",
            adapter="runpod_serverless",
            endpoint="   ",
        )


def test_runpod_serverless_probe_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = RunPodServerlessAdapter()
    eng_hub = EngineConfig(
        id="rp-hub",
        name="RunPod Hub",
        role="image",
        adapter="runpod_serverless",
        endpoint="https://api.runpod.ai/v2",
        api_key_env="TEST_RUNPOD_KEY",
        default_model="qwen-image-t2i",
    )

    # 1. Missing API key fails fast offline without network calls
    monkeypatch.delenv("TEST_RUNPOD_KEY", raising=False)
    missing_probe = adapter.probe(eng_hub)
    assert missing_probe.status == "offline"
    assert missing_probe.online is False
    assert "TEST_RUNPOD_KEY" in (missing_probe.error or "")

    # 2. Public hub validates key via GraphQL at zero credit cost and exposes curated 5 models
    calls: list[dict[str, Any]] = []

    def _fake_urlopen_ok(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        raw_body = req.data.decode("utf-8") if req.data else None
        calls.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": json.loads(raw_body) if raw_body else None,
            }
        )
        if req.full_url == "https://api.runpod.io/graphql":
            return _FakeHttpResp(json.dumps({"data": {"myself": {"id": "usr_123"}}}).encode("utf-8"))
        if req.full_url == "https://api.runpod.ai/v2/custom-worker-99/health":
            return _FakeHttpResp(
                json.dumps({"jobs": {"completed": 4, "inQueue": 0}, "workers": {"ready": 1}}).encode("utf-8")
            )
        raise AssertionError(f"Unexpected probe URL: {req.full_url}")

    monkeypatch.setenv("TEST_RUNPOD_KEY", "rp_test_secret_value")
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_ok)

    online_probe = adapter.probe(eng_hub)
    assert online_probe.status == "online"
    assert online_probe.online is True
    assert online_probe.active_model == "qwen-image-t2i"
    assert online_probe.models == list(RUNPOD_PUBLIC_IMAGE_MODELS)
    assert calls[0]["url"] == "https://api.runpod.io/graphql"
    assert calls[0]["headers"]["authorization"] == "Bearer rp_test_secret_value"

    # 3. Custom endpoint probes /health directly
    eng_custom = EngineConfig(
        id="rp-custom",
        name="RunPod Custom",
        role="image",
        adapter="runpod_serverless",
        endpoint="https://api.runpod.ai/v2/custom-worker-99/runsync",
        api_key_env="TEST_RUNPOD_KEY",
    )
    custom_probe = adapter.probe(eng_custom)
    assert custom_probe.status == "online"
    assert custom_probe.online is True
    assert custom_probe.active_model == "custom-worker-99"
    assert custom_probe.details["mode"] == "custom_endpoint"

    # 4. GraphQL error marks probe offline
    def _fake_urlopen_bad_key(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del req, timeout
        return _FakeHttpResp(json.dumps({"errors": [{"message": "Unauthorized"}]}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_bad_key)
    rejected_probe = adapter.probe(eng_hub)
    assert rejected_probe.status == "offline"
    assert rejected_probe.online is False
    assert "rejected" in (rejected_probe.error or "").lower()


def test_runpod_serverless_render_autoroute_polling_and_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = RunPodServerlessAdapter()
    eng = EngineConfig(
        id="rp-hub",
        name="RunPod Hub",
        role="image",
        adapter="runpod_serverless",
        endpoint="https://api.runpod.ai/v2",
        api_key_env="TEST_RUNPOD_KEY",
        default_model="qwen-image-t2i",
    )
    monkeypatch.setenv("TEST_RUNPOD_KEY", "rp_test_secret_value")

    raw_png = _png_bytes((220, 30, 50), size=(64, 64))
    b64_png = base64.b64encode(raw_png).decode("ascii")
    ref_file = tmp_path / "hero_ref.png"
    ref_file.write_bytes(_png_bytes((10, 120, 210), size=(64, 64)))

    # Part A: direct COMPLETED + auto-routing qwen-image-t2i -> qwen-image-edit when ref present
    seen_calls: list[dict[str, Any]] = []

    def _fake_autoroute(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        raw_body = req.data.decode("utf-8") if req.data else None
        seen_calls.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": json.loads(raw_body) if raw_body else None,
            }
        )
        return _FakeHttpResp(
            json.dumps(
                {
                    "id": "job_fast_1",
                    "status": "COMPLETED",
                    "output": {"image": f"data:image/png;base64,{b64_png}"},
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_autoroute)
    out_a = tmp_path / "out_a.png"
    res_a = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="ren_a",
            out_path=out_a,
            width=832,
            height=1216,
            chunks=("Hero", "red coat", "", ""),
            prompt="Full body character side profile.",
            model="qwen-image-t2i",
            reference_images=[ref_file],
        ),
    )
    assert out_a.is_file()
    with Image.open(out_a) as im_a:
        assert im_a.size == (832, 1216)
    assert res_a.model == "qwen-image-edit-2511"
    assert res_a.metadata["routed_model"] == "qwen-image-edit-2511"
    assert seen_calls[0]["url"] == "https://api.runpod.ai/v2/qwen-image-edit-2511/runsync"
    sent_inp = seen_calls[0]["body"]["input"]
    assert sent_inp["size"] == "1024*1280"
    assert isinstance(sent_inp["images"], list) and len(sent_inp["images"]) == 1
    assert str(sent_inp["images"][0]).startswith("data:image/png;base64,")
    assert "image" not in sent_inp

    # Part B: IN_QUEUE -> /status/{id} -> external CDN download WITHOUT Authorization leak
    poll_calls: list[dict[str, Any]] = []
    status_seq = iter(
        [
            {"id": "job_poll_2", "status": "IN_PROGRESS"},
            {
                "id": "job_poll_2",
                "status": "COMPLETED",
                "output": {"result": "https://cdn.example.invalid/signed/result.png"},
            },
        ]
    )

    def _fake_polling(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        poll_calls.append({"url": req.full_url, "method": req.get_method(), "headers": headers})
        if req.full_url == "https://api.runpod.ai/v2/qwen-image-t2i/runsync":
            return _FakeHttpResp(json.dumps({"id": "job_poll_2", "status": "IN_QUEUE"}).encode("utf-8"))
        if req.full_url == "https://api.runpod.ai/v2/qwen-image-t2i/status/job_poll_2":
            return _FakeHttpResp(json.dumps(next(status_seq)).encode("utf-8"))
        if req.full_url == "https://cdn.example.invalid/signed/result.png":
            assert "authorization" not in headers
            return _FakeHttpResp(_png_bytes((40, 200, 120), size=(256, 256)))
        raise AssertionError(f"Unexpected polling URL: {req.full_url}")

    monkeypatch.setattr("urllib.request.urlopen", _fake_polling)
    monkeypatch.setattr("panelpress.adapters.runpod_serverless.time.sleep", lambda _s: None)
    signposts: list[dict[str, Any]] = []
    out_b = tmp_path / "out_b.png"
    res_b = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j2",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="ren_b",
            out_path=out_b,
            width=768,
            height=768,
            chunks=("Hero", "", "", ""),
            prompt="Front portrait",
            model="qwen-image-t2i",
        ),
        emit_event=lambda _ev, payload: signposts.append(payload),
    )
    assert res_b.model == "qwen-image-t2i"
    assert out_b.is_file()
    assert [c["url"] for c in poll_calls] == [
        "https://api.runpod.ai/v2/qwen-image-t2i/runsync",
        "https://api.runpod.ai/v2/qwen-image-t2i/status/job_poll_2",
        "https://api.runpod.ai/v2/qwen-image-t2i/status/job_poll_2",
        "https://cdn.example.invalid/signed/result.png",
    ]
    assert any(sp.get("stage") == "in_progress" for sp in signposts)

    # Part C: cancel_event aborts polling and sends best-effort /cancel/{id}
    cancel_evt = threading.Event()
    cancel_urls: list[str] = []

    def _fake_cancel(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        cancel_urls.append(req.full_url)
        if req.full_url.endswith("/runsync"):
            cancel_evt.set()
            return _FakeHttpResp(json.dumps({"id": "job_cancel_3", "status": "IN_QUEUE"}).encode("utf-8"))
        return _FakeHttpResp(json.dumps({"status": "CANCELLED"}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_cancel)
    with pytest.raises(RuntimeError, match="cancelled"):
        adapter.render_panel(
            eng,
            AdapterRenderRequest(
                job_id="j3",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1",
                render_id="ren_c",
                out_path=tmp_path / "out_c.png",
                width=768,
                height=768,
                chunks=("Hero", "", "", ""),
                prompt="Front portrait",
                cancel_event=cancel_evt,
            ),
        )
    assert "https://api.runpod.ai/v2/qwen-image-t2i/cancel/job_cancel_3" in cancel_urls


def test_runpod_serverless_charsheet_turnaround_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\n"
        "engines:\n"
        "  - id: runpod-serverless\n"
        "    name: RunPod Serverless\n"
        "    role: image\n"
        "    adapter: runpod_serverless\n"
        '    endpoint: "https://api.runpod.ai/v2"\n'
        "    api_key_env: TEST_RUNPOD_KEY\n"
        '    default_model: "qwen-image-t2i"\n'
        "    enabled: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_RUNPOD_KEY", "rp_test_secret_value")

    # Ensure custom endpoint classifies cleanly as cloud_image usable + supports_reference
    custom_caps = classify_charsheet_model("custom-ep-99", "runpod_serverless")
    assert custom_caps["family"] == "cloud_image"
    assert custom_caps["sufficiency"] == "usable"
    assert custom_caps["supports_reference"] is True

    dispatched_urls: list[str] = []
    white_side_png = base64.b64encode(_png_bytes((245, 245, 245), size=(640, 1024))).decode("ascii")

    def _fake_runpod(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        dispatched_urls.append(req.full_url)
        if req.full_url == "https://api.runpod.io/graphql":
            return _FakeHttpResp(json.dumps({"data": {"myself": {"id": "usr_1"}}}).encode("utf-8"))
        return _FakeHttpResp(
            json.dumps({"id": "rp_turn_1", "status": "COMPLETED", "output": {"image": white_side_png}}).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_runpod)

    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        c_resp = client.post(
            "/api/projects",
            json={"title": "Cloud Noir", "slug": "cloud-noir", "default_image_engine_id": "runpod-serverless"},
        )
        assert c_resp.status_code == 201

        cast_resp = client.patch(
            "/api/projects/cloud-noir",
            json={
                "cast": {
                    "jessica_noir": {
                        "id": "jessica_noir",
                        "name": "Jessica Noir",
                        "canonical_hair_lock": "auburn wavy hair",
                        "default_wardrobe": "crimson evening gown",
                    }
                }
            },
        )
        assert cast_resp.status_code == 200, cast_resp.text
        profile_id = "jessica_noir"

        # Hero front portrait rendered via qwen-image-t2i
        sheet_resp = client.post(
            f"/api/projects/cloud-noir/cast/{profile_id}/sheet",
            json={"generate": True, "engine_id": "runpod-serverless", "sheet_layout": "portrait"},
        )
        assert sheet_resp.status_code == 200, sheet_resp.text
        assert sheet_resp.json()["model"] == "qwen-image-t2i"
        hero_rel = sheet_resp.json()["sheet_path"]

        # 2-stage 3-view turnaround auto-discovers runpod-serverless (flux-1-kontext-dev) cleanly
        turn_resp = client.post(
            f"/api/projects/cloud-noir/cast/{profile_id}/sheet/turnaround",
            json={"hero_image_path": hero_rel},
        )
        assert turn_resp.status_code == 200, turn_resp.text
        t_data = turn_resp.json()
        turn_path = tmp_path / "projects" / "cloud-noir" / t_data["sheet_path"]
        assert turn_path.is_file()
        with Image.open(turn_path) as st_im:
            assert st_im.size == (1920, 1024)

        # Explicitly selecting qwen-image-t2i for turnaround auto-routes to qwen-image-edit-2511
        turn_qwen_resp = client.post(
            f"/api/projects/cloud-noir/cast/{profile_id}/sheet/turnaround",
            json={
                "hero_image_path": hero_rel,
                "engine_id": "runpod-serverless",
                "model": "qwen-image-t2i",
            },
        )
        assert turn_qwen_resp.status_code == 200, turn_qwen_resp.text

    assert "https://api.runpod.ai/v2/qwen-image-t2i/runsync" in dispatched_urls
    assert dispatched_urls.count("https://api.runpod.ai/v2/black-forest-labs-flux-1-kontext-dev/runsync") == 2
    assert dispatched_urls.count("https://api.runpod.ai/v2/qwen-image-edit-2511/runsync") == 2


def test_openai_image_hardened_native_openai_and_inpaint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = OpenAIImageAdapter()
    monkeypatch.setenv("OPENAI_TEST_KEY", "sk-openai-test")

    out_b64 = base64.b64encode(_png_bytes((60, 140, 220), size=(64, 64))).decode("ascii")
    ref_path = tmp_path / "ref.png"
    ref_path.write_bytes(_png_bytes((210, 80, 90), size=(64, 64)))
    mask_path = tmp_path / "mask.png"
    Image.new("RGBA", (128, 128), (255, 255, 255, 255)).save(mask_path, format="PNG")

    captured: list[dict[str, Any]] = []

    def _fake_openai(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        captured.append(
            {
                "url": req.full_url,
                "headers": headers,
                "raw_body": req.data or b"",
            }
        )
        return _FakeHttpResp(json.dumps({"data": [{"b64_json": out_b64}]}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_openai)

    native_eng = EngineConfig(
        id="openai-cloud",
        name="OpenAI Image",
        role="image",
        adapter="openai_image",
        endpoint="https://api.openai.com/v1",
        api_key_env="OPENAI_TEST_KEY",
        default_model="gpt-image-1",
    )

    # 1. Native gpt-image-1 T2I snaps 832x1216 -> 1024x1536 and omits negative_prompt, seed, response_format
    out_t2i = tmp_path / "native_t2i.png"
    adapter.render_panel(
        native_eng,
        AdapterRenderRequest(
            job_id="oj1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="oren1",
            out_path=out_t2i,
            width=832,
            height=1216,
            chunks=("Detective", "trenchcoat", "", ""),
            prompt="Film noir detective",
            negative_prompt="bad hands, blur",
            seed=4242,
        ),
    )
    assert out_t2i.is_file()
    with Image.open(out_t2i) as im1:
        assert im1.size == (832, 1216)

    req1_json = json.loads(captured[0]["raw_body"].decode("utf-8"))
    assert captured[0]["url"] == "https://api.openai.com/v1/images/generations"
    assert req1_json["size"] == "1024x1536"
    assert req1_json["model"] == "gpt-image-1"
    assert "negative_prompt" not in req1_json
    assert "seed" not in req1_json
    assert "response_format" not in req1_json

    # 2. Native gpt-image-1 with reference_images sends multipart/form-data to /v1/images/edits
    out_ref = tmp_path / "native_ref.png"
    adapter.render_panel(
        native_eng,
        AdapterRenderRequest(
            job_id="oj2",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="oren2",
            out_path=out_ref,
            width=1280,
            height=768,
            chunks=("Detective", "trenchcoat", "", ""),
            prompt="Side profile matching reference",
            reference_images=[ref_path],
        ),
    )
    assert out_ref.is_file()
    assert captured[1]["url"] == "https://api.openai.com/v1/images/edits"
    assert str(captured[1]["headers"]["content-type"]).startswith("multipart/form-data; boundary=")
    assert b'name="image"; filename="ref_0.png"' in captured[1]["raw_body"]
    assert b"1536x1024" in captured[1]["raw_body"]

    # 3. Native gpt-image-1 inpaint sends multipart/form-data to /v1/images/edits with image + mask
    out_inp = tmp_path / "native_inp.png"
    res_inp = adapter.inpaint_panel(
        native_eng,
        AdapterInpaintRequest(
            job_id="oj3",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="oren3",
            out_path=out_inp,
            init_image_path=ref_path,
            mask_path=mask_path,
            is_masked=True,
            width=1024,
            height=1024,
            chunks=("Detective", "", "", ""),
            prompt="Fix fedora brim",
        ),
    )
    assert res_inp.is_inpaint is True
    assert out_inp.is_file()
    assert captured[2]["url"] == "https://api.openai.com/v1/images/edits"
    assert b'name="image"; filename="init.png"' in captured[2]["raw_body"]
    assert b'name="mask"; filename="mask.png"' in captured[2]["raw_body"]

    # 4. RunPod / vLLM-Omni external CDN image URL download should NOT leak Authorization header
    def _fake_compat_url(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        if req.full_url == "https://pod.example.invalid/v1/images/generations":
            body = json.loads(req.data.decode("utf-8"))
            assert body["negative_prompt"] == "blurry"
            assert body["seed"] == 77
            assert body["size"] == "768x768"
            return _FakeHttpResp(
                json.dumps({"data": [{"url": "https://cdn.example.invalid/img/out.png"}]}).encode("utf-8")
            )
        if req.full_url == "https://cdn.example.invalid/img/out.png":
            assert "authorization" not in headers
            return _FakeHttpResp(_png_bytes((20, 40, 60), size=(768, 768)))
        raise urllib.error.HTTPError(req.full_url, 404, "Not found", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", _fake_compat_url)
    compat_eng = EngineConfig(
        id="compat-pod",
        name="RunPod Pod",
        role="image",
        adapter="openai_image",
        endpoint="https://pod.example.invalid/v1",
        api_key_env="OPENAI_TEST_KEY",
        default_model="Qwen/Qwen-Image-2.1",
    )
    out_compat = tmp_path / "compat.png"
    adapter.render_panel(
        compat_eng,
        AdapterRenderRequest(
            job_id="oj4",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="oren4",
            out_path=out_compat,
            width=768,
            height=768,
            chunks=("Detective", "", "", ""),
            prompt="Rainy alley",
            negative_prompt="blurry",
            seed=77,
        ),
    )
    assert out_compat.is_file()


def test_cloud_adapters_preserve_aspect_ratio_no_circle_stretch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from PIL import ImageDraw

    from panelpress.adapters.runpod_serverless import _snap_qwen_edit_2511_size

    assert _snap_qwen_edit_2511_size(1024, 640) == "1536*1080"
    assert _snap_qwen_edit_2511_size(832, 1216) == "1024*1280"
    assert _snap_qwen_edit_2511_size(1024, 960) == "1024*1024"

    # Upstream returns 832x1216 portrait containing an exact circle of radius 120.
    src_im = Image.new("RGB", (832, 1216), (0, 0, 0))
    draw = ImageDraw.Draw(src_im)
    draw.ellipse([416 - 120, 608 - 120, 416 + 120, 608 + 120], fill=(255, 255, 255))
    buf = io.BytesIO()
    src_im.save(buf, format="PNG")
    circle_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    ref_file = tmp_path / "hero.png"
    ref_file.write_bytes(_png_bytes((200, 50, 50), size=(832, 1216)))

    def _assert_circle_undistorted(out_file: Path) -> None:
        with Image.open(out_file) as im:
            assert im.size == (1024, 640)
            bbox = im.convert("L").point(lambda p: 255 if p > 128 else 0).getbbox()
            assert bbox is not None
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            assert 0.92 <= (bw / float(bh)) <= 1.08, f"Expected circular ratio, got {bw}x{bh}"

    # 1. RunPodServerlessAdapter routes 1024x640 -> qwen-image-edit-2511 (1536*1080) & ImageOps.fit
    rp_sizes: list[str] = []

    def _fake_rp(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        rp_sizes.append(str(body["input"]["size"]))
        return _FakeHttpResp(
            json.dumps({"id": "rp_circle", "status": "COMPLETED", "output": {"image": circle_b64}}).encode("utf-8")
        )

    monkeypatch.setenv("TEST_RUNPOD_KEY", "rp_test_secret_value")
    monkeypatch.setattr("urllib.request.urlopen", _fake_rp)
    rp_eng = EngineConfig(
        id="rp-hub",
        name="RunPod Hub",
        role="image",
        adapter="runpod_serverless",
        endpoint="https://api.runpod.ai/v2",
        api_key_env="TEST_RUNPOD_KEY",
        default_model="qwen-image-t2i",
    )
    rp_out = tmp_path / "rp_landscape.png"
    RunPodServerlessAdapter().render_panel(
        rp_eng,
        AdapterRenderRequest(
            job_id="rc1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="ren_rc1",
            out_path=rp_out,
            width=1024,
            height=640,
            crop_center=(0.5, 0.5),
            chunks=("Hero", "", "", ""),
            prompt="Wide shot",
            model="qwen-image-t2i",
            reference_images=[ref_file],
        ),
    )
    assert rp_sizes == ["1536*1080"]
    _assert_circle_undistorted(rp_out)

    # 2. OpenAIImageAdapter preserves circle geometry when upstream returns 832x1216 for 1024x640
    def _fake_oa(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del req, timeout
        return _FakeHttpResp(json.dumps({"data": [{"b64_json": circle_b64}]}).encode("utf-8"))

    monkeypatch.setenv("OPENAI_TEST_KEY", "sk-openai-test")
    monkeypatch.setattr("urllib.request.urlopen", _fake_oa)
    oa_eng = EngineConfig(
        id="oa-img",
        name="OpenAI Image",
        role="image",
        adapter="openai_image",
        endpoint="https://api.openai.com/v1",
        api_key_env="OPENAI_TEST_KEY",
        default_model="gpt-image-1",
    )
    oa_out = tmp_path / "oa_landscape.png"
    OpenAIImageAdapter().render_panel(
        oa_eng,
        AdapterRenderRequest(
            job_id="rc2",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="ren_rc2",
            out_path=oa_out,
            width=1024,
            height=640,
            crop_center=(0.5, 0.5),
            chunks=("Hero", "", "", ""),
            prompt="Wide shot",
        ),
    )
    _assert_circle_undistorted(oa_out)


def test_runpod_cloud_spend_lease_and_pod_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\n"
        "engines:\n"
        "  - id: runpod-serverless\n"
        "    name: RunPod Serverless\n"
        "    role: image\n"
        "    adapter: runpod_serverless\n"
        '    endpoint: "https://api.runpod.ai/v2"\n'
        "    api_key_env: TEST_RUNPOD_KEY\n"
        '    default_model: "qwen-image-t2i"\n'
        "    enabled: true\n"
        "    guard_policy:\n"
        "      require_human_approval: true\n"
        "      require_ac: false\n"
        "      require_lid_open: false\n"
        "      min_free_gb: 0.0\n"
        "      safety_margin_gb: 0.0\n"
        "      max_lease_minutes: 240\n"
        "  - id: runpod-pod\n"
        "    name: RunPod Dedicated Pod\n"
        "    role: image\n"
        "    adapter: runpod_serverless\n"
        '    endpoint: "https://api.runpod.ai/v2/custom-pod-ep"\n'
        "    api_key_env: TEST_RUNPOD_KEY\n"
        "    enabled: true\n"
        "    extra:\n"
        '      runpod_pod_id: "pod_abc123"\n'
        "    guard_policy:\n"
        "      require_human_approval: true\n"
        "      require_ac: false\n"
        "      require_lid_open: false\n"
        "      min_free_gb: 0.0\n"
        "      safety_margin_gb: 0.0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_RUNPOD_KEY", "rp_test_secret_value")

    out_png = base64.b64encode(_png_bytes((120, 40, 180), size=(1024, 640))).decode("ascii")
    gql_mutations: list[str] = []

    def _fake_cloud(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        if req.full_url == "https://api.runpod.io/graphql":
            payload = json.loads(req.data.decode("utf-8"))
            q = str(payload.get("query") or "")
            if "podResume" in q:
                gql_mutations.append("podResume")
                return _FakeHttpResp(
                    json.dumps({"data": {"podResume": {"id": "pod_abc123", "desiredStatus": "RUNNING"}}}).encode("utf-8")
                )
            if "podStop" in q:
                gql_mutations.append("podStop")
                return _FakeHttpResp(
                    json.dumps({"data": {"podStop": {"id": "pod_abc123", "desiredStatus": "EXITED"}}}).encode("utf-8")
                )
            if "podTerminate" in q:
                gql_mutations.append("podTerminate")
                return _FakeHttpResp(json.dumps({"data": {"podTerminate": None}}).encode("utf-8"))
            return _FakeHttpResp(json.dumps({"data": {"myself": {"id": "usr_1"}}}).encode("utf-8"))
        if req.full_url.endswith("/health"):
            return _FakeHttpResp(json.dumps({"workers": {"ready": 1}}).encode("utf-8"))
        return _FakeHttpResp(
            json.dumps({"id": "rp_lease_1", "status": "COMPLETED", "output": {"image": out_png}}).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_cloud)

    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        # 1. Serverless probe passes cloud eligibility and reports approval_needed
        p_resp = client.post("/api/engines/runpod-serverless/probe")
        assert p_resp.status_code == 200
        p_data = p_resp.json()["probe"]
        assert p_data["status"] == "approval_needed"
        assert p_data["headroom"]["eligible"] is True
        assert p_data["headroom"]["power_source"] == "cloud"

        # 2. Project slot render blocks with HTTP 202 before human approval
        client.post(
            "/api/projects",
            json={"title": "Lease Demo", "slug": "lease-demo", "default_image_engine_id": "runpod-serverless"},
        )
        client.patch(
            "/api/projects/lease-demo/pages/1",
            json={"slots": {"s1": {"panel_type": "environment", "chunks": ["Rainy street", "", "", ""]}}},
        )
        r_blocked = client.post("/api/projects/lease-demo/slots/s1/render?page_number=1", json={})
        assert r_blocked.status_code == 202
        assert r_blocked.json()["approval_needed"] is True

        # 3. Agent caller rejected with HTTP 403
        r_agent = client.post(
            "/api/engines/runpod-serverless/approval",
            headers={"X-Agent-Caller": "true"},
            json={"scope": "window", "duration_minutes": 60},
        )
        assert r_agent.status_code == 403

        # 4. Human time-based lease grant unlocks rendering
        r_grant = client.post(
            "/api/engines/runpod-serverless/approval",
            json={"scope": "window", "duration_minutes": 60, "human_confirmed": True},
        )
        assert r_grant.status_code == 200
        assert r_grant.json()["approval"]["approved"] is True
        r_ok = client.post("/api/projects/lease-demo/slots/s1/render?page_number=1", json={})
        assert r_ok.status_code == 200

        # 5. Revoke locks serverless engine back down cleanly
        r_rev = client.delete("/api/engines/runpod-serverless/approval")
        assert r_rev.status_code == 200
        assert r_rev.json()["approval"]["approved"] is False
        r_relocked = client.post("/api/projects/lease-demo/slots/s1/render?page_number=1", json={})
        assert r_relocked.status_code == 202

        # 6. Dedicated RunPod GPU Pod resumes on lease grant and stops on revoke
        pod_grant = client.post(
            "/api/engines/runpod-pod/approval",
            json={"scope": "window", "duration_minutes": 30, "human_confirmed": True},
        )
        assert pod_grant.status_code == 200
        assert pod_grant.json()["lifecycle"]["action"] == "podResume"

        pod_revoke = client.delete("/api/engines/runpod-pod/approval")
        assert pod_revoke.status_code == 200
        assert pod_revoke.json()["lifecycle"]["action"] == "podStop"

        # 7. Termination mode invokes podTerminate on revoke
        client.patch(
            "/api/engines/runpod-pod",
            json={"extra": {"runpod_pod_id": "pod_abc123", "runpod_terminate_on_revoke": True}},
        )
        pod_term = client.delete("/api/engines/runpod-pod/approval")
        assert pod_term.status_code == 200
        assert pod_term.json()["lifecycle"]["action"] == "podTerminate"

    assert gql_mutations == ["podResume", "podStop", "podTerminate"]


# ---------------------------------------------------------------------------
# Wave 2 Unit Tests: FalAIAdapter, GeminiImageAdapter & Enhanced OpenAIImageAdapter
# ---------------------------------------------------------------------------


def _make_circle_png_bytes(
    width: int = 832,
    height: int = 1216,
    radius: int = 120,
) -> bytes:
    from PIL import ImageDraw

    im = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(im)
    cx, cy = width // 2, height // 2
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(255, 255, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    im.close()
    return buf.getvalue()


def _make_ref_files(tmp_path: Path, count: int, prefix: str = "ref") -> list[Path]:
    paths: list[Path] = []
    for idx in range(count):
        p = tmp_path / f"{prefix}_{idx:02d}.png"
        p.write_bytes(_png_bytes((20 + (idx * 11) % 200, 80, 160), size=(64, 64)))
        paths.append(p)
    return paths


def _make_valid_mask(path: Path, size: tuple[int, int] = (128, 128)) -> Path:
    im = Image.new("L", size, 0)
    for y in range(16, 48):
        for x in range(16, 48):
            im.putpixel((x, y), 255)
    im.save(path, format="PNG")
    im.close()
    return path


def test_fal_ai_probe_secrets_and_non_billable_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from panelpress.adapters.cloud_image import CloudHttpResponse
    from panelpress.adapters.fal_ai import FAL_CATALOG_MODELS, FalAIAdapter

    # 1. Missing FAL_KEY returns offline immediately with ZERO network calls
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_FAL_KEY", raising=False)

    def _forbid_transport(req: Any, timeout: float) -> CloudHttpResponse:
        raise AssertionError(f"Probe must not make HTTP calls when secret missing: {req.full_url}")

    adapter_forbid = FalAIAdapter(transport=_forbid_transport)
    eng_default = EngineConfig(
        id="fal-cloud",
        name="fal.ai Cloud",
        role="image",
        adapter="fal_ai",
    )
    assert eng_default.endpoint == "https://queue.fal.run"
    p_missing = adapter_forbid.probe(eng_default)
    assert p_missing.status == "offline"
    assert p_missing.online is False
    assert p_missing.shared_secret_missing is True
    assert p_missing.secret_env == "FAL_KEY"
    assert p_missing.secret_configured is False
    assert p_missing.models == []

    # 2. Custom api_key_env on default endpoint returns online catalog without hitting /requests
    monkeypatch.setenv("CUSTOM_FAL_KEY", "fal_super_secret_token_999")
    eng_custom_key = EngineConfig(
        id="fal-custom",
        name="fal.ai Custom Key",
        role="image",
        adapter="fal_ai",
        api_key_env="CUSTOM_FAL_KEY",
        default_model="fal-ai/flux-pro/kontext/max",
    )
    adapter_live = FalAIAdapter()  # transport=None -> non-billable key check on default endpoint
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Default fal probe should not call urlopen")),
    )
    p_default = adapter_live.probe(eng_custom_key)
    assert p_default.status == "online"
    assert p_default.online is True
    assert p_default.shared_secret_missing is False
    assert p_default.secret_env == "CUSTOM_FAL_KEY"
    assert p_default.secret_configured is True
    assert p_default.active_model == "fal-ai/flux-pro/kontext/max"
    for m in FAL_CATALOG_MODELS:
        assert m in p_default.models

    # 3. Injected transport / custom endpoint uses non-billable GET and accepts 200 or 404; fails on 401 with redaction
    seen_probe_reqs: list[tuple[str, str, dict[str, str]]] = []

    def _transport_ok(req: Any, timeout: float) -> CloudHttpResponse:
        del timeout
        seen_probe_reqs.append((req.get_method(), req.full_url, {k.lower(): v for k, v in req.header_items()}))
        return CloudHttpResponse(status=404, body=b'{"detail":"root"}')

    p_custom_404 = FalAIAdapter(transport=_transport_ok).probe(eng_custom_key)
    assert p_custom_404.status == "online"
    assert p_custom_404.online is True
    assert seen_probe_reqs[0][0] == "GET"
    assert seen_probe_reqs[0][2]["authorization"] == "Key fal_super_secret_token_999"

    def _transport_401(req: Any, timeout: float) -> CloudHttpResponse:
        del req, timeout
        return CloudHttpResponse(
            status=401,
            body=b"Unauthorized for key fal_super_secret_token_999",
        )

    p_unauth = FalAIAdapter(transport=_transport_401).probe(eng_custom_key)
    assert p_unauth.status == "offline"
    assert p_unauth.online is False
    assert p_unauth.secret_configured is True
    assert "fal_super_secret_token_999" not in (p_unauth.error or "")
    assert "[REDACTED]" in (p_unauth.error or "")


def test_fal_ai_queue_polling_cdn_no_auth_refs_inpaint_and_aspect_ratio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from panelpress.adapters.cloud_image import CloudHttpResponse
    from panelpress.adapters.fal_ai import FalAIAdapter

    monkeypatch.setenv("FAL_KEY", "fal_secret_live_key_123")
    refs = _make_ref_files(tmp_path, 12, prefix="fal_ref")
    calls: list[dict[str, Any]] = []
    status_iter = iter(["IN_QUEUE", "IN_PROGRESS", "COMPLETED"])

    def _transport(req: Any, timeout: float) -> CloudHttpResponse:
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        calls.append(
            {
                "method": req.get_method(),
                "url": req.full_url,
                "headers": headers,
                "body": body,
            }
        )
        if req.full_url == "https://queue.fal.run/fal-ai/flux-pro/kontext" and req.get_method() == "POST":
            return CloudHttpResponse(
                status=200,
                body=json.dumps(
                    {
                        "request_id": "req_fal_1",
                        "status_url": "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_fal_1/status",
                        "response_url": "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_fal_1",
                    }
                ).encode("utf-8"),
            )
        if req.full_url.endswith("/requests/req_fal_1/status"):
            return CloudHttpResponse(status=200, body=json.dumps({"status": next(status_iter)}).encode("utf-8"))
        if req.full_url.endswith("/requests/req_fal_1"):
            return CloudHttpResponse(
                status=200,
                body=json.dumps({"images": [{"url": "https://v3.fal.media/files/signed/out.png"}]}).encode("utf-8"),
            )
        if req.full_url == "https://v3.fal.media/files/signed/out.png":
            assert "authorization" not in headers, "FAL_KEY leaked to external CDN!"
            return CloudHttpResponse(status=200, body=_make_circle_png_bytes(832, 1216, 120))
        # Direct synchronous response for multi-ref / fill / unmasked tests
        return CloudHttpResponse(
            status=200,
            body=json.dumps({"images": [{"url": "https://v3.fal.media/files/signed/out.png"}]}).encode("utf-8"),
        )

    adapter = FalAIAdapter(poll_interval=0.01, transport=_transport)
    eng = EngineConfig(
        id="fal-cloud",
        name="fal.ai Cloud",
        role="image",
        adapter="fal_ai",
        default_model="fal-ai/flux-pro/kontext",
    )

    # 1. Registry ID `cloud_flux_kontext` -> `fal-ai/flux-pro/kontext`, single ref -> `image_url`,
    #    poll IN_QUEUE -> IN_PROGRESS -> COMPLETED, CDN strips auth, circle aspect ratio preserved
    out_single = tmp_path / "fal_single.png"
    res1 = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="fj1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="fr1",
            out_path=out_single,
            width=1024,
            height=640,
            crop_center=(0.5, 0.5),
            chunks=("Hero", "neon alley", "", ""),
            prompt="Cyberpunk hero standing in rain",
            model="cloud_flux_kontext",
            seed=101,
            reference_images=[refs[0]],
        ),
    )
    assert res1.model == "fal-ai/flux-pro/kontext"
    assert res1.metadata["reference_count"] == 1
    assert [c["url"] for c in calls] == [
        "https://queue.fal.run/fal-ai/flux-pro/kontext",
        "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_fal_1/status",
        "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_fal_1/status",
        "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_fal_1/status",
        "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_fal_1",
        "https://v3.fal.media/files/signed/out.png",
    ]
    assert calls[0]["headers"]["authorization"] == "Key fal_secret_live_key_123"
    assert "image_url" in calls[0]["body"]
    assert "image_urls" not in calls[0]["body"]
    with Image.open(out_single) as im1:
        assert im1.size == (1024, 640)
        bbox = im1.convert("L").point(lambda p: 255 if p > 128 else 0).getbbox()
        assert bbox is not None
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        assert 0.92 <= (bw / float(bh)) <= 1.08

    # 2. `cloud_flux_2` -> `fal-ai/flux-2-pro`, 12 refs truncated to max_refs=10 via `image_urls`
    calls.clear()
    out_multi = tmp_path / "fal_flux2.png"
    res2 = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="fj2",
            project_slug="demo",
            page_number=1,
            slot_id="s2",
            panel_id="p2",
            render_id="fr2",
            out_path=out_multi,
            width=768,
            height=768,
            chunks=("Ensemble", "", "", ""),
            prompt="Team portrait",
            model="cloud_flux_2",
            reference_images=refs,
        ),
    )
    assert res2.model == "fal-ai/flux-2-pro"
    assert res2.metadata["reference_count"] == 10
    assert calls[0]["url"] == "https://queue.fal.run/fal-ai/flux-2-pro"
    assert len(calls[0]["body"]["image_urls"]) == 10
    assert "image_url" not in calls[0]["body"]

    # 3. Masked inpaint -> `fal-ai/flux-pro/v1/fill` + `mask_url`
    calls.clear()
    mask_file = _make_valid_mask(tmp_path / "fal_mask.png")
    out_inp = tmp_path / "fal_inpaint.png"
    res3 = adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="fj3",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="fr3",
            out_path=out_inp,
            init_image_path=refs[0],
            mask_path=mask_file,
            is_masked=True,
            width=768,
            height=768,
            chunks=("Hero", "", "", ""),
            prompt="Fix visor",
            strength=0.65,
        ),
    )
    assert res3.is_inpaint is True
    assert res3.model == "fal-ai/flux-pro/v1/fill"
    assert res3.metadata["is_masked"] is True
    assert calls[0]["url"] == "https://queue.fal.run/fal-ai/flux-pro/v1/fill"
    assert str(calls[0]["body"]["mask_url"]).startswith("data:image/png;base64,")
    assert calls[0]["body"]["strength"] == 0.65

    # 4. Unmasked img2img (`is_masked=False`, `mask_path=None`) keeps model & omits `mask_url`
    calls.clear()
    out_unmasked = tmp_path / "fal_unmasked.png"
    res4 = adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="fj4",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="fr4",
            out_path=out_unmasked,
            init_image_path=refs[0],
            mask_path=None,
            is_masked=False,
            width=768,
            height=768,
            chunks=("Hero", "", "", ""),
            prompt="Relight scene",
            model="cloud_flux_2",
            reference_images=refs[:3],
            strength=0.5,
        ),
    )
    assert res4.model == "fal-ai/flux-2-pro"
    assert res4.metadata["is_masked"] is False
    assert calls[0]["url"] == "https://queue.fal.run/fal-ai/flux-2-pro"
    assert "mask_url" not in calls[0]["body"]
    assert len(calls[0]["body"]["image_urls"]) == 4  # init + 3 refs


def test_gemini_image_probe_keys_headers_14_refs_edits_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from panelpress.adapters.cloud_image import CloudHttpResponse
    from panelpress.adapters.gemini_image import GeminiImageAdapter

    # 1. Missing both GEMINI_API_KEY and GOOGLE_API_KEY -> offline with ZERO HTTP calls
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    eng = EngineConfig(
        id="gemini-cloud",
        name="Google Gemini Image",
        role="image",
        adapter="gemini_image",
        default_model="gemini-2.5-flash-image",
    )
    assert eng.endpoint == "https://generativelanguage.googleapis.com/v1beta"

    no_net_adapter = GeminiImageAdapter(
        transport=lambda req, _t: (_ for _ in ()).throw(
            AssertionError(f"Should not issue HTTP when key missing: {req.full_url}")
        )
    )
    p_missing = no_net_adapter.probe(eng)
    assert p_missing.status == "offline"
    assert p_missing.online is False
    assert p_missing.shared_secret_missing is True
    assert p_missing.secret_env == "GEMINI_API_KEY"
    assert p_missing.secret_configured is False

    # 2. Fallback GOOGLE_API_KEY + non-billable GET /models with x-goog-api-key header (NEVER ?key=)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza_fallback_secret_value")
    probe_reqs: list[dict[str, Any]] = []

    def _probe_transport(req: Any, timeout: float) -> CloudHttpResponse:
        del timeout
        probe_reqs.append(
            {
                "method": req.get_method(),
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
            }
        )
        return CloudHttpResponse(
            status=200,
            body=json.dumps(
                {
                    "models": [
                        {"name": "models/gemini-2.5-flash"},
                        {"name": "models/gemini-2.5-flash-image"},
                        {"name": "models/gemini-3-pro-image-preview"},
                        {"name": "models/nano-banana-pro"},
                    ]
                }
            ).encode("utf-8"),
        )

    p_google = GeminiImageAdapter(transport=_probe_transport).probe(eng)
    assert p_google.status == "online"
    assert p_google.online is True
    assert p_google.secret_env == "GOOGLE_API_KEY"
    assert p_google.secret_configured is True
    assert "gemini-2.5-flash" not in p_google.models
    assert "gemini-2.5-flash-image" in p_google.models
    assert "gemini-3-pro-image-preview" in p_google.models
    assert probe_reqs[0]["method"] == "GET"
    assert probe_reqs[0]["url"] == "https://generativelanguage.googleapis.com/v1beta/models"
    assert "?key=" not in probe_reqs[0]["url"]
    assert probe_reqs[0]["headers"]["x-goog-api-key"] == "AIza_fallback_secret_value"

    # 3. Primary GEMINI_API_KEY overrides GOOGLE_API_KEY; 16 refs capped at 14; camelCase + snake_case + aspectRatio
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_primary_secret_value")
    refs = _make_ref_files(tmp_path, 16, prefix="gem_ref")
    gen_calls: list[dict[str, Any]] = []
    circle_b64 = base64.b64encode(_make_circle_png_bytes(832, 1216, 120)).decode("ascii")
    response_mode = {"style": "camel"}

    def _gen_transport(req: Any, timeout: float) -> CloudHttpResponse:
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8"))
        gen_calls.append({"url": req.full_url, "headers": headers, "body": body})
        if response_mode["style"] == "camel":
            part = {"inlineData": {"mimeType": "image/png", "data": circle_b64}}
        else:
            part = {"inline_data": {"mime_type": "image/png", "data": circle_b64}}
        return CloudHttpResponse(
            status=200,
            body=json.dumps({"candidates": [{"content": {"parts": [part]}}]}).encode("utf-8"),
        )

    gem_adapter = GeminiImageAdapter(transport=_gen_transport)
    out_14 = tmp_path / "gem_14refs.png"
    res1 = gem_adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="gj1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="gr1",
            out_path=out_14,
            width=1024,
            height=640,
            crop_center=(0.5, 0.5),
            chunks=("Ensemble", "", "", ""),
            prompt="All 14 characters in command center",
            model="cloud_gemini_image",
            reference_images=refs,
        ),
    )
    assert res1.model == "gemini-2.5-flash-image"
    assert res1.metadata["reference_count"] == 14
    assert gen_calls[0]["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-image:generateContent"
    )
    assert "?key=" not in gen_calls[0]["url"]
    assert gen_calls[0]["headers"]["x-goog-api-key"] == "AIza_primary_secret_value"
    parts0 = gen_calls[0]["body"]["contents"][0]["parts"]
    assert len(parts0) == 15  # 1 text + 14 inlineData
    assert gen_calls[0]["body"]["generationConfig"]["responseModalities"] == ["IMAGE"]
    assert gen_calls[0]["body"]["generationConfig"]["imageConfig"]["aspectRatio"] == "3:2"
    with Image.open(out_14) as im_g:
        assert im_g.size == (1024, 640)
        bbox = im_g.convert("L").point(lambda p: 255 if p > 128 else 0).getbbox()
        assert bbox is not None
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        assert 0.92 <= (bw / float(bh)) <= 1.08

    # 4. snake_case response + masked & unmasked inpaint
    response_mode["style"] = "snake"
    gen_calls.clear()
    mask_file = _make_valid_mask(tmp_path / "gem_mask.png")
    out_masked = tmp_path / "gem_masked.png"
    res_masked = gem_adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="gj2",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="gr2",
            out_path=out_masked,
            init_image_path=refs[0],
            mask_path=mask_file,
            is_masked=True,
            width=768,
            height=768,
            chunks=("Hero", "", "", ""),
            prompt="Change jacket to crimson",
            reference_images=refs[1:],
        ),
    )
    assert res_masked.is_inpaint is True
    assert res_masked.metadata["is_masked"] is True
    assert out_masked.is_file()
    # 1 text + 1 init + 1 mask + 12 extra = 15 parts (total 14 images max)
    assert len(gen_calls[0]["body"]["contents"][0]["parts"]) == 15

    gen_calls.clear()
    out_unmasked = tmp_path / "gem_unmasked.png"
    res_unmasked = gem_adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="gj3",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="gr3",
            out_path=out_unmasked,
            init_image_path=refs[0],
            mask_path=None,
            is_masked=False,
            width=768,
            height=768,
            chunks=("Hero", "", "", ""),
            prompt="Dramatic dusk lighting",
            reference_images=refs[1:4],
        ),
    )
    assert res_unmasked.metadata["is_masked"] is False
    # 1 text + 1 init + 3 extra = 5 parts
    assert len(gen_calls[0]["body"]["contents"][0]["parts"]) == 5

    # 5. Safety / blockReason error handling redacts key
    def _blocked_transport(req: Any, timeout: float) -> CloudHttpResponse:
        del req, timeout
        return CloudHttpResponse(
            status=200,
            body=json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode("utf-8"),
        )

    with pytest.raises(RuntimeError, match="SAFETY"):
        GeminiImageAdapter(transport=_blocked_transport).render_panel(
            eng,
            AdapterRenderRequest(
                job_id="gj4",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1",
                render_id="gr4",
                out_path=tmp_path / "blocked.png",
                width=768,
                height=768,
                chunks=("Test", "", "", ""),
                prompt="Blocked prompt",
            ),
        )


def test_openai_image_wave2_multiref_probe_unmasked_and_registry_alias(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from panelpress.adapters.cloud_image import CloudHttpResponse

    # 1. Missing OPENAI_API_KEY -> non-billable offline probe with zero HTTP calls
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    native_eng = EngineConfig(
        id="openai-cloud",
        name="OpenAI Image",
        role="image",
        adapter="openai_image",
        default_model="cloud_gpt_image",
    )
    assert native_eng.endpoint == "https://api.openai.com/v1"
    p_missing = OpenAIImageAdapter(
        transport=lambda req, _t: (_ for _ in ()).throw(
            AssertionError(f"Probe should not call network without OPENAI_API_KEY: {req.full_url}")
        )
    ).probe(native_eng)
    assert p_missing.status == "offline"
    assert p_missing.online is False
    assert p_missing.shared_secret_missing is True
    assert p_missing.secret_env == "OPENAI_API_KEY"
    assert p_missing.secret_configured is False

    # 2. Native multi-ref (>=2 refs) sends `image[]`, truncates 18 refs to 16, resolves cloud_gpt_image -> gpt-image-1
    monkeypatch.setenv("OPENAI_API_KEY", "sk-wave2-secret-value")
    refs18 = _make_ref_files(tmp_path, 18, prefix="oa_ref")
    out_b64 = base64.b64encode(_png_bytes((90, 180, 220), size=(64, 64))).decode("ascii")
    captured: list[dict[str, Any]] = []

    def _oa_transport(req: Any, timeout: float) -> CloudHttpResponse:
        del timeout
        captured.append({"url": req.full_url, "raw_body": req.data or b""})
        return CloudHttpResponse(status=200, body=json.dumps({"data": [{"b64_json": out_b64}]}).encode("utf-8"))

    adapter = OpenAIImageAdapter(transport=_oa_transport)
    res_multi = adapter.render_panel(
        native_eng,
        AdapterRenderRequest(
            job_id="oaj1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="oar1",
            out_path=tmp_path / "oa_16refs.png",
            width=768,
            height=768,
            chunks=("Ensemble", "", "", ""),
            prompt="16 characters together",
            model="cloud_gpt_image",
            reference_images=refs18,
        ),
    )
    assert res_multi.model == "gpt-image-1"
    assert res_multi.metadata["reference_count"] == 16
    assert captured[0]["url"] == "https://api.openai.com/v1/images/edits"
    assert captured[0]["raw_body"].count(b'name="image[]"') == 16
    assert b'name="image";' not in captured[0]["raw_body"]

    # 3. Unmasked edit (`is_masked=False`, `mask_path=None`) with extra refs sends `image[]` and NO `mask` part
    captured.clear()
    res_unmasked = adapter.inpaint_panel(
        native_eng,
        AdapterInpaintRequest(
            job_id="oaj2",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="oar2",
            out_path=tmp_path / "oa_unmasked.png",
            init_image_path=refs18[0],
            mask_path=None,
            is_masked=False,
            width=768,
            height=768,
            chunks=("Hero", "", "", ""),
            prompt="Restyle frame",
            reference_images=refs18[1:3],
        ),
    )
    assert res_unmasked.is_inpaint is True
    assert res_unmasked.model == "gpt-image-1"
    assert captured[0]["raw_body"].count(b'name="image[]"') == 3  # init + 2 refs
    assert b'name="mask"' not in captured[0]["raw_body"]

    # 4. Custom compat endpoint truncates refs to max_refs=4
    captured.clear()
    compat_eng = EngineConfig(
        id="compat-pod",
        name="Compat Pod",
        role="image",
        adapter="openai_image",
        endpoint="https://pod.example.invalid/v1",
        default_model="custom-compat-model",
    )
    res_compat = adapter.render_panel(
        compat_eng,
        AdapterRenderRequest(
            job_id="oaj3",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="oar3",
            out_path=tmp_path / "oa_compat4.png",
            width=768,
            height=768,
            chunks=("Hero", "", "", ""),
            prompt="Four refs max",
            reference_images=refs18[:8],
        ),
    )
    assert res_compat.metadata["reference_count"] == 4
    compat_payload = json.loads(captured[0]["raw_body"].decode("utf-8"))
    assert len(compat_payload["images"]) == 4


def test_runpod_masked_inpaint_preserves_unmasked_pixels_and_enforces_directive5(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np

    from panelpress.adapters.cloud_image import MaskValidationError

    adapter = RunPodServerlessAdapter()
    eng = EngineConfig(
        id="rp-hub",
        name="RunPod Hub",
        role="image",
        adapter="runpod_serverless",
        endpoint="https://api.runpod.ai/v2",
        default_model="qwen-image-t2i",
    )
    init_path = tmp_path / "init.png"
    init_path.write_bytes(_png_bytes((20, 30, 40), size=(256, 256)))

    # 1. Empty mask fails Directive 5 BEFORE touching env keys or network
    empty_mask = tmp_path / "empty_mask.png"
    Image.new("RGBA", (256, 256), (0, 0, 0, 0)).save(empty_mask)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(MaskValidationError):
        adapter.inpaint_panel(
            eng,
            AdapterInpaintRequest(
                job_id="rp_dir5",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1",
                render_id="rp_d5",
                out_path=tmp_path / "should_not_exist.png",
                init_image_path=init_path,
                mask_path=empty_mask,
                is_masked=True,
                width=256,
                height=256,
                chunks=("Hero", "", "", ""),
                prompt="add glowing emerald crystal",
            ),
        )

    # 2. Valid mask composites upstream edit ONLY inside active region
    valid_mask = tmp_path / "valid_mask.png"
    mask_im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    for y in range(96, 160):
        for x in range(96, 160):
            mask_im.putpixel((x, y), (255, 255, 255, 255))
    mask_im.save(valid_mask)

    edited_png = _png_bytes((10, 240, 120), size=(256, 256))
    edited_b64 = base64.b64encode(edited_png).decode("ascii")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_test_secret_mask")

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del req, timeout
        return _FakeHttpResp(
            json.dumps({"id": "job_mask_1", "status": "COMPLETED", "output": {"image": f"data:image/png;base64,{edited_b64}"}}).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out_masked = tmp_path / "rp_masked_out.png"
    res = adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="rp_m1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1",
            render_id="rp_m1",
            out_path=out_masked,
            init_image_path=init_path,
            mask_path=valid_mask,
            is_masked=True,
            width=256,
            height=256,
            chunks=("Hero", "", "", ""),
            prompt="add glowing emerald crystal",
        ),
    )
    assert res.is_inpaint is True
    arr_out = np.asarray(Image.open(out_masked).convert("RGB"), dtype=np.int16)
    arr_init = np.asarray(Image.open(init_path).convert("RGB"), dtype=np.int16)
    # Corner (outside mask) must remain 100% untouched; center (inside mask) must reflect edit
    assert float(np.abs(arr_out[10:40, 10:40] - arr_init[10:40, 10:40]).max()) == 0.0
    assert float(np.abs(arr_out[120:136, 120:136] - arr_init[120:136, 120:136]).mean()) >= 100.0

