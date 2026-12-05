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
    assert res_a.model == "qwen-image-edit"
    assert res_a.metadata["routed_model"] == "qwen-image-edit"
    assert seen_calls[0]["url"] == "https://api.runpod.ai/v2/qwen-image-edit/runsync"
    sent_inp = seen_calls[0]["body"]["input"]
    assert sent_inp["size"] == "832*1216"
    assert str(sent_inp["image"]).startswith("data:image/png;base64,")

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

    app = create_app(config_path=cfg_path, projects_dir=tmp_path / "projects")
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

        # Explicitly selecting qwen-image-t2i for turnaround auto-routes to qwen-image-edit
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
    assert dispatched_urls.count("https://api.runpod.ai/v2/qwen-image-edit/runsync") == 2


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
