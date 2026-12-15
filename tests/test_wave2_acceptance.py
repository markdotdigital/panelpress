"""Black-box acceptance tests for Wave 2: Unified BYO-Cloud Multi-Ref Image Adapters."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
from panelpress.chapter_runner import ChapterProductionManager
from panelpress.model_registry import get_model_registry
from panelpress.models import InpaintRequest, RenderRequest
from panelpress.render_service import RenderService, resolve_slot_reference_images


def _png_bytes(color: tuple[int, int, int] = (45, 95, 185), size: tuple[int, int] = (128, 128)) -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    im.close()
    return buf.getvalue()


class _FakeHttpResp:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        return None

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def _make_valid_mask_b64(size: tuple[int, int] = (128, 128)) -> str:
    im = Image.new("L", size, 0)
    for y in range(16, 48):
        for x in range(16, 48):
            im.putpixel((x, y), 255)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    im.close()
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _write_clean_studio_yaml(path: Path) -> None:
    path.write_text("version: 1\nengines: []\n", encoding="utf-8")


def test_wave2_model_registry_resolution_and_cyberpunk_noir_recommendations(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)

    reg = get_model_registry()
    expected = {
        "cloud_flux_kontext": ("medium", 0.04, "fal-ai/flux-pro/kontext", 4),
        "cloud_flux_2": ("medium", 0.05, "fal-ai/flux-2-pro", 10),
        "cloud_gemini_image": ("low", 0.039, "gemini-2.5-flash-image", 14),
        "cloud_gpt_image": ("high", 0.08, "gpt-image-1", 16),
    }
    for spec_id, (cost_tier, cost_usd, provider_id, max_refs) in expected.items():
        spec = reg.get(spec_id)
        assert spec is not None, f"Missing cloud spec {spec_id}"
        assert spec.min_vram_gb == 0.0
        assert spec.cost_tier == cost_tier
        assert spec.cost_per_image_usd == pytest.approx(cost_usd)
        assert spec.provider_model_id == provider_id
        assert spec.max_refs == max_refs
        assert spec.supports_multi_ref is True
        assert spec.supports_inpaint is True

    # Verify specific aliases resolve cleanly without shadowing local checkpoints
    assert reg.resolve("fal-ai/flux-pro/kontext/max", adapter="fal_ai").id == "cloud_flux_kontext"
    assert reg.resolve("fal-ai/flux-2-pro", adapter="fal_ai").id == "cloud_flux_2"
    assert reg.resolve("nano-banana-pro", adapter="gemini_image").id == "cloud_gemini_image"
    assert reg.resolve("gpt-image-1.5", adapter="openai_image").id == "cloud_gpt_image"

    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        rec_resp = client.get("/api/models/recommend?genre=cyberpunk_noir")
        assert rec_resp.status_code == 200
        recs = rec_resp.json()["recommendations"]
        rec_ids = [r["spec_id"] for r in recs]
        assert "cloud_flux_kontext" in rec_ids
        assert "cloud_flux_2" in rec_ids
        assert "cloud_gemini_image" in rec_ids
        top3 = set(rec_ids[:5])
        assert {"cloud_flux_kontext", "cloud_flux_2"}.issubset(top3)

        reg_resp = client.get("/api/models/registry?family=cloud_multiref")
        assert reg_resp.status_code == 200
        reg_models = {m["id"]: m for m in reg_resp.json()["models"]}
        assert set(expected.keys()).issubset(reg_models.keys())
        assert reg_models["cloud_gemini_image"]["max_refs"] == 14
        assert reg_models["cloud_gpt_image"]["cost_per_image_usd"] == pytest.approx(0.08)


def test_wave2_engines_crud_health_secret_readiness_and_4seg_fal_model_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)

    # Clear default env vars first so pre-probe readiness reflects missing secrets
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_FAL_SECRET", raising=False)

    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        # 1. POST /api/engines auto-fills default endpoints for fal_ai, gemini_image, openai_image
        r_fal = client.post(
            "/api/engines",
            json={
                "id": "fal-cloud",
                "name": "fal.ai Cloud",
                "role": "image",
                "adapter": "fal_ai",
                "default_model": "fal-ai/flux-pro/kontext",
            },
        )
        assert r_fal.status_code == 201, r_fal.text
        assert r_fal.json()["engine"]["endpoint"] == "https://queue.fal.run"

        r_gem = client.post(
            "/api/engines",
            json={
                "id": "gemini-cloud",
                "name": "Gemini Image",
                "role": "image",
                "adapter": "gemini_image",
                "default_model": "gemini-2.5-flash-image",
                "guard_policy": {
                    "require_human_approval": True,
                    "require_ac": False,
                    "require_lid_open": False,
                    "min_free_gb": 0.0,
                    "safety_margin_gb": 0.0,
                    "max_lease_minutes": 240,
                },
            },
        )
        assert r_gem.status_code == 201, r_gem.text
        assert r_gem.json()["engine"]["endpoint"] == "https://generativelanguage.googleapis.com/v1beta"

        r_oa = client.post(
            "/api/engines",
            json={
                "id": "openai-cloud",
                "name": "OpenAI Image",
                "role": "image",
                "adapter": "openai_image",
                "default_model": "gpt-image-1",
            },
        )
        assert r_oa.status_code == 201, r_oa.text
        assert r_oa.json()["engine"]["endpoint"] == "https://api.openai.com/v1"

        # 2. Pre-probe GET /api/engines & GET /api/health report secret_env, secret_configured=False, max_refs
        engines_resp = client.get("/api/engines")
        assert engines_resp.status_code == 200
        by_id = {e["id"]: e for e in engines_resp.json()["engines"]}
        assert by_id["fal-cloud"]["secret_env"] == "FAL_KEY"
        assert by_id["fal-cloud"]["secret_configured"] is False
        assert by_id["fal-cloud"]["max_refs"] == 4
        assert by_id["fal-cloud"]["requires_human_approval"] is False

        assert by_id["gemini-cloud"]["secret_env"] == "GEMINI_API_KEY"
        assert by_id["gemini-cloud"]["secret_configured"] is False
        assert by_id["gemini-cloud"]["max_refs"] == 14
        assert by_id["gemini-cloud"]["requires_human_approval"] is True

        assert by_id["openai-cloud"]["secret_env"] == "OPENAI_API_KEY"
        assert by_id["openai-cloud"]["secret_configured"] is False
        assert by_id["openai-cloud"]["max_refs"] == 16

        health_before = client.get("/api/health").json()
        h_by_id = {e["id"]: e for e in health_before["engines"]}
        assert h_by_id["fal-cloud"]["secret_configured"] is False
        assert h_by_id["gemini-cloud"]["secret_configured"] is False
        assert h_by_id["gemini-cloud"]["requires_human_approval"] is True

        # 3. Unprobed/offline GET /api/engines/fal-cloud/models populates cloud catalog (min_vram_gb=0.0, installed=True)
        models_resp = client.get("/api/engines/fal-cloud/models")
        assert models_resp.status_code == 200
        m_items = {m["file"]: m for m in models_resp.json()["models"]}
        assert "fal-ai/flux-pro/kontext/max" in m_items
        assert m_items["fal-ai/flux-pro/kontext/max"]["installed"] is True
        assert m_items["fal-ai/flux-pro/kontext/max"]["min_vram_gb"] == 0.0

        # 4. POST /api/engines/fal-cloud/models/load accepts 4-segment fal.ai ID
        load_resp = client.post(
            "/api/engines/fal-cloud/models/load",
            json={"model": "fal-ai/flux-pro/kontext/max", "persist_default": True},
        )
        assert load_resp.status_code == 200, load_resp.text
        assert load_resp.json()["model"] == "fal-ai/flux-pro/kontext/max"

        # 5. PATCH /api/engines/fal-cloud with custom api_key_env + set live secrets -> ZERO secret leakage
        fal_secret = "fal_live_DO_NOT_LEAK_XYZ"
        gem_secret = "AIza_live_DO_NOT_LEAK_ABC"
        oa_secret = "sk_live_DO_NOT_LEAK_123"
        monkeypatch.setenv("CUSTOM_FAL_SECRET", fal_secret)
        monkeypatch.setenv("GEMINI_API_KEY", gem_secret)
        monkeypatch.setenv("OPENAI_API_KEY", oa_secret)

        patch_resp = client.patch(
            "/api/engines/fal-cloud",
            json={"api_key_env": "CUSTOM_FAL_SECRET", "default_model": "fal-ai/flux-2-pro"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["engine"]["api_key_env"] == "CUSTOM_FAL_SECRET"

        # Mock non-billable probe HTTP calls for Gemini & OpenAI; fal uses default endpoint non-billable check
        def _fake_probe_urlopen(req: Any, timeout: float = 0) -> _FakeHttpResp:
            del timeout
            if req.full_url == "https://generativelanguage.googleapis.com/v1beta/models":
                return _FakeHttpResp(
                    json.dumps({"models": [{"name": "models/gemini-2.5-flash-image"}]}).encode("utf-8")
                )
            if req.full_url == "https://api.openai.com/v1/models":
                return _FakeHttpResp(json.dumps({"data": [{"id": "gpt-image-1"}]}).encode("utf-8"))
            raise AssertionError(f"Unexpected probe URL: {req.full_url}")

        monkeypatch.setattr("urllib.request.urlopen", _fake_probe_urlopen)

        for eid in ("fal-cloud", "gemini-cloud", "openai-cloud"):
            pr = client.post(f"/api/engines/{eid}/probe")
            assert pr.status_code == 200
            assert pr.json()["probe"]["online"] is True

        engines_after = client.get("/api/engines")
        health_after = client.get("/api/health")
        assert engines_after.status_code == 200
        assert health_after.status_code == 200

        by_id_after = {e["id"]: e for e in engines_after.json()["engines"]}
        assert by_id_after["fal-cloud"]["secret_env"] == "CUSTOM_FAL_SECRET"
        assert by_id_after["fal-cloud"]["secret_configured"] is True
        assert by_id_after["fal-cloud"]["max_refs"] == 10  # updated default_model=fal-ai/flux-2-pro
        assert by_id_after["gemini-cloud"]["secret_configured"] is True
        assert by_id_after["openai-cloud"]["secret_configured"] is True

        # Ensure raw secrets never appear anywhere in API payloads
        combined_dump = json.dumps(
            {
                "engines": engines_after.json(),
                "health": health_after.json(),
                "models": client.get("/api/engines/fal-cloud/models").json(),
            }
        )
        for sec in (fal_secret, gem_secret, oa_secret):
            assert sec not in combined_dump


def test_wave2_resolve_slot_reference_images_14_and_16_caps_and_location_plate(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    store = app.state.project_store
    proj = store.create_project(title="MultiRef Cap", slug="multiref-cap")
    pdir = store.project_dir("multiref-cap")

    # Create 18 reference image files + 1 location plate inside project dir
    refs_dir = pdir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    rel_refs: list[str] = []
    for idx in range(18):
        rp = refs_dir / f"char_{idx:02d}.png"
        rp.write_bytes(_png_bytes((30 + idx * 5, 100, 200), size=(64, 64)))
        rel_refs.append(f"refs/{rp.name}")

    loc_dir = pdir / "locations"
    loc_dir.mkdir(parents=True, exist_ok=True)
    loc_img = loc_dir / "cyber_alley.png"
    loc_img.write_bytes(_png_bytes((20, 40, 80), size=(64, 64)))

    from panelpress.models import LocationProfile

    proj.locations["cyber_alley"] = LocationProfile(
        id="cyber_alley",
        name="Cyber Alley",
        sheet_paths=["locations/cyber_alley.png"],
    )
    # 1. Explicit 18 refs -> capped at 14 for cloud_gemini_image, 16 for cloud_gpt_image
    slot_many = proj.pages[0].slots["s1"].model_copy(
        update={
            "panel_type": "character",
            "reference_images": rel_refs,
            "location_id": "cyber_alley",
        }
    )
    gem_paths, _ = resolve_slot_reference_images(
        slot_many, proj, pdir, model_name="cloud_gemini_image", max_refs=14
    )
    assert len(gem_paths) == 14

    oa_paths, _ = resolve_slot_reference_images(
        slot_many, proj, pdir, model_name="cloud_gpt_image", max_refs=16
    )
    assert len(oa_paths) == 16

    # 2. 5 cast refs + location_id -> location plate included on 14-ref Gemini (loc_threshold=13),
    #    whereas cap=4 Kontext has loc_threshold=3 and omits location plate when 5 cast refs already present
    slot_five = proj.pages[0].slots["s1"].model_copy(
        update={
            "panel_type": "character",
            "reference_images": rel_refs[:5],
            "location_id": "cyber_alley",
        }
    )
    gem_five_paths, gem_five_labels = resolve_slot_reference_images(
        slot_five, proj, pdir, model_name="gemini-2.5-flash-image", max_refs=14
    )
    assert len(gem_five_paths) == 6
    assert any("Cyber Alley" in lbl for lbl in gem_five_labels)

    kontext_five_paths, kontext_five_labels = resolve_slot_reference_images(
        slot_five, proj, pdir, model_name="fal-ai/flux-pro/kontext", max_refs=4
    )
    assert len(kontext_five_paths) == 4
    assert not any("Cyber Alley" in lbl for lbl in kontext_five_labels)


def test_wave2_end_to_end_render_cast_turnaround_inpaint_chapter_and_approval_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\n"
        "engines:\n"
        "  - id: fal-cloud\n"
        "    name: fal.ai Cloud\n"
        "    role: image\n"
        "    adapter: fal_ai\n"
        '    endpoint: "https://queue.fal.run"\n'
        "    api_key_env: TEST_FAL_KEY\n"
        '    default_model: "fal-ai/flux-pro/kontext"\n'
        "    enabled: true\n"
        "    guard_policy:\n"
        "      require_human_approval: true\n"
        "      require_ac: false\n"
        "      require_lid_open: false\n"
        "      min_free_gb: 0.0\n"
        "      safety_margin_gb: 0.0\n"
        "      max_lease_minutes: 240\n"
        "  - id: gemini-cloud\n"
        "    name: Gemini Image\n"
        "    role: image\n"
        "    adapter: gemini_image\n"
        '    endpoint: "https://generativelanguage.googleapis.com/v1beta"\n'
        "    api_key_env: TEST_GEMINI_KEY\n"
        '    default_model: "gemini-2.5-flash-image"\n'
        "    enabled: true\n"
        "    guard_policy:\n"
        "      require_human_approval: true\n"
        "      require_ac: false\n"
        "      require_lid_open: false\n"
        "      min_free_gb: 0.0\n"
        "      safety_margin_gb: 0.0\n"
        "      max_lease_minutes: 240\n"
        "  - id: openai-cloud\n"
        "    name: OpenAI Image\n"
        "    role: image\n"
        "    adapter: openai_image\n"
        '    endpoint: "https://api.openai.com/v1"\n'
        "    api_key_env: TEST_OPENAI_KEY\n"
        '    default_model: "gpt-image-1"\n'
        "    enabled: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_FAL_KEY", "fal_test_e2e_key")
    monkeypatch.setenv("TEST_GEMINI_KEY", "gem_test_e2e_key")
    monkeypatch.setenv("TEST_OPENAI_KEY", "oa_test_e2e_key")

    img_1024 = _png_bytes((70, 140, 210), size=(1024, 1024))
    img_b64 = base64.b64encode(img_1024).decode("ascii")
    turn_b64 = base64.b64encode(_png_bytes((235, 235, 235), size=(640, 1024))).decode("ascii")
    seen_urls: list[str] = []
    gemini_part_counts: list[int] = []
    openai_img_part_counts: list[int] = []

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHttpResp:
        del timeout
        url = req.full_url
        seen_urls.append(url)
        if url == "https://generativelanguage.googleapis.com/v1beta/models":
            return _FakeHttpResp(
                json.dumps({"models": [{"name": "models/gemini-2.5-flash-image"}]}).encode("utf-8")
            )
        if ":generateContent" in url:
            body = json.loads(req.data.decode("utf-8"))
            gemini_part_counts.append(len(body["contents"][0]["parts"]))
            return _FakeHttpResp(
                json.dumps(
                    {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": img_b64}}]}}]}
                ).encode("utf-8")
            )
        if url == "https://queue.fal.run":
            return _FakeHttpResp(b"{}")
        if url.startswith("https://queue.fal.run/"):
            return _FakeHttpResp(
                json.dumps({"images": [{"url": f"data:image/png;base64,{turn_b64}"}]}).encode("utf-8")
            )
        if url == "https://api.openai.com/v1/models":
            return _FakeHttpResp(json.dumps({"data": [{"id": "gpt-image-1"}]}).encode("utf-8"))
        if url == "https://api.openai.com/v1/images/edits":
            raw_mp = req.data or b""
            openai_img_part_counts.append(raw_mp.count(b'name="image[]"'))
            return _FakeHttpResp(json.dumps({"data": [{"b64_json": img_b64}]}).encode("utf-8"))
        if url == "https://api.openai.com/v1/images/generations":
            return _FakeHttpResp(json.dumps({"data": [{"b64_json": img_b64}]}).encode("utf-8"))
        raise AssertionError(f"Unexpected URL in acceptance test: {url}")

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        # Create project & cast
        c_resp = client.post(
            "/api/projects",
            json={
                "title": "Wave 2 Cloud Acceptance",
                "slug": "wave2-cloud",
                "default_image_engine_id": "gemini-cloud",
            },
        )
        assert c_resp.status_code == 201
        cast_resp = client.patch(
            "/api/projects/wave2-cloud",
            json={
                "cast": {
                    "nova": {
                        "id": "nova",
                        "name": "Nova Vance",
                        "canonical_hair_lock": "silver bob haircut",
                        "default_wardrobe": "cobalt pilot jacket",
                    }
                }
            },
        )
        assert cast_resp.status_code == 200

        # Prepare 16 project-local reference images for multi-ref slot acceptance
        pdir = app.state.project_store.project_dir("wave2-cloud")
        refs_dir = pdir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        rel_refs: list[str] = []
        for idx in range(16):
            rp = refs_dir / f"prop_{idx:02d}.png"
            rp.write_bytes(_png_bytes((40 + idx * 8, 90, 150), size=(64, 64)))
            rel_refs.append(f"refs/{rp.name}")

        patch_page = client.patch(
            "/api/projects/wave2-cloud/pages/1",
            json={
                "slots": {
                    "s1": {
                        "panel_type": "character",
                        "character_profile_ids": ["nova"],
                        "chunks": ["Nova Vance", "cobalt pilot jacket", "looking across neon skyline", "cyberpunk"],
                        "reference_images": rel_refs,
                    },
                    "s2": {
                        "panel_type": "environment",
                        "chunks": ["Rainy neon roof", "hologram billboards", "", "cyberpunk"],
                    },
                }
            },
        )
        assert patch_page.status_code == 200

        # 1. Protected Node gate: agent caller rejected (403); unapproved render/inpaint returns 202
        r_agent = client.post(
            "/api/engines/gemini-cloud/approval",
            headers={"X-Agent-Caller": "true"},
            json={"scope": "window", "duration_minutes": 60},
        )
        assert r_agent.status_code == 403

        r_blocked = client.post(
            "/api/projects/wave2-cloud/slots/s1/render?page_number=1",
            json={"ensure_cast_sheets": False},
        )
        assert r_blocked.status_code == 202
        assert r_blocked.json()["approval_needed"] is True

        # 2. Human approval unlocks Gemini multi-ref render (14 refs -> 15 parts with text prompt)
        r_gem_grant = client.post(
            "/api/engines/gemini-cloud/approval",
            json={"scope": "window", "duration_minutes": 60, "human_confirmed": True},
        )
        assert r_gem_grant.status_code == 200
        assert r_gem_grant.json()["approval"]["approved"] is True

        r_gem_render = client.post(
            "/api/projects/wave2-cloud/slots/s1/render?page_number=1",
            json={"engine_id": "gemini-cloud", "ensure_cast_sheets": False},
        )
        assert r_gem_render.status_code == 200, r_gem_render.text
        assert r_gem_render.json()["render"]["engine_id"] == "gemini-cloud"
        assert gemini_part_counts[-1] == 15  # 1 text + 14 refs

        # 3. OpenAI multi-ref render receives all 16 refs (`image[]` == 16)
        r_oa_render = client.post(
            "/api/projects/wave2-cloud/slots/s1/render?page_number=1",
            json={"engine_id": "openai-cloud", "ensure_cast_sheets": False},
        )
        assert r_oa_render.status_code == 200, r_oa_render.text
        assert r_oa_render.json()["render"]["engine_id"] == "openai-cloud"
        assert openai_img_part_counts[-1] == 16

        # 4. Masked & unmasked inpaint through API on Gemini and fal.ai
        r_gem_inpaint = client.post(
            "/api/projects/wave2-cloud/slots/s1/inpaint?page_number=1",
            json={
                "engine_id": "gemini-cloud",
                "mask_b64": _make_valid_mask_b64(),
                "prompt": "Add silver visor reflection",
            },
        )
        assert r_gem_inpaint.status_code == 200, r_gem_inpaint.text
        assert r_gem_inpaint.json()["render"]["is_inpaint"] is True

        # fal.ai requires human approval too
        r_fal_blocked = client.post(
            "/api/projects/wave2-cloud/slots/s1/inpaint?page_number=1",
            json={"engine_id": "fal-cloud", "region": "full", "prompt": "Unmasked dusk relight"},
        )
        assert r_fal_blocked.status_code == 202

        assert client.post(
            "/api/engines/fal-cloud/approval",
            json={"scope": "window", "duration_minutes": 60, "human_confirmed": True},
        ).status_code == 200

        # Cast sheet + 3-view turnaround on fal.ai
        cs_resp = client.post(
            "/api/projects/wave2-cloud/cast/nova/sheet",
            json={"generate": True, "engine_id": "fal-cloud", "sheet_layout": "portrait", "auto_qa": False},
        )
        assert cs_resp.status_code == 200, cs_resp.text
        hero_rel = cs_resp.json()["sheet_path"]

        turn_resp = client.post(
            "/api/projects/wave2-cloud/cast/nova/sheet/turnaround",
            json={"hero_image_path": hero_rel, "engine_id": "fal-cloud"},
        )
        assert turn_resp.status_code == 200, turn_resp.text
        turn_file = pdir / turn_resp.json()["sheet_path"]
        assert turn_file.is_file()
        with Image.open(turn_file) as st_im:
            assert st_im.size == (1920, 1024)

        # Unmasked inpaint on fal.ai
        r_fal_unmasked = client.post(
            "/api/projects/wave2-cloud/slots/s1/inpaint?page_number=1",
            json={"engine_id": "fal-cloud", "region": "full", "prompt": "Unmasked dusk relight"},
        )
        assert r_fal_unmasked.status_code == 200, r_fal_unmasked.text
        assert r_fal_unmasked.json()["render"]["is_inpaint"] is True

        # 5. ChapterProductionManager end-to-end run using fal-cloud
        mgr = ChapterProductionManager(
            config_manager=app.state.config_manager,
            project_store=app.state.project_store,
            sse_bus=app.state.sse_bus,
            engine_registry=app.state.engine_registry,
            render_service=RenderService(
                config_manager=app.state.config_manager,
                project_store=app.state.project_store,
                sse_bus=app.state.sse_bus,
                engine_registry=app.state.engine_registry,
            ),
        )
        try:
            cjob = mgr.start(
                "wave2-cloud",
                engine_id="fal-cloud",
                pipeline_mode="sequential",
                run_qa=False,
                run_audio=False,
                export_pdf=False,
            )
            deadline = time.monotonic() + 10.0
            status_obj = mgr.get_status("wave2-cloud")
            while status_obj is not None and status_obj.status == "running" and time.monotonic() < deadline:
                time.sleep(0.05)
                status_obj = mgr.get_status("wave2-cloud")
            assert status_obj is not None
            assert status_obj.job_id == cjob.job_id
            assert status_obj.status == "completed", status_obj.error
        finally:
            mgr.shutdown(timeout=2.0)

        # 6. Revoke Gemini approval -> locks rendering & inpaint back down with HTTP 202
        rev_resp = client.delete("/api/engines/gemini-cloud/approval")
        assert rev_resp.status_code == 200
        assert rev_resp.json()["approval"]["approved"] is False

        r_relocked = client.post(
            "/api/projects/wave2-cloud/slots/s1/render?page_number=1",
            json={"engine_id": "gemini-cloud", "ensure_cast_sheets": False},
        )
        assert r_relocked.status_code == 202

        r_inp_relocked = client.post(
            "/api/projects/wave2-cloud/slots/s1/inpaint?page_number=1",
            json={
                "engine_id": "gemini-cloud",
                "mask_b64": _make_valid_mask_b64(),
                "prompt": "Should block after revoke",
            },
        )
        assert r_inp_relocked.status_code == 202

        # 7. Also verify RenderService.inpaint_slot propagates RenderCancelledError on cancel_event
        svc = RenderService(
            config_manager=app.state.config_manager,
            project_store=app.state.project_store,
            sse_bus=app.state.sse_bus,
            engine_registry=app.state.engine_registry,
        )
        cancel_ev = threading.Event()
        cancel_ev.set()
        from panelpress.render_service import RenderCancelledError

        with pytest.raises(RenderCancelledError):
            svc.inpaint_slot(
                "wave2-cloud",
                "s1",
                InpaintRequest(
                    page_number=1,
                    engine_id="fal-cloud",
                    region="full",
                    prompt="Cancelled mid-flight",
                ),
                cancel_event=cancel_ev,
            )

        with pytest.raises(RenderCancelledError):
            svc.render_slot(
                "wave2-cloud",
                "s2",
                RenderRequest(
                    page_number=1,
                    engine_id="fal-cloud",
                    ensure_cast_sheets=False,
                ),
                cancel_event=cancel_ev,
            )

    assert any(":generateContent" in u for u in seen_urls)
    assert any(u.startswith("https://queue.fal.run/fal-ai/flux-pro/kontext") for u in seen_urls)
    assert "https://api.openai.com/v1/images/edits" in seen_urls
