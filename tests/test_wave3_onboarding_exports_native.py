"""Wave 3 tests: Hardware Onboarding Wizard, CBZ + ComicInfo.xml, Webtoon strip, Apple MLX, and Standalone Qwen3-TTS."""

from __future__ import annotations

import io
import json
import sys
import types
import wave
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.mlx_local import (
    MLX_DEFAULT_BRAIN_MODEL,
    MLX_DEFAULT_VLM_MODEL,
    MLXLocalAdapter,
)
from panelpress.adapters.qwen3_tts import (
    QWEN3_TTS_DEFAULT_CLONE_MODEL,
    QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
    Qwen3TTSAdapter,
)
from panelpress.app import create_app
from panelpress.audio_service import synthesize_text_cached
from panelpress.compositor.export import (
    build_comic_info_xml,
    export_project_cbz,
    export_project_webtoon,
)
from panelpress.models import Balloon, Caption, CastMember, EngineConfig, Page, SfxItem
from panelpress.onboarding import (
    OnboardingApplyRequest,
    OnboardingEngineSpec,
    apply_onboarding_plan,
    probe_onboarding_environment,
)


def _make_dummy_wav_bytes(duration_sec: float = 0.15, sample_rate: int = 24000) -> bytes:
    n = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    samples = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _create_test_app(tmp_path: Path) -> tuple[Any, TestClient]:
    base_cfg = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    base_cfg.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n  - id: blueprint-local\n    name: Blueprint Layout Engine\n"
        "    role: image\n    adapter: blueprint\n    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=base_cfg,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    return app, TestClient(app)


# ---------------------------------------------------------------------------
# 1. Hardware Onboarding Wizard
# ---------------------------------------------------------------------------


def test_onboarding_probe_recommends_cloud_when_keys_present_and_never_leaks_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_test_app(tmp_path)
    secret_fal = "fal-live-SUPERSECRET-TOKEN-999111"
    secret_or = "sk-or-v1-ANOTHER-SECRET-888222"
    monkeypatch.setenv("FAL_KEY", secret_fal)
    monkeypatch.setenv("OPENROUTER_API_KEY", secret_or)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)

    res = probe_onboarding_environment(
        app.state.config_manager,
        http_probe=lambda _url: False,
        tcp_probe=lambda _h, _p: False,
        apple_silicon_override=True,
    )
    assert res["ok"] is True
    assert res["needs_onboarding"] is True
    assert res["recommended_profile"] == "cloud_byo_key"
    assert res["env_keys"]["fal_ai"]["configured"] is True
    assert res["env_keys"]["openrouter"]["configured"] is True
    assert res["env_keys"]["gemini_image"]["configured"] is False
    dumped = json.dumps(res)
    assert secret_fal not in dumped
    assert secret_or not in dumped


def test_onboarding_probe_recommends_mac_silicon_and_pc_comfyui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_test_app(tmp_path)
    for k in ("FAL_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "RUNPOD_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    mac_res = probe_onboarding_environment(
        app.state.config_manager,
        http_probe=lambda url: "1234" in url,
        tcp_probe=lambda _h, port: port == 7859,
        apple_silicon_override=True,
    )
    assert mac_res["recommended_profile"] == "mac_silicon"
    assert mac_res["detected_services"]["draw_things_grpc"]["online"] is True
    assert mac_res["detected_services"]["lm_studio"]["online"] is True

    pc_res = probe_onboarding_environment(
        app.state.config_manager,
        http_probe=lambda url: "8188" in url or "11434" in url,
        tcp_probe=lambda _h, _p: False,
        apple_silicon_override=False,
    )
    assert pc_res["recommended_profile"] == "pc_gpu_comfyui"
    assert pc_res["detected_services"]["comfyui"]["online"] is True
    assert pc_res["detected_services"]["ollama"]["online"] is True


def test_onboarding_apply_attaches_cloud_guard_policy_and_updates_project_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = _create_test_app(tmp_path)
    monkeypatch.setenv("FAL_KEY", "fal-secret-not-written-to-yaml")

    create_resp = client.post("/api/projects", json={"title": "Wizard Comic", "slug": "wizard-comic"})
    assert create_resp.status_code == 201

    apply_resp = client.post(
        "/api/onboarding/apply",
        json={
            "profile": "cloud_byo_key",
            "probe_applied": False,
            "set_project_defaults_slug": "wizard-comic",
            "engines": [
                {
                    "id": "fal-cloud",
                    "name": "fal.ai Cloud",
                    "role": "image",
                    "adapter": "fal_ai",
                    "endpoint": "https://queue.fal.run",
                    "default_model": "fal-ai/flux-pro/kontext",
                    "api_key_env": "FAL_KEY",
                },
                {
                    "id": "mac-mlx",
                    "name": "Apple MLX",
                    "role": "writer",
                    "adapter": "mlx_local",
                    "endpoint": "local://mlx",
                    "default_model": MLX_DEFAULT_VLM_MODEL,
                },
                {
                    "id": "qwen3-tts-local",
                    "name": "Qwen3-TTS Local",
                    "role": "tts",
                    "adapter": "qwen3_tts",
                    "endpoint": "local://qwen3-tts",
                },
            ],
        },
    )
    assert apply_resp.status_code == 200
    payload = apply_resp.json()
    assert payload["applied_engine_ids"] == ["fal-cloud", "mac-mlx", "qwen3-tts-local"]
    assert payload["project_defaults_updated"] is True

    # Verify Protected Node spend-lease guard_policy was injected automatically on fal_ai
    fal_eng = app.state.config_manager.get_engine("fal-cloud")
    assert fal_eng is not None
    assert fal_eng.guard_policy is not None
    assert fal_eng.guard_policy.require_human_approval is True
    assert fal_eng.guard_policy.max_lease_minutes == 240

    # Verify raw secret was NEVER written to studio.local.yaml
    yaml_text = (tmp_path / "studio.local.yaml").read_text(encoding="utf-8")
    assert "fal-secret-not-written-to-yaml" not in yaml_text

    # Verify project defaults updated
    proj = app.state.project_store.get_project("wizard-comic")
    assert proj.default_image_engine_id == "fal-cloud"
    assert proj.default_writer_engine_id == "mac-mlx"

    # Needs onboarding should now be False
    probe_resp = client.get("/api/onboarding/probe")
    assert probe_resp.status_code == 200
    assert probe_resp.json()["needs_onboarding"] is False

    # Empty engine selection fails fast with HTTP 422
    bad_resp = client.post(
        "/api/onboarding/apply",
        json={"profile": "cloud_byo_key", "engines": []},
    )
    assert bad_resp.status_code == 422


def test_onboarding_apply_rejects_empty_engines_directly(tmp_path: Path) -> None:
    app, _ = _create_test_app(tmp_path)
    with pytest.raises(ValueError, match="at least one engine"):
        apply_onboarding_plan(
            OnboardingApplyRequest(profile="mac_silicon", engines=[]),
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
        )


# ---------------------------------------------------------------------------
# 2. Modern Exports: CBZ + ComicInfo.xml & Webtoon Vertical-Scroll Strip
# ---------------------------------------------------------------------------


def test_cbz_export_contains_valid_escaped_comicinfo_and_lossless_pages(tmp_path: Path) -> None:
    app, client = _create_test_app(tmp_path)
    resp = client.post(
        "/api/projects",
        json={
            "title": "Neon & Blades <Vol. 1>",
            "slug": "neon-blades",
            "reading_direction": "rtl",
            "render_mode": "bw_manga",
            "template_id": "front_cover_hero",
        },
    )
    assert resp.status_code == 201
    # Configure FrontCover, Story, and BackCover pages + cast member with XML-special characters
    proj = app.state.project_store.get_project("neon-blades")
    proj.pages = [
        Page(page_number=1, template_id="front_cover_hero"),
        Page(page_number=2, template_id="turning_point_4panel", scene_header="ACT 1"),
        Page(page_number=3, template_id="back_cover_dossier"),
    ]
    proj.synopsis = 'A tale of "rain" & <shadows>.'
    proj.cast["akira"] = CastMember(id="akira", name="Akira <Kuro>")
    app.state.project_store.save_project(proj)

    exp_resp = client.post(
        "/api/projects/neon-blades/export/cbz",
        json={"writer": "Studio & Co", "publisher": "Indie Press"},
    )
    assert exp_resp.status_code == 200
    data = exp_resp.json()
    assert data["ok"] is True
    assert data["page_count"] == 3
    assert data["comic_info_xml_valid"] is True
    assert data["cbz_path"] == "exports/neon-blades.cbz"

    cbz_file = app.state.project_store.project_dir("neon-blades") / data["cbz_path"]
    assert cbz_file.is_file()

    with zipfile.ZipFile(cbz_file, "r") as zf:
        names = zf.namelist()
        assert "ComicInfo.xml" in names
        assert "page_001.png" in names
        assert "page_002.png" in names
        assert "page_003.png" in names

        xml_bytes = zf.read("ComicInfo.xml")
        root = ET.fromstring(xml_bytes)
        assert root.tag == "ComicInfo"
        assert root.findtext("Title") == "Neon & Blades <Vol. 1>"
        assert root.findtext("Summary") == 'A tale of "rain" & <shadows>.'
        assert root.findtext("Manga") == "YesAndRightToLeft"
        assert root.findtext("BlackAndWhite") == "Yes"
        assert root.findtext("PageCount") == "3"
        assert root.findtext("Writer") == "Studio & Co"
        assert "Akira <Kuro>" in (root.findtext("Characters") or "")
        page_nodes = root.findall("./Pages/Page")
        assert len(page_nodes) == 3
        assert page_nodes[0].attrib["Type"] == "FrontCover"
        assert page_nodes[0].attrib["ImageWidth"] == "1280"
        assert page_nodes[0].attrib["ImageHeight"] == "1816"
        assert page_nodes[1].attrib["Type"] == "Story"
        assert page_nodes[2].attrib["Type"] == "BackCover"

        with Image.open(io.BytesIO(zf.read("page_001.png"))) as im:
            assert im.size == (1280, 1816)


def test_cbz_export_fails_fast_on_zero_pages(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="0 pages"):
        export_project_cbz([], tmp_path / "empty.cbz", comic_info_xml="<ComicInfo/>")


def test_webtoon_export_panels_and_pages_enforce_slice_height_and_lettering(
    tmp_path: Path,
) -> None:
    app, client = _create_test_app(tmp_path)
    resp = client.post(
        "/api/projects",
        json={
            "title": "Scroll Quest",
            "slug": "scroll-quest",
            "template_id": "turning_point_4panel",
        },
    )
    assert resp.status_code == 201

    # Render blueprint art & add lettering to slot s1
    proj = app.state.project_store.get_project("scroll-quest")
    slot = proj.pages[0].slots["s1"]
    slot.balloons = [
        Balloon(
            speaker="Hero",
            text="Vertical scroll test!",
            style="speech",
            coords=(0.08, 0.08, 0.56, 0.28),
            lock_coords=True,
            tail_target=(0.42, 0.45),
        )
    ]
    slot.captions = [Caption(text="MEANWHILE...", coords=(0.08, 0.78, 0.85, 0.92), lock_coords=True)]
    slot.sfx = [SfxItem(text="WHOOSH", coords=(0.75, 0.22))]
    app.state.project_store.save_project(proj)

    # Render panel s1 via blueprint
    r_resp = client.post(
        "/api/projects/scroll-quest/slots/s1/render",
        json={"page_number": 1, "engine_id": "blueprint-local"},
    )
    assert r_resp.status_code == 200

    # Export in panels mode with strict 800x1280 Tapas/Webtoon limits
    wt_resp = client.post(
        "/api/projects/scroll-quest/export/webtoon",
        json={"width": 800, "slice_height": 1280, "gap_px": 24, "mode": "panels"},
    )
    assert wt_resp.status_code == 200
    wt = wt_resp.json()
    assert wt["ok"] is True
    assert wt["width"] == 800
    assert wt["slice_height"] == 1280
    assert wt["slice_count"] >= 1
    assert len(wt["slice_urls"]) == wt["slice_count"]

    pdir = app.state.project_store.project_dir("scroll-quest")
    zip_path = pdir / wt["webtoon_zip_path"]
    assert zip_path.is_file()

    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["width"] == 800
        assert manifest["slice_count"] == wt["slice_count"]
        for s_entry in manifest["slices"]:
            with Image.open(io.BytesIO(zf.read(s_entry["filename"]))) as sim:
                assert sim.width == 800
                assert 1 <= sim.height <= 1280

    # Export in pages mode too
    wt_pages = client.post(
        "/api/projects/scroll-quest/export/webtoon",
        json={"width": 720, "slice_height": 900, "mode": "pages"},
    )
    assert wt_pages.status_code == 200
    wt_p = wt_pages.json()
    assert wt_p["slice_count"] >= 2
    for rel_s in wt_p["slice_paths"]:
        with Image.open(pdir / rel_s) as sim:
            assert sim.width == 720
            assert 1 <= sim.height <= 900

    # Invalid width/background/mode fails fast with 422
    assert (
        client.post(
            "/api/projects/scroll-quest/export/webtoon",
            json={"width": 320},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/projects/scroll-quest/export/webtoon",
            json={"background": "not-a-hex"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/projects/scroll-quest/export/webtoon",
            json={"mode": "invalid_mode"},
        ).status_code
        == 422
    )


def test_webtoon_export_direct_validation_under_python_O(tmp_path: Path) -> None:
    app, client = _create_test_app(tmp_path)
    client.post("/api/projects", json={"title": "Empty", "slug": "empty-wt"})
    proj = app.state.project_store.get_project("empty-wt")
    with pytest.raises(ValueError, match="0 pages"):
        export_project_webtoon(
            proj,
            [],
            [],
            tmp_path / "slices",
            tmp_path / "out.zip",
            project_dir=tmp_path,
        )
    xml_out = build_comic_info_xml(proj, proj.pages, [(1280, 1816)])
    assert "<ComicInfo" in xml_out


# ---------------------------------------------------------------------------
# 3. Native Local Finish: Apple MLX (`mlx_local`) & Standalone `Qwen3-TTS`
# ---------------------------------------------------------------------------


def test_mlx_local_adapter_in_process_lm_and_vlm_and_offline_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = MLXLocalAdapter()
    eng = EngineConfig(
        id="mac-mlx",
        name="Apple MLX",
        role="writer",
        adapter="mlx_local",
        endpoint="local://mlx",
        default_model=MLX_DEFAULT_VLM_MODEL,
    )

    # Non-Apple Silicon returns clean offline probe
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_apple_silicon", lambda: False)
    off_probe = adapter.probe(eng)
    assert off_probe.online is False
    assert off_probe.status == "offline"
    assert "Apple Silicon" in (off_probe.error or "")

    # Mock Apple Silicon + fake mlx_lm & mlx_vlm modules
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_apple_silicon", lambda: True)
    fake_lm = types.ModuleType("mlx_lm")
    fake_lm.load = lambda mid: ({"m": mid}, types.SimpleNamespace(apply_chat_template=lambda msgs, **kw: "PROMPT"))  # type: ignore[attr-defined]
    fake_lm.generate = lambda _m, _t, **_kw: "<think>planning</think>{\"ok\": true}"  # type: ignore[attr-defined]

    fake_vlm = types.ModuleType("mlx_vlm")
    fake_vlm.load = lambda mid: (types.SimpleNamespace(config={}), object())  # type: ignore[attr-defined]
    fake_vlm.generate = lambda _m, _p, _prompt, image=None, **_kw: f"saw image {bool(image)}"  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_lm", fake_lm)
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm)

    on_probe = adapter.probe(eng)
    assert on_probe.online is True
    assert on_probe.status == "online"
    assert on_probe.details["supports_vision"] is True

    lm_reply = adapter.chat(
        eng,
        [{"role": "user", "content": "Write panel 1"}],
        model=MLX_DEFAULT_BRAIN_MODEL,
    )
    assert lm_reply["mode"] == "mlx_local"
    assert lm_reply["content"] == '{"ok": true}'
    assert lm_reply["reasoning"] == "planning"

    img_path = tmp_path / "panel.png"
    Image.new("RGB", (128, 128), color=(40, 80, 120)).save(img_path)
    vlm_reply = adapter.chat(
        eng,
        [{"role": "user", "content": "Audit face"}],
        images=[img_path],
    )
    assert vlm_reply["mode"] == "mlx_vlm"
    assert "saw image True" in vlm_reply["content"]


def test_mlx_local_adapter_http_server_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = MLXLocalAdapter()
    eng = EngineConfig(
        id="mlx-http",
        name="MLX HTTP Server",
        role="writer",
        adapter="mlx_local",
        endpoint="http://127.0.0.1:8080",
    )

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 2.0) -> _FakeResp:
        del timeout
        url = req.full_url
        if url.endswith("/models"):
            return _FakeResp({"data": [{"id": MLX_DEFAULT_VLM_MODEL}]})
        return _FakeResp(
            {
                "model": MLX_DEFAULT_VLM_MODEL,
                "choices": [{"message": {"content": "MLX HTTP response"}}],
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    pr = adapter.probe(eng)
    assert pr.online is True
    assert pr.protocol == "http"
    assert MLX_DEFAULT_VLM_MODEL in pr.models

    reply = adapter.chat(eng, [{"role": "user", "content": "hello"}])
    assert reply["mode"] == "mlx_local"
    assert reply["content"] == "MLX HTTP response"


def test_qwen3_tts_adapter_voicedesign_and_voice_cloning_and_audio_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_test_app(tmp_path)
    adapter = Qwen3TTSAdapter()
    eng = EngineConfig(
        id="qwen3-tts-local",
        name="Qwen3-TTS Local",
        role="tts",
        adapter="qwen3_tts",
        endpoint="local://qwen3-tts",
        default_model=QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
    )

    # Unavailable when neither qwen_tts nor mlx_audio installed
    monkeypatch.setattr("panelpress.adapters.qwen3_tts.is_qwen_tts_python_available", lambda: False)
    monkeypatch.setattr("panelpress.adapters.qwen3_tts.is_mlx_audio_available", lambda: False)
    off = adapter.probe(eng)
    assert off.online is False
    assert "qwen-tts" in (off.error or "")

    # Mock qwen_tts local Python package for VoiceDesign + 3-second zero-shot cloning
    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeQwenModel:
        @classmethod
        def from_pretrained(cls, model_id: str) -> _FakeQwenModel:
            calls.append(("load", {"model_id": model_id}))
            return cls()

        def generate_voice_design(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            calls.append(("voice_design", kwargs))
            return [np.zeros(2400, dtype=np.float32) + 0.1], 24000

        def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            calls.append(("voice_clone", kwargs))
            return [np.zeros(3600, dtype=np.float32) + 0.15], 24000

    fake_qwen_mod = types.ModuleType("qwen_tts")
    fake_qwen_mod.Qwen3TTSModel = _FakeQwenModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_mod)
    monkeypatch.setattr("panelpress.adapters.qwen3_tts.is_qwen_tts_python_available", lambda: True)

    on = adapter.probe(eng)
    assert on.online is True
    assert on.details["supports_voice_cloning"] is True

    vd_res = adapter.synthesize_speech(eng, "Hold the line!", instruct="gruff noir detective")
    assert vd_res["audio_bytes"][:4] == b"RIFF"
    assert vd_res["voice_cloned"] is False
    assert any(kind == "voice_design" for kind, _ in calls)

    ref_wav = tmp_path / "hero_ref.wav"
    ref_wav.write_bytes(_make_dummy_wav_bytes(0.2))
    clone_res = adapter.synthesize_speech(
        eng,
        "Watch out!",
        model=QWEN3_TTS_DEFAULT_CLONE_MODEL,
        ref_audio=ref_wav,
        ref_text="Reference transcript",
    )
    assert clone_res["audio_bytes"][:4] == b"RIFF"
    assert clone_res["voice_cloned"] is True
    assert any(kind == "voice_clone" for kind, _ in calls)

    # Verify audio_service routes automatically to configured qwen3_tts engine
    app.state.config_manager.upsert_engine(eng)
    app.state.engine_registry.register_tts_adapter("qwen3_tts", adapter)
    synth = synthesize_text_cached(
        project_slug="demo",
        project_dir=tmp_path / "demo_proj",
        text="We move at dawn.",
        instruct="confident heroine",
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        ref_audio=ref_wav,
        ref_text="Reference transcript",
    )
    assert synth["ok"] is True
    assert synth["engine_id"] == "qwen3-tts-local"
    assert synth["fallback_mode"] is None
    assert synth["audio_url"] is not None


def test_qwen3_tts_http_sidecar_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = Qwen3TTSAdapter()
    secret_tok = "qwen-sidecar-secret-777"
    monkeypatch.setenv("QWEN_TTS_TOKEN", secret_tok)
    eng = EngineConfig(
        id="qwen3-sidecar",
        name="Qwen3-TTS Sidecar",
        role="tts",
        adapter="qwen3_tts",
        endpoint="http://127.0.0.1:8881",
        api_key_env="QWEN_TTS_TOKEN",
    )

    wav_bytes = _make_dummy_wav_bytes(0.1)

    class _FakeResp:
        def __init__(self, raw: bytes) -> None:
            self._raw = raw

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        del timeout
        if req.full_url.endswith("/health"):
            return _FakeResp(b'{"ok": true}')
        assert req.get_header("Authorization") == f"Bearer {secret_tok}"
        return _FakeResp(wav_bytes)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    pr = adapter.probe(eng)
    assert pr.online is True
    res = adapter.synthesize_speech(eng, "Sidecar hello", instruct="warm narrator")
    assert res["audio_bytes"][:4] == b"RIFF"
    assert res["mode"] == "qwen3_tts_http_sidecar"

    # Error redacts secret cleanly
    def _fail_urlopen(req: Any, timeout: float = 10.0) -> Any:
        del req, timeout
        raise RuntimeError(f"failed with token {secret_tok}")

    monkeypatch.setattr("urllib.request.urlopen", _fail_urlopen)
    with pytest.raises(RuntimeError) as exc_info:
        adapter.synthesize_speech(eng, "Boom")
    assert secret_tok not in str(exc_info.value)


def test_onboarding_engine_spec_model_validation() -> None:
    spec = OnboardingEngineSpec(
        name="My MLX",
        role="writer",
        adapter="mlx_local",
    )
    assert spec.adapter == "mlx_local"


def test_onboarding_apply_enforces_cloud_guard_policy_even_if_caller_tries_to_disable(
    tmp_path: Path,
) -> None:
    app, client = _create_test_app(tmp_path)
    resp = client.post(
        "/api/onboarding/apply",
        json={
            "profile": "cloud_byo_key",
            "probe_applied": False,
            "set_project_defaults_slug": "../bad-slug",
            "engines": [
                {
                    "id": "gemini-cloud",
                    "name": "Gemini Cloud",
                    "role": "image",
                    "adapter": "gemini_image",
                    "endpoint": "https://generativelanguage.googleapis.com/v1beta",
                    "api_key_env": "GEMINI_API_KEY",
                    "guard_policy": {
                        "require_human_approval": False,
                        "max_lease_minutes": 1440,
                    },
                }
            ],
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["project_defaults_updated"] is False
    eng = app.state.config_manager.get_engine("gemini-cloud")
    assert eng is not None
    assert eng.guard_policy is not None
    assert eng.guard_policy.require_human_approval is True
    assert eng.guard_policy.max_lease_minutes == 240


def test_mlx_local_adapter_handles_vlm_default_on_text_chat_and_avoids_double_templating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = MLXLocalAdapter()
    eng = EngineConfig(
        id="mac-mlx",
        name="Apple MLX",
        role="writer",
        adapter="mlx_local",
        endpoint="local://mlx",
        default_model=MLX_DEFAULT_VLM_MODEL,
    )
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_apple_silicon", lambda: True)

    vlm_prompts: list[str] = []
    tpl_inputs: list[Any] = []
    processor_tpl_calls = 0

    class _FakeProc:
        def apply_chat_template(self, msgs: Any, **_kw: Any) -> str:
            nonlocal processor_tpl_calls
            processor_tpl_calls += 1
            return f"<PROC_TPL>{msgs}</PROC_TPL>"

    fake_vlm = types.ModuleType("mlx_vlm")
    fake_vlm.load = lambda mid: (types.SimpleNamespace(config={"model": mid}), _FakeProc())  # type: ignore[attr-defined]

    def _fake_vlm_tpl(_proc: Any, _cfg: Any, prompt_in: Any, num_images: int = 0) -> str:
        tpl_inputs.append((prompt_in, num_images))
        return f"<VLM_TPL images={num_images}>{prompt_in}</VLM_TPL>"

    def _fake_vlm_gen(_m: Any, _p: Any, prompt: str, **_kw: Any) -> str:
        vlm_prompts.append(prompt)
        return "vlm ok"

    fake_vlm.apply_chat_template = _fake_vlm_tpl  # type: ignore[attr-defined]
    fake_vlm.generate = _fake_vlm_gen  # type: ignore[attr-defined]

    # Only mlx_vlm installed (no mlx_lm) — text-only chat with VLM default model must succeed
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm)
    monkeypatch.setitem(sys.modules, "mlx_lm", None)

    txt_reply = adapter.chat(eng, [{"role": "user", "content": "Outline page 1"}])
    assert txt_reply["mode"] == "mlx_local"
    assert txt_reply["content"] == "vlm ok"
    assert processor_tpl_calls == 0
    assert vlm_prompts[-1].count("<VLM_TPL") == 1
    assert "<PROC_TPL>" not in vlm_prompts[-1]

    img_path = tmp_path / "p.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img_path)
    img_reply = adapter.chat(eng, [{"role": "user", "content": "Check eyes"}], images=[img_path])
    assert img_reply["mode"] == "mlx_vlm"
    assert processor_tpl_calls == 0
    assert tpl_inputs[-1][1] == 1
    assert "<PROC_TPL>" not in vlm_prompts[-1]


def test_qwen3_tts_voice_clone_auto_switches_from_voicedesign_model_and_matches_playback_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = _create_test_app(tmp_path)
    loaded_models: list[str] = []

    class _FakeQwenModel:
        @classmethod
        def from_pretrained(cls, model_id: str) -> _FakeQwenModel:
            loaded_models.append(model_id)
            return cls()

        def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            del kwargs
            return [np.zeros(2205, dtype=np.float32) + 0.1], 22050

        def generate_voice_design(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            del kwargs
            return [np.zeros(2400, dtype=np.float32) + 0.1], 24000

    fake_qwen_mod = types.ModuleType("qwen_tts")
    fake_qwen_mod.Qwen3TTSModel = _FakeQwenModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_mod)
    monkeypatch.setattr("panelpress.adapters.qwen3_tts.is_qwen_tts_python_available", lambda: True)

    eng = EngineConfig(
        id="qwen3-tts-local",
        name="Qwen3-TTS Local",
        role="tts",
        adapter="qwen3_tts",
        endpoint="local://qwen3-tts",
        default_model=QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
    )
    app.state.config_manager.upsert_engine(eng)
    adapter = Qwen3TTSAdapter()
    app.state.engine_registry.register_tts_adapter("qwen3_tts", adapter)

    assert client.post("/api/projects", json={"title": "Voice Clone", "slug": "voice-clone"}).status_code == 201
    pdir = app.state.project_store.project_dir("voice-clone")
    ref_dir = pdir / "audio"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "hero_ref.wav").write_bytes(_make_dummy_wav_bytes(0.15, sample_rate=22050))

    proj = app.state.project_store.get_project("voice-clone")
    proj.cast["akira"] = CastMember(
        id="akira",
        name="Akira",
        voice_description="confident young hero",
        voice_ref_audio_path="audio/hero_ref.wav",
        voice_ref_text="Hello there",
    )
    proj.pages[0].slots["s1"].balloons = [
        Balloon(speaker="Akira", text="Cloning works!", style="speech")
    ]
    app.state.project_store.save_project(proj)

    # Direct adapter clone call must auto-switch off VoiceDesign to Base model and report actual sample rate
    direct = adapter.synthesize_speech(eng, "Test clone", ref_audio=ref_dir / "hero_ref.wav")
    assert direct["model"] == QWEN3_TTS_DEFAULT_CLONE_MODEL
    assert direct["sample_rate"] == 22050
    assert QWEN3_TTS_DEFAULT_CLONE_MODEL in loaded_models

    # Synthesize via API and verify build_playback_script reports cached=True with matching cache_key
    script_before = client.get("/api/projects/voice-clone/playback/script").json()
    beat = next(b for b in script_before["beats"] if b["kind"] == "balloon")
    assert beat["cached"] is False

    synth_resp = client.post(
        "/api/projects/voice-clone/playback/synthesize",
        json={"beat_id": beat["beat_id"]},
    )
    assert synth_resp.status_code == 200
    synth_data = synth_resp.json()
    assert synth_data["cache_key"] == beat["cache_key"]
    assert synth_data["model"] == QWEN3_TTS_DEFAULT_CLONE_MODEL

    script_after = client.get("/api/projects/voice-clone/playback/script").json()
    beat_after = next(b for b in script_after["beats"] if b["kind"] == "balloon")
    assert beat_after["cached"] is True
    assert beat_after["audio_url"] == synth_data["audio_url"]


def test_voice_ref_audio_path_traversal_is_blocked_with_403(tmp_path: Path) -> None:
    app, client = _create_test_app(tmp_path)
    assert client.post("/api/projects", json={"title": "Traversal Guard", "slug": "trav-guard"}).status_code == 201
    proj = app.state.project_store.get_project("trav-guard")
    proj.cast["evil"] = CastMember(
        id="evil",
        name="Evil",
        voice_ref_audio_path="/etc/passwd",
    )
    proj.pages[0].slots["s1"].balloons = [
        Balloon(speaker="Evil", text="Try reading host files", style="speech")
    ]
    app.state.project_store.save_project(proj)

    preview_resp = client.post(
        "/api/projects/trav-guard/playback/voice-preview",
        json={"text": "Hello", "cast_id": "evil"},
    )
    assert preview_resp.status_code == 403

    script = client.get("/api/projects/trav-guard/playback/script").json()
    beat = next(b for b in script["beats"] if b["kind"] == "balloon")
    synth_resp = client.post(
        "/api/projects/trav-guard/playback/synthesize",
        json={"beat_id": beat["beat_id"]},
    )
    assert synth_resp.status_code == 403


def test_webtoon_export_validates_margin_px_and_respects_rtl_panel_order(tmp_path: Path) -> None:
    app, client = _create_test_app(tmp_path)
    assert (
        client.post(
            "/api/projects",
            json={
                "title": "RTL Scroll",
                "slug": "rtl-scroll",
                "reading_direction": "rtl",
                "template_id": "turning_point_4panel",
            },
        ).status_code
        == 201
    )
    # Negative or excessive margin_px fails fast with HTTP 422
    assert (
        client.post("/api/projects/rtl-scroll/export/webtoon", json={"width": 800, "margin_px": -10}).status_code
        == 422
    )
    assert (
        client.post("/api/projects/rtl-scroll/export/webtoon", json={"width": 800, "margin_px": 300}).status_code
        == 422
    )
    ok_resp = client.post(
        "/api/projects/rtl-scroll/export/webtoon",
        json={"width": 800, "margin_px": 24, "slice_height": 1280},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["slice_count"] >= 1


def test_onboarding_probe_setup_hints_and_runpod_cloud_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_test_app(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_test_secret_not_leaked")
    res = probe_onboarding_environment(
        app.state.config_manager,
        http_probe=lambda _url: False,
        tcp_probe=lambda _h, _p: False,
        apple_silicon_override=True,
    )
    assert "Settings → Advanced → API Server → Server Online" in (
        res["detected_services"]["draw_things_grpc"]["detail"]
    )
    mac_prof = next(p for p in res["profiles"] if p["id"] == "mac_silicon")
    mac_dt = next(c for c in mac_prof["candidates"] if c["id"] == "mac-drawthings")
    assert "Settings → Advanced → API Server" in (mac_dt.get("setup_hint") or "")
    assert "uv sync --extra mac" in (
        next(c for c in mac_prof["candidates"] if c["id"] == "mac-mlx").get("setup_hint") or ""
    )

    cloud_prof = next(p for p in res["profiles"] if p["id"] == "cloud_byo_key")
    runpod_cand = next(c for c in cloud_prof["candidates"] if c["id"] == "runpod-cloud")
    assert runpod_cand["adapter"] == "runpod_serverless"
    assert runpod_cand["api_key_env"] == "RUNPOD_API_KEY"
    assert runpod_cand["requires_approval"] is True
    assert runpod_cand["detected"] is True
    assert "RUNPOD_API_KEY" in (runpod_cand.get("setup_hint") or "")


def test_load_or_create_sample_project_is_zero_gpu_and_idempotent(tmp_path: Path) -> None:
    app, client = _create_test_app(tmp_path)
    first = client.post("/api/projects/sample")
    assert first.status_code == 200
    data1 = first.json()
    assert data1["ok"] is True
    assert data1["created"] is True
    proj1 = data1["project"]
    assert proj1["slug"] == "neon-circuit-sample"
    assert proj1["default_image_engine_id"] == "blueprint-local"
    assert len(proj1["pages"]) == 2
    assert len(proj1["cast"]) == 2
    for page in proj1["pages"]:
        assert page["composite_path"]
        for slot in page["slots"].values():
            assert len(slot["renders"]) == 1
            assert slot["renders"][0]["engine_id"] == "blueprint-local"

    # Second call returns existing project without overwriting or duplicating
    second = client.post("/api/projects/sample")
    assert second.status_code == 200
    data2 = second.json()
    assert data2["ok"] is True
    assert data2["created"] is False
    assert data2["project"]["slug"] == "neon-circuit-sample"
