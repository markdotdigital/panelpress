"""Wave 16 adversarial regression suite verifying all security, concurrency, export, audio, and compositor fixes."""

from __future__ import annotations

import asyncio
import base64
import io
import math
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.cloud_image import (
    ActiveCloudJob,
    download_image_bytes,
    is_native_openai_endpoint,
)
from panelpress.adapters.cloud_tts import _is_native_openai_tts
from panelpress.app import create_app
from panelpress.approval_gate import ProtectedNodeGate
from panelpress.audio_service import (
    _read_wav_mono_f64,
    apply_voice_style_dsp,
    normalize_tts_all_caps,
    synthesize_ambient_bed_wav,
)
from panelpress.compositor.koma import render_koma_page
from panelpress.compositor.lettering import draw_manga_balloon, render_panel_lettering
from panelpress.compositor.video_export import format_srt_timestamp, format_vtt_timestamp
from panelpress.diffusers_worker import create_diffusers_worker_app
from panelpress.mcp_server import PanelPressMCPServer
from panelpress.models import (
    Balloon,
    CloneNextChapterRequest,
    EngineConfig,
    EngineModelUnloadRequest,
    InpaintRequest,
    Page,
    PageChromeConfig,
    SfxItem,
    Slot,
    SlotQaRequest,
)
from panelpress.score_synth import _is_safe_external_audio_url, normalize_music_theme
from panelpress.sfx_synth import categorize_sfx_detailed, synthesize_sfx_stinger_wav
from panelpress.shootout_service import _get_shootout_lock


def _make_app_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engines_yaml: str | None = None) -> TestClient:
    cfg = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects = tmp_path / "projects"
    projects.mkdir(parents=True, exist_ok=True)
    body = engines_yaml or (
        f"server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: {projects}\n"
        "engines:\n"
        "  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n"
    )
    cfg.write_text(body, encoding="utf-8")
    monkeypatch.setenv("PANELPRESS_ALLOW_LOCAL_HOSTS", "1")
    app = create_app(config_path=cfg, local_config_path=local_cfg, projects_dir=projects)
    return TestClient(app)


def _make_valid_wav_bytes(duration_sec: float = 0.25, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    n = max(1, int(round(sr * duration_sec)))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 8000.0).astype("<i2")
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_mcp_path_traversal_and_agent_engine_mutation_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    projects = tmp_path / "projects"
    engines_yaml = (
        f"server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: {projects}\n"
        "engines:\n"
        "  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n"
        "  - id: prot-gpu\n    name: Protected GPU\n    role: image\n    adapter: draw_things_grpc\n"
        "    endpoint: gpu.local:7859\n    default_model: orig.ckpt\n    enabled: true\n"
        "    guard_policy:\n      require_human_approval: true\n      headroom_url: http://127.0.0.1:9999/h\n"
    )
    client = _make_app_client(tmp_path, monkeypatch, engines_yaml=engines_yaml)
    client.post("/api/projects", json={"slug": "adv-sec", "title": "Adv Sec", "page_count": 1})

    # Direct HTTP calls with agent header must receive 403 on all engine mutation routes
    agent_hdr = {"X-Agent-Caller": "panelpress-mcp"}
    for path, payload in (
        ("/api/engines/prot-gpu/reset-wedged", {}),
        ("/api/engines/prot-gpu/models/load", {"model": "hijack.ckpt"}),
        ("/api/engines/prot-gpu/models/unload", {"clear_default": True}),
        ("/api/engines/prot-gpu/models/download", {"model": "x.ckpt", "download_url": "https://example.com/x.ckpt"}),
    ):
        resp = client.post(path, json=payload, headers=agent_hdr)
        assert resp.status_code == 403, f"Expected 403 on {path} for agent caller, got {resp.status_code}"

    # MCP server rejects path traversal identifiers before issuing HTTP requests
    import httpx

    mcp = PanelPressMCPServer(
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.ASGITransport(app=client.app), base_url="http://testserver"
        )
    )
    for tool_name, bad_args in (
        ("inpaint_slot", {"slug": "adv-sec", "slot_id": "../../../engines/prot-gpu/models/unload?", "clear_default": True}),
        ("render_slot", {"slug": "adv-sec", "slot_id": "../../engines/prot-gpu/reset-wedged?"}),
        ("probe_engine", {"engine_id": "prot-gpu/reset-wedged?"}),
        ("manage_plan", {"slug": "adv-sec", "action": "approve", "plan_id": "../evil"}),
        ("upsert_cast", {"slug": "adv-sec", "profile_id": "../evil", "name": "Mallory"}),
    ):
        out = asyncio.run(mcp.call_tool(tool_name, bad_args))
        assert out["isError"] is True, f"MCP tool {tool_name} should reject traversal args"


def test_unload_engine_model_enforces_protected_node_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
    from panelpress.model_manager import unload_engine_model

    projects = tmp_path / "projects"
    engines_yaml = (
        f"server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: {projects}\n"
        "engines:\n"
        "  - id: prot-gpu\n    name: Protected GPU\n    role: image\n    adapter: draw_things_grpc\n"
        "    endpoint: gpu.local:7859\n    default_model: orig.ckpt\n    enabled: true\n"
        "    guard_policy:\n      require_human_approval: true\n      headroom_url: http://127.0.0.1:9999/h\n"
    )
    client = _make_app_client(tmp_path, monkeypatch, engines_yaml=engines_yaml)
    cm = client.app.state.config_manager
    reg = client.app.state.engine_registry
    sse = client.app.state.sse_bus
    eng = cm.get_engine("prot-gpu")
    assert eng is not None
    with pytest.raises((ApprovalRequiredError, HeadroomIneligibleError)):
        unload_engine_model(eng, EngineModelUnloadRequest(clear_default=True), config_manager=cm, registry=reg, sse_bus=sse)
    # Original default_model must remain untouched
    assert cm.get_engine("prot-gpu").default_model == "orig.ckpt"


def test_protected_node_render_cancel_scope_preserves_expiry_timer() -> None:
    gate = ProtectedNodeGate()
    fired = False

    def _on_expire() -> None:
        nonlocal fired
        fired = True

    gate.schedule_expiry_callback("runpod-1", time.time() + 0.15, _on_expire)
    with gate.render_cancel_scope("runpod-1"):
        pass
    time.sleep(0.35)
    assert fired is True, "render_cancel_scope must NOT cancel RunPod expiry timer"


def test_ssrf_and_openai_host_spoof_guards() -> None:
    # Substring host spoofing rejected
    assert is_native_openai_endpoint("https://attacker.example/api.openai.com") is False
    assert is_native_openai_endpoint("http://api.openai.com/v1") is False
    assert is_native_openai_endpoint("https://api.openai.com/v1") is True
    assert _is_native_openai_tts("https://attacker.example/api.openai.com") is False
    assert _is_native_openai_tts("https://api.openai.com/v1") is True

    # Link-local / metadata / non-HTTP(S) rejected for external audio endpoints
    assert _is_safe_external_audio_url("http://169.254.169.254/latest/meta-data/") is False
    assert _is_safe_external_audio_url("http://metadata.google.internal/computeMetadata/v1/") is False
    assert _is_safe_external_audio_url("file:///etc/passwd") is False
    assert _is_safe_external_audio_url("https://audio.example/synth") is True

    # cloud_image download_image_bytes rejects file://
    job = ActiveCloudJob(job_id="j1", engine_id="eng1")
    with pytest.raises(ValueError, match="non-HTTP"):
        download_image_bytes(job, "file:///etc/hosts")

    # EngineConfig does NOT auto-bind OPENAI_API_KEY on spoofed host
    spoof = EngineConfig(
        id="spoof-tts",
        name="Spoof TTS",
        role="tts",
        adapter="openai_tts",
        endpoint="https://attacker.example/api.openai.com",
    )
    assert spoof.api_key_env is None


def test_diffusers_worker_validation_and_health_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyBackend:
        def list_models(self) -> list[str]:
            return ["org/model-a"]

        def status_snapshot(self) -> dict[str, Any]:
            return {"cache_dir": "/private/cache", "loaded_model": None}

        def generate(self, req: Any) -> Any:
            raise AssertionError("Should not reach backend.generate")

    monkeypatch.setenv("W16_WORKER_KEY", "secret-token")
    app = create_diffusers_worker_app(api_key_env="W16_WORKER_KEY", backend=_DummyBackend())
    c = TestClient(app)

    # Unauthenticated /health hides cache_dir
    r_unauth = c.get("/health")
    assert r_unauth.status_code == 200
    assert "cache_dir" not in r_unauth.json()

    hdr = {"Authorization": "Bearer secret-token"}
    r_auth = c.get("/health", headers=hdr)
    assert r_auth.json().get("cache_dir") == "/private/cache"

    # Corrupt base64 image -> 422 (not 500)
    r_img = c.post(
        "/v1/images/generations",
        headers=hdr,
        json={"prompt": "test", "init_image": base64.b64encode(b"not-a-real-image").decode()},
    )
    assert r_img.status_code == 422

    # Out-of-range seed -> 422
    assert c.post("/v1/images/generations", headers=hdr, json={"prompt": "test", "seed": -1}).status_code == 422
    assert c.post("/v1/images/generations", headers=hdr, json={"prompt": "test", "seed": 2**40}).status_code == 422

    # Oversized prompt -> 422
    assert c.post("/v1/images/generations", headers=hdr, json={"prompt": "A" * 20000}).status_code == 422


def test_serve_project_file_head_containment_and_diagnostics_dotfiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app_client(tmp_path, monkeypatch)
    client.post("/api/projects", json={"slug": "adv-files", "title": "Adv Files", "page_count": 1})
    pdir = tmp_path / "projects" / "adv-files"
    (pdir / "exports").mkdir(parents=True, exist_ok=True)
    pub_file = pdir / "exports" / "demo.pdf"
    pub_file.write_bytes(b"%PDF-1.4\n%test\n")
    dot_mp4 = pdir / "exports" / ".motion_tmp.mp4"
    dot_mp4.write_bytes(b"partial")

    r_head = client.head("/api/projects/adv-files/files/exports/demo.pdf")
    assert r_head.status_code == 200
    assert r_head.headers.get("x-content-type-options") == "nosniff"

    # Internal JSON and hidden temp files are blocked
    assert client.get("/api/projects/adv-files/files/project.json").status_code == 403
    assert client.get("/api/projects/adv-files/files/exports/.motion_tmp.mp4").status_code == 403

    # Diagnostics hides dotfile MP4s
    diag = client.get("/api/projects/adv-files/diagnostics").json()
    assert ".motion_tmp.mp4" not in diag["exports"]["video_exports"]


def test_export_pdf_dedup_export_all_size_bytes_and_cover_only_422(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app_client(tmp_path, monkeypatch)
    client.post("/api/projects", json={"slug": "adv-exp", "title": "Adv Exp", "page_count": 1})
    r_dup = client.post("/api/projects/adv-exp/export/pdf", json={"page_numbers": [1, 1, 1]})
    assert r_dup.status_code == 200
    assert r_dup.json()["page_count"] == 1

    r_too_many = client.post("/api/projects/adv-exp/export/pdf", json={"page_numbers": [1] * 65})
    assert r_too_many.status_code == 422

    # export/all reports accurate non-zero audio_drama size_bytes
    r_all = client.post(
        "/api/projects/adv-exp/export/all",
        json={"include_audio_drama": True, "include_motion_comic": False},
    )
    assert r_all.status_code == 200
    assert r_all.json()["audio_drama"]["size_bytes"] > 100

    # Cover-only project with webtoon panels returns 422 instead of 500
    client.post(
        "/api/projects",
        json={"slug": "cov-only", "title": "Cover Only", "page_count": 1, "initial_template": "front_cover_hero"},
    )
    r_cov = client.post(
        "/api/projects/cov-only/export/all",
        json={"include_covers": False, "webtoon_mode": "panels", "include_motion_comic": False},
    )
    assert r_cov.status_code == 422


def test_audio_wav_validation_resampling_and_ambient_srt_edge_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app_client(tmp_path, monkeypatch)
    client.post("/api/projects", json={"slug": "adv-aud", "title": "Adv Aud", "page_count": 1})
    client.put("/api/projects/adv-aud/cast/hero", json={"name": "Hero"})

    # Fake 12-byte RIFF....WAVE rejected with 422
    r_fake = client.post(
        "/api/projects/adv-aud/cast/hero/voice-ref",
        files={"file": ("fake.wav", b"RIFF1234WAVE", "audio/wav")},
    )
    assert r_fake.status_code == 422

    # Valid PCM WAV succeeds
    r_ok = client.post(
        "/api/projects/adv-aud/cast/hero/voice-ref",
        files={"file": ("valid.wav", _make_valid_wav_bytes(), "audio/wav")},
        data={"ref_text": "Hello world"},
    )
    assert r_ok.status_code == 200

    # _read_wav_mono_f64 survives bogus framerate=1 without OOM
    bomb_wav = tmp_path / "bomb.wav"
    with wave.open(str(bomb_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(1)
        wf.writeframes(b"\x00\x00" * 100)
    assert _read_wav_mono_f64(bomb_wav).size == 0

    # synthesize_ambient_bed_wav survives inf & huge duration
    amb = synthesize_ambient_bed_wav("rain", duration_sec=float("inf"))
    assert len(amb) > 1000

    # format_srt_timestamp / format_vtt_timestamp survive NaN
    assert format_srt_timestamp(float("nan")) == "00:00:00,000"
    assert format_vtt_timestamp(math.inf) == "00:00:00.000"

    # apply_voice_style_dsp survives odd-byte PCM without crashing
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x01\x02\x03")
    assert isinstance(apply_voice_style_dsp(buf.getvalue(), "speech"), bytes)


def test_sfx_score_and_all_caps_tts_normalizer_fixes() -> None:
    assert categorize_sfx_detailed("ARCANE!") == "magic_shimmer"
    assert categorize_sfx_detailed("SPARKLE!") == "magic_shimmer"
    assert categorize_sfx_detailed("MARCH!") == "footstep_patter"
    hum_wav = synthesize_sfx_stinger_wav("HUM!")
    assert len(hum_wav) > 1000

    assert normalize_music_theme("sci-fi") == "cyber_synthwave"
    assert normalize_music_theme("retro game") == "chiptune_16bit"

    # ALL-CAPS narration normalizes to sentence case while preserving acronyms
    normed = normalize_tts_all_caps("THE FBI AND AI TEAM ENTERED THE OBSERVATORY. STOP!")
    assert "fbi" not in normed.lower() or "FBI" in normed
    assert "FBI" in normed
    assert "AI" in normed
    assert "entered the observatory" in normed


def test_episode_reel_discovers_cloned_siblings_and_shootout_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app_client(tmp_path, monkeypatch)
    store = client.app.state.project_store
    client.post("/api/projects", json={"slug": "series-ch1", "title": "Ch 1", "page_count": 1})
    ch2 = store.clone_next_chapter("series-ch1", CloneNextChapterRequest(slug="series-ch2", title="Ch 2"))
    assert ch2.parent_project_slug == "series-ch1"
    assert ch2.series_chapter_number == 2

    # Concurrent shootout lock is non-blocking per slug
    lk = _get_shootout_lock("series-ch1")
    assert lk.acquire(blocking=False) is True
    try:
        assert lk.acquire(blocking=False) is False
    finally:
        lk.release()

    # SlotQaRequest accepts render_id field cleanly
    assert SlotQaRequest(page_number=1, render_id="r_123").render_id == "r_123"
    # InpaintRequest uses strength (0.82)
    assert InpaintRequest(strength=0.82).strength == pytest.approx(0.82)


def test_bw_manga_monochrome_chrome_and_linked_3cycle_tail_retention(tmp_path: Path) -> None:
    p = Page(
        page_number=1,
        template_id="full_bleed_splash_1panel",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_id="p1_s1",
                balloons=[
                    Balloon(id="b1", speaker="A", text="One", style="whisper", linked_to="b2", position="coords", coords=[0.1, 0.1, 0.35, 0.25]),
                    Balloon(id="b2", speaker="A", text="Two", style="whisper", linked_to="b3", position="coords", coords=[0.4, 0.1, 0.65, 0.25]),
                    Balloon(id="b3", speaker="A", text="Three", style="whisper", linked_to="b1", position="coords", coords=[0.7, 0.1, 0.95, 0.25]),
                ],
                sfx=[SfxItem(text="HUM!", position="bottom_right")],
            )
        },
    )
    out = tmp_path / "bw_vap.png"
    render_koma_page(
        p,
        str(out),
        comic_title="BW Test",
        render_mode="bw_manga",
        page_chrome=PageChromeConfig(border_style="vaporwave_chrome"),
    )
    im = Image.open(out)
    assert im.size == (1280, 1816) and im.mode == "RGB"
    # Canonical #F4F5F8 gutter preserved
    assert im.getpixel((16, 900)) == (244, 245, 248)
    # Zero bright cyan (#22D3EE) leak from vaporwave_chrome
    arr = np.asarray(im)
    cyan_pixels = int(np.sum((arr[:, :, 0] < 60) & (arr[:, :, 1] > 190) & (arr[:, :, 2] > 210)))
    assert cyan_pixels == 0

    # 3-cycle linked_to retains at least one balloon tail
    tails_seen: list[bool] = []
    import panelpress.compositor.lettering as let_mod

    orig_draw = draw_manga_balloon

    def _spy(*args: Any, **kwargs: Any) -> Any:
        tails_seen.append(bool(kwargs.get("draw_tail", True)))
        return orig_draw(*args, **kwargs)

    orig_ref = let_mod.draw_manga_balloon
    let_mod.draw_manga_balloon = _spy
    try:
        canvas = Image.new("RGB", (600, 600), (255, 255, 255))
        render_panel_lettering(
            canvas,
            {"bbox": (0, 0, 600, 600), "polygon": [(0, 0), (600, 0), (600, 600), (0, 600)]},
            p.slots["s1"],
            render_mode="bw_manga",
        )
    finally:
        let_mod.draw_manga_balloon = orig_ref
    assert any(tails_seen), "linked_to 3-cycle must keep at least one speaker tail"
