"""Tests for Wave 8: Print-Finish Compositor, Auto-Style-LoRA Style-Lock, Spatial Stereo Audio Drama, VLM Cross-Page Labeling, and Self-Healing Auto-Polish."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult
from panelpress.app import create_app
from panelpress.audio_service import compute_beat_stereo_pan, export_audio_drama_mix
from panelpress.compositor import apply_style_print_finish, render_koma_page
from panelpress.models import (
    Balloon,
    CastMember,
    EngineConfig,
    LocationProfile,
    Page,
    PageChromeConfig,
    PanelRender,
    ProjectState,
    SfxItem,
    Slot,
)
from panelpress.page_critic import _run_vlm_spread_critic
from panelpress.render_service import RenderService, _resolve_style_preset_loras
from panelpress.style_presets import GENRE_STYLE_PRESETS, resolve_style_preset


def _make_rich_panel(path: Path, size: tuple[int, int] = (768, 768)) -> Path:
    im = Image.new("RGB", size, (48, 86, 132))
    draw = ImageDraw.Draw(im)
    w, h = size
    draw.rectangle([w // 6, h // 6, (5 * w) // 6, (5 * h) // 6], fill=(215, 130, 82))
    draw.ellipse([w // 3, h // 4, (2 * w) // 3, (3 * h) // 4], fill=(242, 234, 210), outline=(22, 24, 30), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()
    return path


def _tone_wav(freq_hz: float = 440.0, dur_sec: float = 0.35, sr: int = 24000) -> bytes:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False)
    sig = 0.35 * np.sin(2.0 * np.pi * freq_hz * t)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes())
    return buf.getvalue()


def test_apply_style_print_finish_all_modes_deterministic_and_invariants() -> None:
    src = Image.new("RGB", (256, 256), (90, 130, 180))
    draw = ImageDraw.Draw(src)
    draw.rectangle([40, 40, 216, 216], fill=(230, 120, 75))
    draw.ellipse([90, 90, 166, 166], fill=(250, 245, 230))
    src_arr = np.asarray(src)

    # No-op modes preserve exact image
    noop = apply_style_print_finish(src, "none", seed_key="p1_s1")
    assert np.array_equal(np.asarray(noop), src_arr)

    all_finishes = (
        "risograph_overprint",
        "vintage_ben_day",
        "retro_ova_halation",
        "ukiyoe_washi",
        "sumie_ink_wash",
        "gouache_canvas",
        "pixel_crisp",
        "bw_screentone",
    )
    for finish in all_finishes:
        a = apply_style_print_finish(src, finish, seed_key="p1_s1")
        b = apply_style_print_finish(src, finish, seed_key="p1_s1")
        assert a.size == src.size
        assert a.mode == "RGB"
        arr_a = np.asarray(a)
        arr_b = np.asarray(b)
        assert np.array_equal(arr_a, arr_b), f"{finish} must be deterministic"
        assert not np.array_equal(arr_a, src_arr), f"{finish} must visibly transform pixels"
        if finish in ("sumie_ink_wash", "bw_screentone"):
            assert np.array_equal(arr_a[:, :, 0], arr_a[:, :, 1])
            assert np.array_equal(arr_a[:, :, 1], arr_a[:, :, 2])
        a.close()
        b.close()

    # Tiny edge-case image must never crash
    tiny = Image.new("RGB", (2, 2), (100, 120, 140))
    out_tiny = apply_style_print_finish(tiny, "risograph_overprint")
    assert out_tiny.size == (2, 2)
    src.close()
    tiny.close()


def test_new_lora_native_presets_and_print_finish_in_compositor(tmp_path: Path) -> None:
    panel = _make_rich_panel(tmp_path / "p.png")
    for preset_id, expected_border, expected_finish in (
        ("art_nouveau_mucha", "nouveau_gilded", "ukiyoe_washi"),
        ("pixel_art_16bit", "pixel_bevel", "pixel_crisp"),
        ("papercut_diorama", "shadowbox_cut", "gouache_canvas"),
    ):
        preset = resolve_style_preset(preset_id)
        assert preset is not None
        assert preset["page_chrome"]["border_style"] == expected_border
        assert preset["page_chrome"]["print_finish"] == expected_finish
        assert preset["page_chrome"]["gutter_color"] == "#F4F5F8"
        assert preset["preferred_loras"]

        page = Page(
            page_number=1,
            template_id="full_bleed_splash_1panel",
            scene_header="STYLE TEST",
            slots={
                "s1": Slot(
                    slot_id="s1",
                    panel_id="p1_s1",
                    renders=[
                        PanelRender(
                            render_id="r1",
                            image_path=str(panel),
                            width=768,
                            height=768,
                            seed=42,
                            engine_id="blueprint-local",
                        )
                    ],
                )
            },
        )
        out = tmp_path / f"{preset_id}.png"
        meta: dict[str, Any] = {}
        render_koma_page(
            page,
            out,
            comic_title=preset_id,
            metadata_out=meta,
            page_chrome=PageChromeConfig.model_validate(preset["page_chrome"]),
            render_mode=preset["render_mode"],
        )
        assert meta["print_finish"] == expected_finish
        with Image.open(out) as im:
            assert im.size == (1280, 1816)
            assert im.mode == "RGB"
            assert im.getpixel((6, 6)) == (16, 19, 26)
            assert im.getpixel((16, 900)) == (244, 245, 248)


def test_auto_style_lora_binding_and_anti_photoreal_guard(tmp_path: Path, monkeypatch) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    dt_eng = EngineConfig(
        id="dt-local",
        name="DT Local",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
        default_model="nova_anime_xl_f16.ckpt",
    )
    registry = app.state.engine_registry
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="dt-local",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            inventory={
                "loras": [
                    {"file": "ccxl_mucha_art_style_lora_f16.ckpt", "name": "CCXL Mucha"},
                    {"file": "pixel_art_xl_v1.1_lora_f16.ckpt", "name": "Pixel Art XL"},
                ],
                "files": ["ccxl_mucha_art_style_lora_f16.ckpt", "pixel_art_xl_v1.1_lora_f16.ckpt"],
            },
        ),
    )

    proj_mucha = ProjectState(
        slug="mucha-test",
        title="Mucha Test",
        style_preset="art_nouveau_mucha",
        pages=[Page(page_number=1, template_id="full_bleed_splash_1panel")],
    )
    # SDXL checkpoint binds Mucha LoRA + trigger
    matched_sdxl = _resolve_style_preset_loras(proj_mucha, dt_eng, registry, "nova_anime_xl_f16.ckpt")
    assert len(matched_sdxl) == 1
    assert matched_sdxl[0]["file"] == "ccxl_mucha_art_style_lora_f16.ckpt"
    assert matched_sdxl[0]["trigger"] == "ccxl-mucha "

    # Non-SDXL checkpoint (Qwen Image) must NOT bind SDXL LoRA
    matched_qwen = _resolve_style_preset_loras(proj_mucha, dt_eng, registry, "qwen_image_2.1_turbo_q8p.ckpt")
    assert matched_qwen == []

    # Missing LoRA (papercut not in probe inventory) must NOT bind
    proj_paper = ProjectState(
        slug="paper-test",
        title="Paper",
        style_preset="papercut_diorama",
        pages=[Page(page_number=1, template_id="full_bleed_splash_1panel")],
    )
    assert _resolve_style_preset_loras(proj_paper, dt_eng, registry, "nova_anime_xl_f16.ckpt") == []

    # Prompt compilation enforces medium anchor + negative_style_guard + trigger prefix
    rsvc = RenderService(
        config_manager=app.state.config_manager,
        project_store=app.state.project_store,
        sse_bus=app.state.sse_bus,
        engine_registry=registry,
    )
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=["Clockmaker heroine", "velvet coat", "holding brass astrolabe", "moonlit observatory"],
    )
    pos, neg = rsvc._compile_prompts(
        engine=dt_eng,
        slot=slot,
        project=proj_mucha,
        model_name="nova_anime_xl_f16.ckpt",
        ref_labels=[],
        style_lora_triggers=["ccxl-mucha "],
    )
    assert pos.startswith("ccxl-mucha ")
    assert "Alphonse Mucha" in pos
    assert "photorealistic" in neg.lower()


def test_spatial_stereo_audio_drama_panning_reverb_and_mono_fallback(tmp_path: Path, monkeypatch) -> None:
    assert compute_beat_stereo_pan("caption", [0.0, 0.0, 0.4, 0.5], None) == 0.0
    assert compute_beat_stereo_pan("balloon", [0.02, 0.1, 0.42, 0.5], [0.1, 0.1, 0.4, 0.3]) < -0.35
    assert compute_beat_stereo_pan("sfx", [0.58, 0.1, 0.98, 0.5], [0.85, 0.2]) > 0.35

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    eng = EngineConfig(
        id="fake-tts",
        name="Fake TTS",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:5050/v1",
        default_model="kokoro",
    )
    app.state.config_manager.upsert_engine(eng)
    registry = app.state.engine_registry
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="fake-tts",
            adapter="openai_tts",
            status="online",
            online=True,
            active_model="kokoro",
            details={"voices": ["af_heart", "am_onyx"]},
        ),
    )

    class _FakeTts:
        def synthesize_speech(self, _eng, text, **_kwargs):
            freq = 320.0 if "Left" in text else 620.0
            return {"audio_bytes": _tone_wav(freq_hz=freq, dur_sec=0.35), "model": "kokoro", "voice": "af_heart"}

    monkeypatch.setattr(registry, "get_tts_adapter", lambda _a: _FakeTts())

    proj = ProjectState(
        slug="stereo-spatial-test",
        title="Stereo Spatial Test",
        default_tts_engine_id="fake-tts",
        locations={
            "station": LocationProfile(id="station", name="Subway Station", ambient_mood="subway_train"),
        },
        cast={
            "a": CastMember(id="a", name="Aria", voice_id="af_heart"),
            "b": CastMember(id="b", name="Bram", voice_id="am_onyx"),
        },
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        location_id="station",
                        balloons=[
                            Balloon(speaker="Aria", text="Left side callout!", coords=(0.05, 0.1, 0.25, 0.25)),
                            Balloon(speaker="Bram", text="Right side reply!", coords=(0.75, 0.1, 0.95, 0.25)),
                        ],
                        sfx=[SfxItem(text="WHOOSH!", coords=(0.88, 0.5))],
                    )
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    # Stereo spatial mix (default)
    res_stereo = export_audio_drama_mix(
        slug="stereo-spatial-test",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=registry,
        include_ambient=False,
        stereo=True,
        reverb_amount=0.22,
    )
    assert res_stereo["channels"] == 2
    assert res_stereo["stereo"] is True
    assert res_stereo["spatial_panned_beats"] == 3
    wav_path = tmp_path / "projects" / "stereo-spatial-test" / res_stereo["audio_path"]
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64).reshape(-1, 2)
    # First spoken beat (0.05..0.30s) is panned Left -> Left RMS > Right RMS
    sr = res_stereo["sample_rate"]
    seg_left = frames[int(0.05 * sr) : int(0.30 * sr)]
    rms_l1 = float(np.sqrt(np.mean(seg_left[:, 0] ** 2)))
    rms_r1 = float(np.sqrt(np.mean(seg_left[:, 1] ** 2)))
    assert rms_l1 > rms_r1 * 1.4

    # Second spoken beat (~0.75..1.00s) is panned Right -> Right RMS > Left RMS
    seg_right = frames[int(0.74 * sr) : int(0.98 * sr)]
    rms_l2 = float(np.sqrt(np.mean(seg_right[:, 0] ** 2)))
    rms_r2 = float(np.sqrt(np.mean(seg_right[:, 1] ** 2)))
    assert rms_r2 > rms_l2 * 1.4

    # Explicit mono fallback
    res_mono = export_audio_drama_mix(
        slug="stereo-spatial-test",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=registry,
        include_ambient=False,
        stereo=False,
        reverb_amount=0.0,
    )
    assert res_mono["channels"] == 1
    assert res_mono["stereo"] is False
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1


def test_vlm_spread_critic_labels_target_vs_adjacent_pages(tmp_path: Path, monkeypatch) -> None:
    p1_img = _make_rich_panel(tmp_path / "pages" / "page_001.png")
    _make_rich_panel(tmp_path / "pages" / "page_002.png")
    page1 = Page(page_number=1, template_id="full_bleed_splash_1panel", composite_path="pages/page_001.png")
    page2 = Page(page_number=2, template_id="turning_point_4panel", composite_path="pages/page_002.png")

    captured_messages: list[Any] = []

    class _FakeWriter:
        def chat(self, _eng, messages, **_kwargs):
            captured_messages.extend(messages)
            return {"content": '{"cross_panel_consistency_ok": true, "notes": "ok", "issues": []}', "model": "fake-vlm"}

    class _FakeReg:
        def get_writer_adapter(self, _adapter):
            return _FakeWriter()

    fake_eng = EngineConfig(
        id="vlm",
        name="VLM",
        role="writer",
        adapter="lm_studio",
        enabled=True,
        endpoint="http://127.0.0.1:1234",
    )
    import panelpress.qa_service as qa_mod

    monkeypatch.setattr(qa_mod, "_discover_vlm_candidates", lambda _cm, _er: ([(fake_eng, "fake-vlm")], None, "ok"))

    parsed, model = _run_vlm_spread_critic(
        page=page1,
        page_image_path=p1_img,
        adjacent_page=page2,
        project_dir=tmp_path,
        config_manager=object(),
        engine_registry=_FakeReg(),
    )
    assert model == "fake-vlm"
    assert parsed is not None
    user_blocks = captured_messages[1]["content"]
    texts = [b["text"] for b in user_blocks if b.get("type") == "text"]
    joined = "\n".join(texts)
    assert "[Image 1: TARGET PAGE 1" in joined
    assert "[Image 2: ADJACENT REFERENCE PAGE 2" in joined
    assert "continuity reference ONLY" in joined


def test_auto_polish_page_endpoint_and_mcp_tool_repair_defects(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    pdir = app.state.project_store.project_dir("polish-test")
    panel = _make_rich_panel(pdir / "panels" / "p1_s1.png")
    proj = ProjectState(
        slug="polish-test",
        title="Polish Test",
        style_preset="risograph_zine",
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        renders=[
                            PanelRender(
                                render_id="r1",
                                image_path="panels/p1_s1.png",
                                width=768,
                                height=768,
                                seed=1,
                                engine_id="blueprint-local",
                            )
                        ],
                        balloons=[
                            Balloon(
                                speaker="Hero",
                                text="Second line placed above first!",
                                coords=(0.1, 0.72, 0.45, 0.90),
                                lock_coords=True,
                            ),
                            Balloon(
                                speaker="Hero",
                                text="Inverted reading order!",
                                coords=(0.55, 0.08, 0.95, 0.25),
                                lock_coords=True,
                            ),
                        ],
                        sfx=[
                            SfxItem(text="SILENCE", coords=(0.96, 0.04), scale=1.5),
                        ],
                    )
                },
            )
        ],
    )
    assert panel.is_file()
    app.state.project_store.save_project(proj)

    with TestClient(app) as client:
        # Polish via REST
        pol = client.post(
            "/api/projects/polish-test/pages/1/auto-polish",
            json={"use_vlm": False, "save_snapshot": True},
        )
        assert pol.status_code == 200, pol.text
        pdata = pol.json()
        assert pdata["ok"] is True
        assert pdata["snapshot_id"] is not None
        assert len(pdata["fixes_applied"]) >= 2
        actions = {f["action"] for f in pdata["fixes_applied"]}
        assert "canonicalize_sfx" in actions
        assert "clamp_sfx_safe_bounds" in actions
        assert pdata["after_score"] >= pdata["before_score"]
        assert pdata["critic_report"]["sfx_spelling_ok"] is True

        # Verify SFX was canonicalized and clamped safely inside [0.20..0.80]
        saved_sfx = pdata["page"]["slots"]["s1"]["sfx"][0]
        assert saved_sfx["text"] != "SILENCE"
        assert 0.20 <= saved_sfx["coords"][0] <= 0.80
        assert 0.20 <= saved_sfx["coords"][1] <= 0.80

        # Verify MCP auto_polish_page tool works end-to-end
        init_r = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
            },
        )
        sid = init_r.headers.get("Mcp-Session-Id")
        call_r = client.post(
            "/mcp",
            headers={"Mcp-Session-Id": sid} if sid else {},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "auto_polish_page", "arguments": {"slug": "polish-test", "page_number": 1, "use_vlm": False}},
            },
        )
        assert call_r.status_code == 200
        body = call_r.json()["result"]
        assert body["isError"] is False
        assert '"after_score"' in body["content"][0]["text"]


def test_all_23_presets_have_valid_print_finish_and_gutter_invariant() -> None:
    assert len(GENRE_STYLE_PRESETS) == 23
    for pid, preset in GENRE_STYLE_PRESETS.items():
        chrome = PageChromeConfig.model_validate(preset["page_chrome"])
        assert chrome.gutter_color.upper() == "#F4F5F8", f"{pid} violated #F4F5F8 gutter invariant"
