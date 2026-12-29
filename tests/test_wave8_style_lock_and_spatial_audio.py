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
    assert len(GENRE_STYLE_PRESETS) == 29
    for pid, preset in GENRE_STYLE_PRESETS.items():
        chrome = PageChromeConfig.model_validate(preset["page_chrome"])
        assert chrome.gutter_color.upper() == "#F4F5F8", f"{pid} violated #F4F5F8 gutter invariant"


def test_negated_photoreal_never_triggers_photoreal_mode_or_bans_2d_lineart(tmp_path: Path) -> None:
    from panelpress.adapters.drawthings_client import compile_drawthings_prompt

    for preset_id in ("art_nouveau_mucha", "risograph_zine", "ligne_claire_euro", "pixel_art_16bit"):
        preset = resolve_style_preset(preset_id)
        assert preset is not None
        pos, neg = compile_drawthings_prompt(
            positive="Celeste standing inside brass conservatory",
            negative="",
            panel_type="character",
            model_name="anima_aesthetic_1.1_q8p.ckpt",
            art_style=preset["visual_dna"],
        )
        assert "anime, cel shaded, cartoon, manga lineart, 2d flat drawing" not in neg.lower(), (
            f"{preset_id} falsely triggered photoreal negative prompt!"
        )
        assert "hyperrealistic 35mm" not in pos.lower(), (
            f"{preset_id} falsely triggered photoreal positive lead!"
        )

    # Genuine photorealism request still works as expected
    pos_photo, neg_photo = compile_drawthings_prompt(
        positive="Kael sprinting in rain",
        negative="",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        art_style="hyperrealistic cyberpunk 35mm anamorphic film still",
    )
    assert "hyperrealistic 35mm" in pos_photo.lower()
    assert "anime, cel shaded" in neg_photo.lower()

    # RenderService._compile_prompts must NOT treat "NOT photorealistic" as a photoreal override
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    rsvc = RenderService(
        config_manager=app.state.config_manager,
        project_store=app.state.project_store,
        sse_bus=app.state.sse_bus,
        engine_registry=app.state.engine_registry,
    )
    dt_eng = EngineConfig(
        id="dt-local",
        name="DT Local",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
        default_model="qwen_image_2.1_turbo_q8p.ckpt",
    )
    proj = ProjectState(
        slug="riso-guard",
        title="Riso Guard",
        style_preset="risograph_zine",
        cast={
            "hero": CastMember(
                id="hero",
                name="Hero",
                canonical_hair_lock="black bob",
                art_style="2D flat print, NOT photorealistic",
            )
        },
        pages=[Page(page_number=1, template_id="full_bleed_splash_1panel")],
    )
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        character_profile_ids=["hero"],
        chunks=["Hero riding night train", "crimson coat", "looking out window", "neon station"],
    )
    pos_r, neg_r = rsvc._compile_prompts(
        engine=dt_eng,
        slot=slot,
        project=proj,
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        ref_labels=["Hero"],
    )
    assert "risograph" in pos_r.lower()
    assert "anime, cel shaded, cartoon, manga lineart" not in neg_r.lower()
    assert "photorealistic" in neg_r.lower()


def test_max_refs_zero_dit_models_inject_cast_dna_and_anima_anti_multipanel_guard() -> None:
    from panelpress.adapters.drawthings_client import compile_drawthings_prompt

    celeste = CastMember(
        id="celeste",
        name="Celeste",
        canonical_hair_lock="auburn braided crown hair with brass hairpins",
        default_wardrobe="emerald velvet clockmaker coat with gold embroidery",
    )
    pos, neg = compile_drawthings_prompt(
        positive="Celeste raising brass astrolabe aloft inside glass observatory dome",
        negative="",
        panel_type="character",
        model_name="anima_aesthetic_1.1_q8p.ckpt",
        cast={"celeste": celeste},
        character_profile_ids=["celeste"],
        has_references=True,
        reference_labels=["Celeste"],
        art_style=resolve_style_preset("art_nouveau_mucha")["visual_dna"],
    )
    # Anima has max_refs=0 -> must NOT pretend it has a reference portrait and MUST keep hair DNA
    assert "from the reference portrait" not in pos.lower()
    assert "auburn braided crown hair with brass hairpins" in pos.lower()
    # Anima single-panel splash must suppress multi-panel comic grids
    assert "multi-panel" in neg.lower()
    assert "comic page" in neg.lower()
    assert "panel grid" in neg.lower()
    assert "anime, cel shaded, cartoon, manga lineart" not in neg.lower()

    # Art Nouveau Mucha preset must guard against baked poster title banners
    mucha = resolve_style_preset("art_nouveau_mucha")
    assert mucha is not None
    neg_guard_low = mucha["negative_style_guard"].lower()
    assert "poster text" in neg_guard_low
    assert "title banner" in neg_guard_low
    assert "typography" in neg_guard_low


def test_auto_style_lora_binds_on_environment_slots_and_cold_probe_cache(
    tmp_path: Path, monkeypatch
) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    dt_eng = EngineConfig(
        id="dt-env-test",
        name="DT Env Test",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
        default_model="nova_anime_xl_f16.ckpt",
    )
    app.state.config_manager.upsert_engine(dt_eng)
    registry = app.state.engine_registry

    probe_calls = 0

    def _cold_cached(_e):
        return EngineProbeResult(
            engine_id="dt-env-test",
            adapter="draw_things_grpc",
            status="unknown",
            online=False,
        )

    def _warm_probe(_e):
        nonlocal probe_calls
        probe_calls += 1
        return EngineProbeResult(
            engine_id="dt-env-test",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            inventory={
                "loras": [{"file": "ccxl_mucha_art_style_lora_f16.ckpt", "name": "CCXL Mucha"}],
                "files": ["ccxl_mucha_art_style_lora_f16.ckpt"],
            },
        )

    monkeypatch.setattr(registry, "cached_probe", _cold_cached)
    monkeypatch.setattr(registry, "probe", _warm_probe)

    proj = ProjectState(
        slug="mucha-env-test",
        title="Mucha Env Test",
        style_preset="art_nouveau_mucha",
        default_image_engine_id="dt-env-test",
        cast={
            "celeste": CastMember(
                id="celeste",
                name="Celeste",
                lora_name="celeste_char_lora.ckpt",
                lora_strength=0.8,
            )
        },
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        panel_type="environment",
                        character_profile_ids=["celeste"],
                        chunks=[
                            "Grand Belle Epoque glass conservatory exterior",
                            "ornate brass arches and moonlit spires",
                            "serene establishing panorama",
                            "starlit conservatory gardens",
                        ],
                    )
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    # Cold probe cache warms cleanly
    matched = _resolve_style_preset_loras(proj, dt_eng, registry, "nova_anime_xl_f16.ckpt")
    assert probe_calls == 1
    assert len(matched) == 1
    assert matched[0]["file"] == "ccxl_mucha_art_style_lora_f16.ckpt"

    # End-to-end RenderService._render_slot_core attaches style LoRA + trigger on environment slot,
    # while keeping character LoRA excluded on environment slot
    captured_reqs: list[Any] = []

    class _FakeDtAdapter:
        def render_panel(self, _eng, req, emit_event=None):
            from panelpress.adapters.base import AdapterRenderResult

            captured_reqs.append(req)
            _make_rich_panel(req.out_path, size=(req.width, req.height))
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=_eng.id,
                model=req.model or "nova_anime_xl_f16.ckpt",
                sampler="DPM++ 2M Karras",
                steps=24,
                cfg_scale=5.5,
                is_inpaint=False,
                elapsed_sec=0.1,
            )

    monkeypatch.setattr(registry, "get_image_adapter", lambda _a: _FakeDtAdapter())
    rsvc = RenderService(
        config_manager=app.state.config_manager,
        project_store=app.state.project_store,
        sse_bus=app.state.sse_bus,
        engine_registry=registry,
    )
    from panelpress.models import RenderRequest

    rsvc.render_slot(
        "mucha-env-test",
        "s1",
        RenderRequest(engine_id="dt-env-test", model="nova_anime_xl_f16.ckpt", run_qa=False, ensure_cast_sheets=False),
    )
    assert len(captured_reqs) == 1
    req_sent = captured_reqs[0]
    lora_files = [lr["file"] for lr in (req_sent.loras or [])]
    assert "ccxl_mucha_art_style_lora_f16.ckpt" in lora_files
    assert "celeste_char_lora.ckpt" not in lora_files
    assert str(req_sent.prompt).startswith("ccxl-mucha ")


def test_print_finish_risograph_no_wraparound_harmonize_order_and_auto_mode(tmp_path: Path) -> None:
    # Left half pure black, right half bright red -> risograph_overprint must NOT wrap red onto x=0
    split_im = Image.new("RGB", (128, 64), (0, 0, 0))
    draw = ImageDraw.Draw(split_im)
    draw.rectangle([64, 0, 127, 63], fill=(255, 0, 0))
    riso = apply_style_print_finish(split_im, "risograph_overprint", seed_key="edge_test")
    riso_arr = np.asarray(riso)
    assert float(riso_arr[:, 0, 0].mean()) < 45.0, "Risograph shift wrapped right edge onto left border!"
    split_im.close()
    riso.close()

    # print_finish='auto' resolves from border_style instead of silently acting as no-op
    p1 = _make_rich_panel(tmp_path / "p1.png")
    p2 = _make_rich_panel(tmp_path / "p2.png")
    page = Page(
        page_number=1,
        template_id="turning_point_4panel",
        scene_header="AUTO FINISH",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_id="p1_s1",
                renders=[PanelRender(render_id="r1", image_path=str(p1), width=768, height=768, seed=1, engine_id="blueprint-local")],
            ),
            "s2": Slot(
                slot_id="s2",
                panel_id="p1_s2",
                renders=[PanelRender(render_id="r2", image_path=str(p2), width=768, height=768, seed=2, engine_id="blueprint-local")],
            ),
            "s3": Slot(slot_id="s3", panel_id="p1_s3"),
            "s4": Slot(slot_id="s4", panel_id="p1_s4"),
        },
    )
    meta_auto: dict[str, Any] = {}
    out_auto = tmp_path / "auto_riso.png"
    render_koma_page(
        page,
        out_auto,
        comic_title="Auto Finish",
        metadata_out=meta_auto,
        page_chrome=PageChromeConfig(border_style="riso_offset", print_finish="auto"),
        harmonize_tones=True,
    )
    assert meta_auto["print_finish"] == "risograph_overprint"
    assert meta_auto["tone_harmonized"] is True

    # sumie_ink_wash with color render_mode + harmonize_tones=True must stay strict R==G==B inside panels
    meta_sumi: dict[str, Any] = {}
    out_sumi = tmp_path / "sumie_color_mode.png"
    render_koma_page(
        page,
        out_sumi,
        comic_title="Sumi Finish",
        metadata_out=meta_sumi,
        page_chrome=PageChromeConfig(border_style="brush_raw", print_finish="sumie_ink_wash"),
        render_mode="color",
        harmonize_tones=True,
    )
    assert meta_sumi["print_finish"] == "sumie_ink_wash"
    assert meta_sumi["tone_harmonized"] is False
    with Image.open(out_sumi) as sumi_im:
        # Sample interior of s1 (bbox [32, 68, 628, 660])
        crop = np.asarray(sumi_im.crop((120, 160, 480, 520)))
        assert np.array_equal(crop[:, :, 0], crop[:, :, 1])
        assert np.array_equal(crop[:, :, 1], crop[:, :, 2])


def test_spatial_audio_position_pan_no_neg_zero_and_decorrelated_ambient(
    tmp_path: Path, monkeypatch
) -> None:
    import math

    # Centered splash SFX must return +0.0 (never -0.0)
    center_pan = compute_beat_stereo_pan("sfx", [0.0187, 0.0352, 0.9812, 0.9868], None)
    assert center_pan == 0.0
    assert math.copysign(1.0, center_pan) > 0.0

    # Position fallback pans left/right across splash panel even when item_coords is None
    assert compute_beat_stereo_pan("sfx", [0.02, 0.03, 0.98, 0.98], None, position="bottom_right") > 0.25
    assert compute_beat_stereo_pan("balloon", [0.02, 0.03, 0.98, 0.98], None, position="top_left") < -0.25

    # Stereo ambient bed uses uncorrelated loop-phase shift (not 14ms Haas precedence delay)
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    proj = ProjectState(
        slug="ambient-decorr-test",
        title="Ambient Decorr",
        locations={"forest": LocationProfile(id="forest", name="Whispering Woods", ambient_mood="forest_wind")},
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        location_id="forest",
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
                    )
                },
            )
        ],
    )
    pdir = app.state.project_store.project_dir("ambient-decorr-test")
    _make_rich_panel(pdir / "panels" / "p1_s1.png")
    app.state.project_store.save_project(proj)

    res = export_audio_drama_mix(
        slug="ambient-decorr-test",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        include_ambient=True,
        include_sfx=False,
        stereo=True,
        reverb_amount=0.0,
    )
    wav_path = pdir / res["audio_path"]
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        sr = wf.getframerate()
        frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64).reshape(-1, 2)
    lag_14ms = int(round(0.014 * sr))
    left_mid = frames[int(0.2 * sr) : int(1.6 * sr), 0]
    right_shifted = frames[int(0.2 * sr) - lag_14ms : int(1.6 * sr) - lag_14ms, 1]
    corr_14ms = abs(float(np.corrcoef(left_mid, right_shifted)[0, 1]))
    assert corr_14ms < 0.25, f"Ambient L/R still correlated at 14ms Haas lag ({corr_14ms:.3f})!"


def test_auto_polish_preserves_unresolved_vlm_issues_and_relocates_auto_face_overlap(
    tmp_path: Path,
) -> None:
    from panelpress.models import PageCriticIssue, PageCriticReport, VlmQaReport

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    pdir = app.state.project_store.project_dir("polish-vlm-preserve")
    _make_rich_panel(pdir / "panels" / "p1_s1.png")
    proj = ProjectState(
        slug="polish-vlm-preserve",
        title="Polish VLM Preserve",
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                critic_report=PageCriticReport(
                    passed=False,
                    score=76,
                    mode="vlm_hybrid",
                    vlm_model="fake-vlm",
                    issues=[
                        PageCriticIssue(
                            code="TEMPLATE_MISMATCH",
                            severity="warning",
                            slot_id="s1",
                            message="Splash split into 3 sub-panels.",
                            details={"source": "vlm_hybrid"},
                        ),
                        PageCriticIssue(
                            code="BALLOON_FACE_OVERLAP",
                            severity="warning",
                            slot_id="s1",
                            message="Balloon sits directly over the character face.",
                            details={"source": "vlm_hybrid"},
                        ),
                        PageCriticIssue(
                            code="SFX_PLACEMENT",
                            severity="warning",
                            slot_id="s1",
                            message="SFX pressed against top-right panel edge.",
                            details={"source": "vlm_hybrid"},
                        ),
                    ],
                ),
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
                                qa_report=VlmQaReport(
                                    passed=True,
                                    score=90,
                                    face_bbox=(0.35, 0.15, 0.65, 0.42),
                                ),
                            )
                        ],
                        balloons=[
                            Balloon(
                                speaker="Celeste",
                                text="The sky remembers us.",
                                position="auto",
                                coords=None,
                                lock_coords=False,
                            )
                        ],
                        sfx=[
                            SfxItem(text="CHIME!", position="top_right", coords=None, scale=1.0),
                        ],
                    )
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    with TestClient(app) as client:
        # 1st polish (use_vlm=False): fixes auto balloon face overlap + SFX placement,
        # but MUST preserve unresolved TEMPLATE_MISMATCH (no false jump to 100!)
        res1 = client.post(
            "/api/projects/polish-vlm-preserve/pages/1/auto-polish",
            json={"use_vlm": False, "save_snapshot": True},
        )
        assert res1.status_code == 200, res1.text
        d1 = res1.json()
        actions1 = {f["action"] for f in d1["fixes_applied"]}
        assert "relocate_balloon_away_from_face" in actions1
        assert "clamp_sfx_safe_bounds" in actions1
        assert d1["page"]["slots"]["s1"]["balloons"][0]["position"] != "auto"
        assert d1["page"]["slots"]["s1"]["sfx"][0]["position"] == "auto"

        issue_codes_after = [i["code"] for i in d1["critic_report"]["issues"]]
        assert "TEMPLATE_MISMATCH" in issue_codes_after
        assert "BALLOON_FACE_OVERLAP" not in issue_codes_after
        assert "SFX_PLACEMENT" not in issue_codes_after
        assert d1["critic_report"]["mode"] == "vlm_hybrid"
        assert d1["after_score"] < 100

        # 2nd polish with 0 fixes remaining must preserve the vlm_hybrid report intact
        res2 = client.post(
            "/api/projects/polish-vlm-preserve/pages/1/auto-polish",
            json={"use_vlm": False, "save_snapshot": True},
        )
        assert res2.status_code == 200
        d2 = res2.json()
        assert d2["fixes_applied"] == []
        assert d2["critic_report"]["mode"] == "vlm_hybrid"
        assert any(i["code"] == "TEMPLATE_MISMATCH" for i in d2["critic_report"]["issues"])


def test_llms_txt_reports_live_23_styles_count(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    with TestClient(app) as client:
        r = client.get("/llms.txt")
        assert r.status_code == 200
        assert "29 styles" in r.text
        assert "30 Koma-Wari" in r.text
        assert "auto_polish_page" in r.text
