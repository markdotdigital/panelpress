"""Wave 12 tests: Adaptive Musical Score Engine, Storyboard REST/Parser, Episode Reel Stitcher,
Saliency-Aware Balloon Placement, 31 Styles, 32 Templates, Lumina-Image-2.0 Registry & 68 MCP Tools."""

from __future__ import annotations

import io
import json
import math
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult
from panelpress.app import create_app
from panelpress.audio_service import build_playback_script, export_audio_drama_mix, get_audio_catalog
from panelpress.compositor.koma import apply_style_print_finish, render_koma_page
from panelpress.compositor.lettering import _score_corner_collision, resolve_balloon_placement
from panelpress.compositor.video_export import (
    export_episode_reel_video,
    export_motion_comic_video,
    resolve_ffmpeg_binary,
)
from panelpress.mcp_server import MCP_RESOURCES, MCP_TOOLS, build_mcp_server_for_app
from panelpress.model_registry import get_model_registry
from panelpress.models import Balloon, Caption, EngineConfig, Page, ProjectState, SfxItem, Slot
from panelpress.project_store import ProjectStore
from panelpress.score_synth import (
    SCORE_THEMES,
    infer_music_theme,
    list_music_themes,
    synthesize_music_score_wav,
)
from panelpress.storyboard_service import (
    choose_storyboard_template,
    parse_script_text_to_scenes,
    scaffold_storyboard_for_project,
)
from panelpress.style_presets import GENRE_STYLE_PRESETS, resolve_style_preset
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W, resolve_template_id


def _make_rich_panel(path: Path, size: tuple[int, int] = (768, 768)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (24, 34, 58))
    draw = ImageDraw.Draw(im)
    for y in range(0, size[1], 12):
        draw.line([(0, y), (size[0], y)], fill=(30 + (y % 40), 48, 76), width=2)
    draw.ellipse([size[0] // 4, size[1] // 4, size[0] * 3 // 4, size[1] * 3 // 4], fill=(180, 120, 75))
    im.save(path, format="PNG")
    return path


def _tone_wav(freq_hz: float = 440.0, dur_sec: float = 0.35, sr: int = 24000) -> bytes:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.25 * np.sin(2.0 * math.pi * freq_hz * t)
    pcm = np.clip(np.rint(sig * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_wave12_31_styles_32_templates_and_new_print_finishes(tmp_path: Path) -> None:
    assert len(GENRE_STYLE_PRESETS) == 31
    assert len(KOMA_TEMPLATES) == 32

    # Resolve new styles and aliases
    vw = resolve_style_preset("vaporwave")
    bc = resolve_style_preset("botanical")
    assert vw is not None and vw["id"] == "vaporwave_dreamscape"
    assert vw["page_chrome"]["border_style"] == "vaporwave_chrome"
    assert vw["page_chrome"]["print_finish"] == "vhs_chromatic_bloom"
    assert bc is not None and bc["id"] == "botanical_illuminated_codex"
    assert bc["page_chrome"]["border_style"] == "codex_filigree"
    assert bc["page_chrome"]["print_finish"] == "gilded_parchment"

    # Resolve new templates & verify geometry invariants (1280x1816 bounds, 64px-aligned native_size)
    assert resolve_template_id("anamorphic_4tier") == "cinema_anamorphic_4tier"
    assert resolve_template_id("radial_impact") == "radial_impact_5panel"
    for tid in ("cinema_anamorphic_4tier", "radial_impact_5panel"):
        meta = KOMA_TEMPLATES[tid]
        for sl in meta["slots"]:
            x0, y0, x1, y1 = sl["bbox"]
            assert 0 <= x0 < x1 <= PAGE_W
            assert 0 <= y0 < y1 <= PAGE_H
            nw, nh = sl["native_size"]
            assert nw % 64 == 0 and nh % 64 == 0
            for px, py in sl["polygon"]:
                assert 0 <= px <= PAGE_W and 0 <= py <= PAGE_H

    # Composite both new styles + new templates end-to-end with bespoke print finishes
    panel_p = _make_rich_panel(tmp_path / "panels" / "p1_s1.png")
    for style_id, tpl_id in (
        ("vaporwave_dreamscape", "cinema_anamorphic_4tier"),
        ("botanical_illuminated_codex", "radial_impact_5panel"),
    ):
        preset = resolve_style_preset(style_id)
        assert preset is not None
        page = Page(
            page_number=1,
            template_id=tpl_id,
            scene_header=f"Test {style_id}",
            slots={
                sid: Slot(slot_id=sid, panel_id=f"p1_{sid}")
                for sid in KOMA_TEMPLATES[tpl_id]["slot_ids"]
            },
        )
        # Apply print finish directly too
        with Image.open(panel_p) as src:
            fin = apply_style_print_finish(src, preset["page_chrome"]["print_finish"], seed_key=style_id)
            assert fin.size == src.size and fin.mode == "RGB"
            fin.close()
        out_png = tmp_path / f"page_{style_id}.png"
        render_koma_page(
            page,
            str(out_png),
            comic_title="WAVE12 TEST",
            project_root=tmp_path,
            page_chrome=preset["page_chrome"],
        )
        with Image.open(out_png) as comp:
            assert comp.size == (PAGE_W, PAGE_H) and comp.mode == "RGB"


def test_wave12_lumina_image_2_0_registered_and_ranked() -> None:
    reg = get_model_registry()
    spec = reg.resolve("Alpha-VLLM/Lumina-Image-2.0")
    assert spec is not None
    assert spec.id == "lumina_image_2_0"
    assert spec.family == "lumina"
    assert spec.recommended_genres.get("art_deco_gilded_noir", 0) >= 95
    assert spec.recommended_genres.get("vaporwave_dreamscape", 0) >= 95
    assert spec.recommended_genres.get("botanical_illuminated_codex", 0) >= 95


def test_wave12_adaptive_music_score_engine_all_10_themes_and_sidechain_ducking(
    tmp_path: Path, monkeypatch
) -> None:
    assert len(SCORE_THEMES) == 10
    assert len(list_music_themes()) == 10
    assert infer_music_theme(style_preset="art_deco_gilded_noir") == "art_deco_jazz"
    assert infer_music_theme(style_preset="vaporwave_dreamscape") == "cyber_synthwave"
    assert infer_music_theme(style_preset="botanical_illuminated_codex") == "whimsical_storybook"
    assert infer_music_theme(style_preset="ukiyoe_woodblock") == "edo_shamisen"
    assert infer_music_theme(style_preset="pixel_art_16bit") == "chiptune_16bit"
    assert infer_music_theme(explicit_theme="gothic_cathedral") == "gothic_cathedral"

    # Every single theme produces valid stereo 24kHz PCM16 WAV under ceiling with non-zero RMS
    for theme in SCORE_THEMES:
        wav_bytes = synthesize_music_score_wav(theme, duration_sec=4.0, sample_rate=24000, stereo=True)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getframerate() == 24000
            frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(frames * frames)))
        peak = float(np.max(np.abs(frames)))
        assert 0.04 <= rms <= 0.16, f"Unexpected RMS {rms:.4f} for {theme}"
        assert peak <= 0.50, f"Peak {peak:.4f} exceeded 0.50 underscore ceiling for {theme}"

    # Verify playback script + Audio Drama mix integrate 4th Music channel cleanly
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
            details={"voices": ["af_heart"]},
        ),
    )

    class _FakeTts:
        def synthesize_speech(self, _eng, _text, **_kwargs):
            return {"audio_bytes": _tone_wav(420.0, 0.4), "model": "kokoro", "voice": "af_heart"}

    monkeypatch.setattr(registry, "get_tts_adapter", lambda _a: _FakeTts())

    proj = ProjectState(
        slug="music-mix-test",
        title="Gilded Midnight",
        style_preset="art_deco_gilded_noir",
        default_tts_engine_id="fake-tts",
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Nora", text="The clock strikes twelve.")],
                    )
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)
    pdir = app.state.project_store.project_dir("music-mix-test")
    script = build_playback_script(
        proj,
        pdir,
        config_manager=app.state.config_manager,
        engine_registry=registry,
    )
    assert script["default_music_theme"] == "art_deco_jazz"
    assert "art_deco_jazz" in script["music_beds"]
    assert script["beats"][0]["music_theme"] == "art_deco_jazz"
    assert script["beats"][0]["music_bed_url"].endswith(".wav")

    mix = export_audio_drama_mix(
        slug="music-mix-test",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=registry,
        include_ambient=False,
        include_music=True,
        music_gain=0.25,
        stereo=True,
    )
    assert mix["include_music"] is True
    assert mix["music_theme"] == "art_deco_jazz"
    assert (pdir / mix["audio_path"]).is_file()

    # Audio catalog API
    client = TestClient(app)
    cat_resp = client.get("/api/audio/catalog")
    assert cat_resp.status_code == 200
    cat_data = cat_resp.json()
    assert len(cat_data["sfx_categories"]) == 20
    assert len(cat_data["ambient_beds"]) == 16
    assert len(cat_data["music_themes"]) == 10
    assert len(get_audio_catalog()["music_themes"]) == 10


def test_wave12_saliency_aware_balloon_placement_avoids_busy_art_pocket() -> None:
    """On a non-human panel with busy detail on the left and calm sky on the right,
    saliency scoring must prefer the calm negative-space corner."""
    w, h = 640, 640
    im = Image.new("RGB", (w, h), (18, 28, 52))  # calm night sky backdrop
    draw = ImageDraw.Draw(im)
    # Paint intricate high-contrast mechanical geometry in the top-left quadrant
    for i in range(10, 290, 12):
        draw.rectangle([i, 10, i + 6, 260], fill=(245, 220, 60))
        draw.line([(10, i), (290, 290 - i)], fill=(255, 80, 40), width=3)

    busy_score = _score_corner_collision(im, (12, 12, 260, 140))
    calm_score = _score_corner_collision(im, (380, 12, 628, 140))
    assert busy_score > calm_score + 0.35

    pos_name, box = resolve_balloon_placement(
        im,
        bw=210.0,
        bh=84.0,
        is_caption=False,
        requested_pos="auto",
        is_closeup=False,
        face_info={"face_bbox": None, "eye_band_bbox": None, "all_face_bboxes": [], "all_eye_band_bboxes": []},
        placed_boxes=[],
        text="Clear sky ahead!",
    )
    # Must NOT land inside the busy top-left quadrant (x < 300, y < 260)
    assert not (box[0] < 240 and box[1] < 200), f"Balloon landed on busy art at {pos_name}: {box}"


def test_wave12_storyboard_parser_and_rest_endpoint(tmp_path: Path) -> None:
    raw_script = """
SCENE 1: Rooftop Chase [pacing: anamorphic]
- Wide neon rain skyline | CAPTION: Midnight over Sector 7. [SFX: THUNDER]
- Hero leaps the parapet | KIRA (shout): "Stop right there!" [SFX: WHOOSH]
- Close-up on brass cipher | KIRA (whisper): "Got it."
- Rival vanishes into steam | RIVAL: "Not today."

SCENE 2: Vault Climax [pacing: radial]
- Doors blow open [SFX: KABOOM]
- Sparks rain down
- Kira blocks the blade | KIRA: "Hold!" [SFX: SHING]
- Gears freeze
- Center impact flash [SFX: ZZZT]
"""
    scenes = parse_script_text_to_scenes(raw_script)
    assert len(scenes) == 2
    assert len(scenes[0]["beats"]) == 4
    assert scenes[0]["beats"][1]["dialogue_style"] == "shout"
    assert scenes[0]["beats"][2]["dialogue_style"] == "whisper"
    assert scenes[0]["beats"][0]["caption"] == "Midnight over Sector 7."
    assert scenes[0]["beats"][0]["sfx"] == "THUNDER"
    assert choose_storyboard_template(4, "anamorphic") == "cinema_anamorphic_4tier"
    assert choose_storyboard_template(5, "radial") == "radial_impact_5panel"

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)
    r_create = client.post("/api/projects", json={"slug": "sb-wizard-test", "title": "Storyboard Test"})
    assert r_create.status_code == 201

    # Dry-run preview must NOT mutate project pages
    r_prev = client.post(
        "/api/projects/sb-wizard-test/storyboard",
        json={"script_text": raw_script, "style_preset": "vaporwave_dreamscape", "dry_run": True},
    )
    assert r_prev.status_code == 200
    prev_data = r_prev.json()
    assert prev_data["dry_run"] is True
    assert prev_data["pages_storyboarded"] == 2
    assert prev_data["pages"][0]["template_id"] == "cinema_anamorphic_4tier"
    assert prev_data["pages"][1]["template_id"] == "radial_impact_5panel"
    assert len(app.state.project_store.get_project("sb-wizard-test").pages) == 1

    # Commit build -> scaffolds 2 pages + applies style preset
    r_build = client.post(
        "/api/projects/sb-wizard-test/storyboard",
        json={"script_text": raw_script, "style_preset": "vaporwave_dreamscape", "dry_run": False},
    )
    assert r_build.status_code == 200
    b_data = r_build.json()
    assert b_data["pages_storyboarded"] == 2
    assert b_data["applied_style_preset"] == "vaporwave_dreamscape"
    saved_proj = app.state.project_store.get_project("sb-wizard-test")
    assert len(saved_proj.pages) == 2
    assert saved_proj.pages[0].template_id == "cinema_anamorphic_4tier"
    assert saved_proj.pages[1].template_id == "radial_impact_5panel"
    assert saved_proj.style_preset == "vaporwave_dreamscape"

    # Empty script text and invalid style_preset fail cleanly with 422 even in dry_run
    r_empty = client.post("/api/projects/sb-wizard-test/storyboard", json={"script_text": "   "})
    assert r_empty.status_code == 422
    r_bad_style = client.post(
        "/api/projects/sb-wizard-test/storyboard",
        json={"script_text": raw_script, "style_preset": "nonexistent_style_xyz", "dry_run": True},
    )
    assert r_bad_style.status_code == 422

    # Missing chapter in async episode-reel fails fast with 404 before returning 202
    r_bad_reel = client.post(
        "/api/projects/sb-wizard-test/export/episode-reel",
        json={"chapter_slugs": ["sb-wizard-test", "does-not-exist-ch"], "async_mode": True},
    )
    assert r_bad_reel.status_code == 404

    # Direct service helper sanity
    res_dry = scaffold_storyboard_for_project(
        project_store=app.state.project_store,
        slug="sb-wizard-test",
        script_text="SCENE 1: Epilogue\n- Sunset horizon | CAPTION: The end.",
        dry_run=True,
    )
    assert res_dry["pages"][0]["template_id"] == "full_bleed_splash_1panel"


def test_wave12_episode_reel_stitcher_and_mcp_68_tools(tmp_path: Path, monkeypatch) -> None:
    assert len(MCP_TOOLS) == 78
    tool_names = {t["name"] for t in MCP_TOOLS}
    assert "export_episode_reel" in tool_names
    assert "list_audio_catalog" in tool_names
    res_uris = {r["uri"] for r in MCP_RESOURCES}
    assert "panelpress://catalog/audio" in res_uris

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )

    # Create 2 short chapters and stitch them into a unified Episode Reel MP4 + unified .srt/.vtt
    for slug, title, style_id, line in (
        ("ep-ch1", "Meridian Chapter 1", "art_deco_gilded_noir", "Chapter one opens in gold."),
        ("ep-ch2", "Meridian Chapter 2", "chiaroscuro_charcoal_sketch", "Chapter two fades to charcoal."),
    ):
        proj = ProjectState(
            slug=slug,
            title=title,
            style_preset=style_id,
            pages=[
                Page(
                    page_number=1,
                    template_id="full_bleed_splash_1panel",
                    slots={
                        "s1": Slot(
                            slot_id="s1",
                            panel_id="p1_s1",
                            captions=[Caption(text=line)],
                            sfx=[SfxItem(text="CHIME!")],
                        )
                    },
                )
            ],
        )
        pdir = app.state.project_store.project_dir(slug)
        _make_rich_panel(pdir / "panels" / "p1_s1.png")
        app.state.project_store.save_project(proj)

    if resolve_ffmpeg_binary():
        # Verify motion comic passes include_music cleanly
        mc_res = export_motion_comic_video(
            slug="ep-ch1",
            project_store=app.state.project_store,
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            fps=12,
            include_music=True,
            music_gain=0.22,
            synthesize_missing=False,
        )
        assert mc_res["include_music"] is True
        assert mc_res["music_theme"] == "art_deco_jazz"

        reel = export_episode_reel_video(
            primary_slug="ep-ch1",
            chapter_slugs=["ep-ch1", "ep-ch2"],
            project_store=app.state.project_store,
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            aspect_ratio="landscape",
            fps=12,
            include_chapter_bumpers=True,
            bumper_sec=1.0,
            include_music=True,
            synthesize_missing=False,
        )
        assert reel["ok"] is True
        assert reel["chapter_count"] == 2
        assert reel["chapter_slugs"] == ["ep-ch1", "ep-ch2"]
        assert reel["duration_sec"] > 2.5
        pdir1 = app.state.project_store.project_dir("ep-ch1")
        assert (pdir1 / reel["video_path"]).is_file()
        assert (pdir1 / reel["srt_path"]).is_file()
        assert (pdir1 / reel["vtt_path"]).is_file()
        srt_text = (pdir1 / reel["srt_path"]).read_text(encoding="utf-8")
        assert "Chapter one opens in gold." in srt_text
        assert "Chapter two fades to charcoal." in srt_text

    # Verify MCP server list_audio_catalog + panelpress://catalog/audio resource
    import asyncio

    server = build_mcp_server_for_app(app)

    async def _check_mcp() -> None:
        cat_call = await server.call_tool("list_audio_catalog", {})
        assert not cat_call.get("isError")
        payload = json.loads(cat_call["content"][0]["text"])
        assert len(payload["music_themes"]) == 10
        res_audio = await server.read_resource("panelpress://catalog/audio")
        assert res_audio is not None
        res_payload = json.loads(res_audio["contents"][0]["text"])
        assert len(res_payload["sfx_categories"]) == 20
        assert len(res_payload["music_themes"]) == 10

    asyncio.run(_check_mcp())


def test_storyboard_beat_list_sfx_prompt_and_style_aliases(tmp_path: Path) -> None:
    """List-formatted SFX, prompt/style aliases, and explicit balloons normalize cleanly without Python repr brackets."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project(slug="sb-alias-test", title="Alias Test", page_count=1, include_covers=False)
    res = scaffold_storyboard_for_project(
        project_store=store,
        slug="sb-alias-test",
        scenes=[
            {
                "title": "Alias Scene",
                "template_id": "cinematic_flashback_4panel",
                "beats": [
                    {
                        "prompt": "Rain-slick Art Deco observatory spire at twilight",
                        "speaker": "Aurelia",
                        "dialogue": "Listen closely.",
                        "style": "whisper",
                        "sfx": ["WIND", {"text": "CHIME", "position": "top_left"}],
                        "balloons": [{"speaker": "Julian", "text": "Already heard it.", "style": "thought"}],
                    }
                ],
            }
        ],
    )
    assert res["ok"] is True
    proj = store.get_project("sb-alias-test")
    s1 = proj.pages[0].slots["s1"]
    assert s1.chunks[0] == "Rain-slick Art Deco observatory spire at twilight"
    assert [x.text for x in s1.sfx] == ["WIND", "CHIME"]
    assert s1.sfx[1].position == "top_left"
    assert not any("[" in x.text or "'" in x.text for x in s1.sfx)
    assert [(b.speaker, b.style, b.text) for b in s1.balloons] == [
        ("Julian", "thought", "Already heard it."),
        ("Aurelia", "whisper", "Listen closely."),
    ]


def test_wave12_score_loop_seam_continuity_cache_isolation_and_crossfade_smoothness(
    tmp_path: Path, monkeypatch
) -> None:
    """All 10 themes loop cleanly at 4s/8s, cache keys isolate duration/endpoint, external music_endpoint is wired,
    and theme transitions fade out the outgoing score to eliminate step clicks."""
    from panelpress.models import LocationProfile
    from panelpress.score_synth import ensure_music_score_wav

    # 1. Zero loop-boundary click across all 10 themes at both 4.0s and 8.0s
    for dur in (4.0, 8.0):
        for theme in SCORE_THEMES:
            raw = synthesize_music_score_wav(theme, duration_sec=dur, sample_rate=24000, stereo=True)
            with wave.open(io.BytesIO(raw), "rb") as wf:
                arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0
            seam_jump = float(np.max(np.abs(arr[-1] - arr[0])))
            p995 = float(np.percentile(np.max(np.abs(np.diff(arr, axis=0)), axis=1), 99.5))
            assert seam_jump <= max(0.025, p995 * 2.4), (
                f"Loop seam discontinuity on {theme} ({dur}s): {seam_jump:.4f} vs p99.5 {p995:.4f}"
            )

    # 2. Duration cache isolation
    pdir = tmp_path / "cache_proj"
    m4 = ensure_music_score_wav("cache-proj", pdir, "cyber_synthwave", duration_sec=4.0)
    m8 = ensure_music_score_wav("cache-proj", pdir, "cyber_synthwave", duration_sec=8.0)
    assert abs(m4["duration_sec"] - 4.0) < 0.05
    assert abs(m8["duration_sec"] - 8.0) < 0.05
    assert m4["cache_key"] != m8["cache_key"]

    # 3. External music_endpoint actually wired through build_playback_script + corrupt response fallback
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    called_eps: list[str] = []

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self, _n: int = -1) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    ext_wav = _tone_wav(330.0, 2.0)

    def _fake_urlopen(req, timeout=25.0):  # noqa: ARG001
        called_eps.append(req.full_url)
        return _FakeResp(ext_wav)

    class _FakeOpener:
        def open(self, req, timeout=25.0):
            return _fake_urlopen(req, timeout=timeout)

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a, **_kw: _FakeOpener())
    app.state.config_manager.upsert_engine(
        EngineConfig(
            id="neural-music",
            name="Neural Score",
            role="tts",
            adapter="openai_tts",
            enabled=True,
            endpoint="http://127.0.0.1:9001/v1",
            extra={"music_endpoint": "http://127.0.0.1:9002/score", "music_model": "musicgen-small"},
        )
    )
    proj = ProjectState(
        slug="xfade-proj",
        title="Untitled",
        style_preset=None,
        locations={
            "loc_a": LocationProfile(id="loc_a", name="Alley", ambient_mood="noir_jazz_lounge"),
            "loc_b": LocationProfile(id="loc_b", name="Cathedral", ambient_mood="cathedral_organ"),
        },
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={"s1": Slot(slot_id="s1", panel_id="p1_s1", location_id="loc_a", captions=[Caption(text="Jazz scene.")])},
            ),
            Page(
                page_number=2,
                template_id="full_bleed_splash_1panel",
                slots={"s1": Slot(slot_id="s1", panel_id="p2_s1", location_id="loc_b", captions=[Caption(text="Organ scene.")])},
            ),
        ],
    )
    app.state.project_store.save_project(proj)
    xpdir = app.state.project_store.project_dir("xfade-proj")
    script = build_playback_script(
        proj,
        xpdir,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
    )
    assert called_eps and called_eps[0] == "http://127.0.0.1:9002/score"
    assert script["music_beds"]["art_deco_jazz"]["model"] == "musicgen-small"

    # Disable external engine so procedural stereo themes test crossfade smoothness
    app.state.config_manager.upsert_engine(
        EngineConfig(
            id="neural-music",
            name="Neural Score",
            role="tts",
            adapter="openai_tts",
            enabled=False,
            endpoint="http://127.0.0.1:9001/v1",
            extra={"music_endpoint": "http://127.0.0.1:9002/score"},
        )
    )
    mix = export_audio_drama_mix(
        slug="xfade-proj",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        include_ambient=False,
        include_music=True,
        music_gain=0.5,
        synthesize_missing=False,
        stereo=True,
    )
    timings = mix["beat_timings"]
    with wave.open(str(xpdir / mix["audio_path"]), "rb") as wf:
        sr = wf.getframerate()
        arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0
    boundary = int(round(timings[1]["start_sec"] * sr))
    step_at_boundary = float(np.max(np.abs(arr[boundary] - arr[boundary - 1])))
    assert step_at_boundary < 0.04, f"Hard click at music crossfade boundary: {step_at_boundary:.4f}"

    # Verify /playback/synthesize forwards music_theme and regenerates missing WAV on disk
    client = TestClient(app)
    r_syn = client.post(
        "/api/projects/xfade-proj/playback/synthesize",
        json={"beat_id": "b_0001", "music_theme": "edo_shamisen"},
    )
    assert r_syn.status_code == 200
    mus_url = r_syn.json()["music_bed_url"]
    mus_fname = mus_url.rsplit("/files/audio/", 1)[-1]
    mus_file = xpdir / "audio" / mus_fname
    assert mus_file.is_file()
    mus_file.unlink()
    r_syn2 = client.post(
        "/api/projects/xfade-proj/playback/synthesize",
        json={"beat_id": "b_0001", "music_theme": "edo_shamisen"},
    )
    assert r_syn2.status_code == 200
    assert mus_file.is_file()


def test_wave12_episode_reel_preserves_standalone_exports_cancellation_and_empty_slugs(
    tmp_path: Path,
) -> None:
    """Episode Reel must NEVER overwrite standalone chapter exports, must report include_music=False
    when music_gain=0, reject chapter_slugs=[], and abort cleanly on cancel_event."""
    import threading

    import pytest

    from panelpress.adapters.cloud_image import RenderCancelledError

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    for slug, title, text in (
        ("iso-ch1", "Isolated Ch 1", "Standalone title-card chapter."),
        ("iso-ch2", "Isolated Ch 2", ""),
    ):
        proj = ProjectState(
            slug=slug,
            title=title,
            style_preset="art_deco_gilded_noir",
            pages=[
                Page(
                    page_number=1,
                    template_id="full_bleed_splash_1panel",
                    slots={
                        "s1": Slot(
                            slot_id="s1",
                            panel_id="p1_s1",
                            captions=[Caption(text=text)] if text else [],
                        )
                    },
                )
            ],
        )
        pdir = app.state.project_store.project_dir(slug)
        _make_rich_panel(pdir / "panels" / "p1_s1.png")
        app.state.project_store.save_project(proj)

    client = TestClient(app)
    for async_flag in (False, True):
        r_empty = client.post(
            "/api/projects/iso-ch1/export/episode-reel",
            json={"chapter_slugs": [], "async_mode": async_flag},
        )
        assert r_empty.status_code == 400

    if not resolve_ffmpeg_binary():
        return

    mc1 = export_motion_comic_video(
        slug="iso-ch1",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        fps=12,
        include_title_card=True,
        title_card_sec=2.0,
        include_music=True,
        synthesize_missing=False,
    )
    pdir1 = app.state.project_store.project_dir("iso-ch1")
    mp4_before = (pdir1 / mc1["video_path"]).read_bytes()
    srt_before = (pdir1 / mc1["srt_path"]).read_text(encoding="utf-8")
    wav_before = (pdir1 / mc1["audio_path"]).read_bytes()
    assert "00:00:02,000" in srt_before

    reel = export_episode_reel_video(
        primary_slug="iso-ch1",
        chapter_slugs=["iso-ch1", "iso-ch2"],
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        fps=12,
        include_chapter_bumpers=True,
        bumper_sec=1.0,
        include_music=True,
        music_gain=0.0,
        synthesize_missing=False,
    )
    assert reel["ok"] is True
    assert reel["include_music"] is False
    # Standalone chapter 1 exports must be byte-for-byte untouched!
    assert (pdir1 / mc1["video_path"]).read_bytes() == mp4_before
    assert (pdir1 / mc1["srt_path"]).read_text(encoding="utf-8") == srt_before
    assert (pdir1 / mc1["audio_path"]).read_bytes() == wav_before
    # No leftover staging directories
    assert not list((pdir1 / "exports").glob(".ep_reel_stage_*"))

    # Pre-cancelled event aborts cleanly without leaving staging artifacts
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(RenderCancelledError):
        export_episode_reel_video(
            primary_slug="iso-ch1",
            chapter_slugs=["iso-ch1", "iso-ch2"],
            project_store=app.state.project_store,
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            fps=12,
            synthesize_missing=False,
            cancel_event=cancel_ev,
        )
    assert not list((pdir1 / "exports").glob(".ep_reel_stage_*"))


def test_wave12_storyboard_parser_hardening_and_dry_run_parity(tmp_path: Path) -> None:
    """Natural [SHOT: ...] phrases, multi-dialogue, multi-SFX, colon-free SCENE headers,
    SFX-protected Page 1 reuse, and accurate dry-run page numbers all work end-to-end."""
    store = ProjectStore(tmp_path / "projects")
    store.create_project(slug="sb-hard", title="Hardening Test", page_count=1, include_covers=False)

    script = (
        "SCENE 1\n"
        '- Rooftop standoff [SHOT: dramatic close] | KIRA: "Freeze!" | RIVAL (shout): "Never!" [SFX: BOOM] [SFX: CRASH]\n'
        "SCENE 2 [pacing: radial]\n"
        "- Flashback spire [SHOT: cinematic wide]\n"
    )
    scenes = parse_script_text_to_scenes(script)
    assert len(scenes) == 2
    assert scenes[0]["title"] == "Scene 1"
    assert scenes[0]["beats"][0]["shot_scale"] == "close_up"
    assert len(scenes[0]["beats"][0]["balloons"]) == 2
    assert scenes[0]["beats"][0]["sfx"] == ["BOOM", "CRASH"]
    assert scenes[1]["beats"][0]["shot_scale"] == "wide_shot"

    # Put SFX on Page 1 -> must NOT be overwritten when replace_existing_empty=True
    p0 = store.get_project("sb-hard")
    p0.pages[0].slots["s1"].sfx.append(SfxItem(text="PING!"))
    store.save_project(p0)

    # dry_run must predict appended page numbers [2, 3] accurately (not [1, 2])
    dry = scaffold_storyboard_for_project(
        project_store=store,
        slug="sb-hard",
        script_text=script,
        replace_existing_empty=True,
        dry_run=True,
    )
    assert [pg["page_number"] for pg in dry["pages"]] == [2, 3]

    built = scaffold_storyboard_for_project(
        project_store=store,
        slug="sb-hard",
        script_text=script,
        replace_existing_empty=True,
        dry_run=False,
    )
    assert [pg["page_number"] for pg in built["pages"]] == [2, 3]
    saved = store.get_project("sb-hard")
    assert len(saved.pages) == 3
    assert [x.text for x in saved.pages[0].slots["s1"].sfx] == ["PING!"]
    p2_s1 = saved.pages[1].slots["s1"]
    assert p2_s1.shot_scale == "close_up"
    assert [(b.speaker, b.style, b.text) for b in p2_s1.balloons] == [
        ("KIRA", "speech", "Freeze!"),
        ("RIVAL", "shout", "Never!"),
    ]
    assert [x.text for x in p2_s1.sfx] == ["BOOM", "CRASH"]


def test_wave12_skin_clone_exemption_art_deco_and_anamorphic_balloon_clearance() -> None:
    """HSV skin_focal_cluster must not false-fire on gilded Art Deco / parchment / charcoal styles
    while real Haar/VLM face boxes still gate clones; ultra-wide strips keep generous face clearance."""
    from panelpress.qa_service import _evaluate_extra_face_clone_gate

    slot = Slot(
        slot_id="s2",
        panel_id="p1_s2",
        panel_type="character",
        character_profile_ids=["aurelia"],
        chunks=["Aurelia with brass key", "emerald velvet coat", "art deco sunburst", "gold leaf"],
    )
    two_boxes = [(0.22, 0.18, 0.56, 0.46), (0.41, 0.38, 0.78, 0.85)]

    # Noisy HSV skin_focal_cluster is exempt on gilded Art Deco
    trig_skin, _, _ = _evaluate_extra_face_clone_gate(
        slot, two_boxes, face_detection_method="skin_focal_cluster", style_preset="art_deco_gilded_noir"
    )
    assert trig_skin is False

    # Real VLM or Haar cascade clone detection remains strictly enforced!
    trig_vlm, _, _ = _evaluate_extra_face_clone_gate(
        slot, two_boxes, face_detection_method="vlm_critic", style_preset="art_deco_gilded_noir"
    )
    assert trig_vlm is True

    # Ultra-wide anamorphic strip (1216x411, aspect ~2.96) keeps >= 40px horizontal clearance from face
    strip = Image.new("RGB", (1216, 411), (240, 236, 228))
    face_norm = [0.42, 0.18, 0.56, 0.72]  # centered head (px: x=510..681)
    _, box = resolve_balloon_placement(
        strip,
        bw=240.0,
        bh=92.0,
        is_caption=False,
        requested_pos="auto",
        is_closeup=False,
        face_info={
            "face_bbox": face_norm,
            "eye_band_bbox": [0.43, 0.28, 0.55, 0.46],
            "all_face_bboxes": [face_norm],
            "all_eye_band_bboxes": [[0.43, 0.28, 0.55, 0.46]],
        },
        placed_boxes=[],
        text="Midnight settles across the silent riverfront.",
    )
    fx0, fx1 = face_norm[0] * 1216.0, face_norm[2] * 1216.0
    horiz_gap = max(fx0 - box[2], box[0] - fx1)
    assert horiz_gap >= 40.0, f"Anamorphic balloon too close to hairline/head (gap={horiz_gap:.1f}px, box={box})"


