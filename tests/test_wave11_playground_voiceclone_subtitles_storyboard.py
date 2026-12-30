"""Wave 11 tests: Playground v2.5 EDM, 29 styles, 30 templates, 20 foley, 16 ambient beds,
voice-ref upload/delete, .srt/.vtt subtitle sidecars + page-range reels, blueprint OCR
calibration, tall-narrow balloons, bipolar LoRA sliders, and MCP tools #65-#66."""

from __future__ import annotations

import asyncio
import io
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.drawthings_client import normalize_drawthings_knobs
from panelpress.adapters.drawthings_grpc import (
    PACK_MODEL_SPECS,
    build_generation_configuration_fbs,
)
from panelpress.adapters.tiiny import TIINY_TTS_CLONE_MODEL, TiinyAdapter
from panelpress.app import create_app
from panelpress.audio_service import (
    _CANONICAL_AMBIENT_CATEGORIES,
    _categorize_ambient_mood,
    build_page_range_suffix,
    build_playback_script,
    synthesize_ambient_bed_wav,
    synthesize_text_cached,
)
from panelpress.compositor.koma import apply_style_print_finish, render_koma_page
from panelpress.compositor.video_export import (
    build_subtitle_sidecars,
    format_srt_timestamp,
    format_vtt_timestamp,
)
from panelpress.mcp_server import MCP_TOOLS, PanelPressMCPServer
from panelpress.model_registry import get_model_registry
from panelpress.models import EngineConfig, LoraSpec, PanelRender, Slot
from panelpress.qa_service import _run_panel_ocr_audit
from panelpress.sfx_lexicon import is_canonical_sfx
from panelpress.sfx_synth import (
    SFX_CATEGORIES,
    categorize_sfx_detailed,
    synthesize_sfx_stinger_wav,
)
from panelpress.style_presets import GENRE_STYLE_PRESETS, resolve_style_preset
from panelpress.templates_meta import KOMA_TEMPLATES, TEMPLATE_ALIASES, resolve_template_id


def _make_tiny_wav_bytes(duration_sec: float = 0.25, sr: int = 16000) -> bytes:
    n = max(160, int(sr * duration_sec))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    pcm = np.clip(np.sin(2.0 * np.pi * 440.0 * t) * 14000.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_test_app(tmp_path: Path):
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    return create_app(config_path=cfg_path)


def test_playground_v25_edm_spec_registry_and_knobs() -> None:
    spec = PACK_MODEL_SPECS["models"].get("playground_v2.5_q6p_q8p.ckpt")
    assert spec is not None
    assert spec["objective"] == {"edm": {"sigma_data": 0.5}}
    assert spec["latents_scaling_factor"] == 0.5
    assert spec["clip_encoder"] == "clip_vit_l14_f16.ckpt"
    assert spec["text_encoder"] == "open_clip_vit_bigg14_f16.ckpt"

    reg = get_model_registry()
    reg_spec = reg.resolve("playground_v2.5_q6p_q8p.ckpt")
    assert reg_spec is not None
    assert reg_spec.id == "playground_v2_5"
    assert reg_spec.recommended_genres.get("art_deco_gilded_noir", 0) >= 95

    knobs = normalize_drawthings_knobs(
        model="playground_v2.5_q6p_q8p.ckpt",
        sampler="DPM++ 2M AYS",
        steps=8,
        cfg_scale=7.0,
    )
    assert knobs["sampler"] == "DPM++ 2M Karras"
    assert knobs["steps"] == 26
    assert knobs["cfg_scale"] == 3.0
    assert knobs["clip_skip"] == 1
    assert knobs["resolution_dependent_shift"] is False


def test_29_styles_14_finishes_22_borders_30_templates_render_cleanly(tmp_path: Path) -> None:
    assert len(GENRE_STYLE_PRESETS) == 31
    assert len(KOMA_TEMPLATES) == 32
    assert len(TEMPLATE_ALIASES) == 73

    deco = resolve_style_preset("art_deco")
    charcoal = resolve_style_preset("charcoal")
    assert deco is not None and deco["id"] == "art_deco_gilded_noir"
    assert charcoal is not None and charcoal["id"] == "chiaroscuro_charcoal_sketch"
    assert resolve_template_id("golden_spiral") == "golden_spiral_5panel"
    assert resolve_template_id("flashback_4panel") == "cinematic_flashback_4panel"

    src = Image.new("RGB", (256, 256), color=(192, 152, 94))
    for finish in ("gold_foil_emboss", "charcoal_vellum"):
        out = apply_style_print_finish(src, finish, seed_key="w11")
        assert out.size == (256, 256)
        assert out.mode == "RGB"
        assert np.abs(np.asarray(out, dtype=np.float32) - np.asarray(src, dtype=np.float32)).mean() > 1.5

    for tpl_id in ("golden_spiral_5panel", "cinematic_flashback_4panel"):
        tpl = KOMA_TEMPLATES[tpl_id]
        for s in tpl["slots"]:
            nw, nh = s["native_size"]
            assert nw >= 512 and nh >= 512
            assert nw % 64 == 0 and nh % 64 == 0

    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        r = client.post(
            "/api/projects",
            json={
                "slug": "wave11-styles-test",
                "title": "Gilded Metropolis",
                "initial_template": "golden_spiral_5panel",
                "style_preset": "art_deco_gilded_noir",
            },
        )
        assert r.status_code in (200, 201), r.text
        proj = app.state.project_store.get_project("wave11-styles-test")
        assert proj.pages[0].template_id == "golden_spiral_5panel"
        assert proj.page_chrome.border_style == "art_deco_gilded"
        assert proj.page_chrome.print_finish == "gold_foil_emboss"
        assert proj.page_chrome.gutter_color.upper() == "#F4F5F8"

        out_png = tmp_path / "deco_spiral.png"
        render_koma_page(
            proj.pages[0],
            out_png,
            comic_title=proj.title,
            project_root=app.state.project_store.project_dir("wave11-styles-test"),
            page_chrome=proj.page_chrome,
        )
        with Image.open(out_png) as im:
            assert im.size == (1280, 1816)
            assert im.mode == "RGB"


def test_20_foley_categories_and_16_ambient_musical_beds() -> None:
    assert len(SFX_CATEGORIES) == 20
    assert "magic_shimmer" in SFX_CATEGORIES
    assert "crowd_applause" in SFX_CATEGORIES
    assert categorize_sfx_detailed("SHIMMER!") == "magic_shimmer"
    assert categorize_sfx_detailed("APPLAUSE!!") == "crowd_applause"

    for cue in ("SHIMMER!", "APPLAUSE!!"):
        wav_bytes = synthesize_sfx_stinger_wav(cue, sample_rate=24000)
        assert wav_bytes[:4] == b"RIFF"
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getnframes() > 4000

    assert len(_CANONICAL_AMBIENT_CATEGORIES) == 16
    for mood_text, expected in (
        ("gothic stained glass cathedral vespers", "cathedral_organ"),
        ("1920s art deco speakeasy jazz lounge", "noir_jazz_lounge"),
        ("stop-motion claymation clockwork toyshop", "whimsical_musicbox"),
        ("cyanotype blueprint mecha bay telemetry", "blueprint_telemetry"),
    ):
        assert _categorize_ambient_mood(mood_text) == expected
        wav_bytes = synthesize_ambient_bed_wav(expected, duration_sec=2.0, sample_rate=24000)
        assert wav_bytes[:4] == b"RIFF"
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            assert pcm.size == 48000
            assert np.max(np.abs(pcm)) > 500


def test_cast_voice_ref_upload_validation_and_delete(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        r = client.post(
            "/api/projects",
            json={"slug": "voice-ref-test", "title": "Clone Drama", "template_id": "turning_point_4panel"},
        )
        assert r.status_code in (200, 201)
        r_cast = client.put(
            "/api/projects/voice-ref-test/cast/hero",
            json={"name": "Aria", "voice_description": "warm expressive soprano"},
        )
        assert r_cast.status_code == 200

        # Reject spoofed non-audio file with 422
        r_bad = client.post(
            "/api/projects/voice-ref-test/cast/hero/voice-ref",
            files={"file": ("evil.wav", b"this is definitely not a wav file", "audio/wav")},
            data={"ref_text": "hello"},
        )
        assert r_bad.status_code == 422

        # Upload real PCM WAV clip + transcript
        wav_bytes = _make_tiny_wav_bytes(0.3)
        r_ok = client.post(
            "/api/projects/voice-ref-test/cast/hero/voice-ref",
            files={"file": ("aria_sample.wav", wav_bytes, "audio/wav")},
            data={"ref_text": "Hold the line at midnight."},
        )
        assert r_ok.status_code == 200, r_ok.text
        body = r_ok.json()
        assert body["voice_ref_audio_path"] == "audio/voice_refs/hero_ref.wav"
        assert body["voice_ref_text"] == "Hold the line at midnight."
        assert body["size_bytes"] == len(wav_bytes)

        # File is actually retrievable over the project files route
        r_file = client.get(body["voice_ref_audio_url"])
        assert r_file.status_code == 200
        assert r_file.content[:4] == b"RIFF"

        # Delete cleans up file and clears metadata
        r_del = client.delete("/api/projects/voice-ref-test/cast/hero/voice-ref")
        assert r_del.status_code == 200
        assert r_del.json()["voice_ref_audio_path"] is None
        assert r_del.json()["voice_ref_text"] == ""
        pdir = app.state.project_store.project_dir("voice-ref-test")
        assert not (pdir / "audio" / "voice_refs" / "hero_ref.wav").exists()


def test_subtitle_sidecars_and_page_range_motion_comic_export(tmp_path: Path) -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(65.432) == "00:01:05,432"
    assert format_vtt_timestamp(65.432) == "00:01:05.432"

    timings = [
        {"kind": "balloon", "speaker": "Vex", "text": "[whispering] Meet me at dawn.", "start_sec": 0.0, "speech_end_sec": 1.8},
        {"kind": "sfx", "speaker": "", "text": "CRASH!", "start_sec": 2.0, "speech_end_sec": 2.5},
        {"kind": "caption", "speaker": "Narrator", "text": "Rain fell across the spire.", "start_sec": 2.8, "speech_end_sec": 4.2},
    ]
    srt, vtt, cue_n = build_subtitle_sidecars(timings, time_offset_sec=2.0)
    assert cue_n == 2
    assert "WEBVTT" in vtt
    assert "00:00:02,000 --> 00:00:03,800" in srt
    assert "VEX: Meet me at dawn." in srt
    assert "[whispering]" not in srt
    assert "CRASH!" not in srt
    assert "Rain fell across the spire." in vtt

    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        client.post(
            "/api/projects",
            json={"slug": "sub-reel-test", "title": "Reel Issue", "template_id": "turning_point_4panel"},
        )
        r_p2 = client.post(
            "/api/projects/sub-reel-test/pages/2",
            json={"template_id": "widescreen_3tier_cinema", "scene_header": "Page Two"},
        )
        assert r_p2.status_code in (200, 201), r_p2.text
        r_u1 = client.patch(
            "/api/projects/sub-reel-test/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [{"speaker": "Kai", "text": "(shouting) Open the gates!", "style": "speech"}],
                        "captions": [{"text": "Dawn breaks over the iron dock."}],
                    }
                }
            },
        )
        assert r_u1.status_code == 200, r_u1.text
        r_u2 = client.patch(
            "/api/projects/sub-reel-test/pages/2",
            json={"slots": {"s1": {"balloons": [{"speaker": "Kai", "text": "Page two line."}]}}},
        )
        assert r_u2.status_code == 200, r_u2.text

        # Invalid page_numbers returns 400
        r_bad = client.post(
            "/api/projects/sub-reel-test/export/video",
            json={"aspect_ratio": "landscape", "fps": 12, "page_numbers": [99], "synthesize_missing": False},
        )
        assert r_bad.status_code == 400

        # Single-page reel export with title card emits MP4 + shifted .srt + .vtt
        r_vid = client.post(
            "/api/projects/sub-reel-test/export/video",
            json={
                "aspect_ratio": "landscape",
                "fps": 12,
                "include_title_card": True,
                "title_card_sec": 1.5,
                "page_numbers": [1],
                "synthesize_missing": False,
            },
        )
        assert r_vid.status_code == 200, r_vid.text
        vbody = r_vid.json()
        assert vbody["page_numbers"] == [1]
        assert "_p1.mp4" in vbody["video_path"]
        assert vbody["subtitle_cue_count"] == 2
        assert vbody["srt_url"] and vbody["vtt_url"]

        r_srt = client.get(vbody["srt_url"])
        r_vtt = client.get(vbody["vtt_url"])
        assert r_srt.status_code == 200
        assert r_vtt.status_code == 200
        assert "KAI: Open the gates!" in r_srt.text
        assert "(shouting)" not in r_srt.text
        assert "Page two line." not in r_srt.text
        assert r_vtt.text.startswith("WEBVTT")


def test_blueprint_ocr_calibration_suppresses_callout_fragments_but_catches_subtitles(tmp_path: Path) -> None:
    img_path = tmp_path / "bp.png"
    Image.new("RGB", (640, 640), color=(15, 45, 95)).save(img_path)

    class _FakeTiinyAdapter:
        def __init__(self, lines: list[dict[str, Any]]) -> None:
            self._lines = lines

        def ocr_image(self, engine: Any, image_path: Path, **kwargs: Any) -> dict[str, Any]:
            return {"model": "PP-OCRv6-Medium", "width": 640, "height": 640, "lines": self._lines}

    class _FakeCfgMgr:
        def load(self) -> Any:
            class _Eng:
                enabled = True
                adapter = "tiiny_ai"

            class _Cfg:
                engines = [_Eng()]

            return _Cfg()

    class _FakeRegistry:
        def __init__(self, adp: Any) -> None:
            self._adp = adp

        def get_writer_adapter(self, name: str) -> Any:
            return self._adp

        def get_image_adapter(self, name: str) -> Any:
            return self._adp

    slot = Slot(slot_id="s1", panel_id="p1_s1", chunks=["isometric mecha schematic", "", "", ""])

    # Technical callouts on blueprint_cyber_manual should NOT false-positive
    frag_res = _run_panel_ocr_audit(
        image_path=img_path,
        slot=slot,
        config_manager=_FakeCfgMgr(),  # type: ignore[arg-type]
        engine_registry=_FakeRegistry(
            _FakeTiinyAdapter(
                [
                    {"text": "FIG 1", "score": 0.78, "norm_box": (0.08, 0.10, 0.18, 0.15)},
                    {"text": "MK-IV", "score": 0.81, "norm_box": (0.75, 0.12, 0.88, 0.18)},
                ]
            )
        ),  # type: ignore[arg-type]
        style_preset="blueprint_cyber_manual",
    )
    assert frag_res["ran"] is True
    assert frag_res["has_baked_text"] is False
    assert frag_res["has_bottom_subtitle"] is False

    # True unwanted bottom subtitle banner MUST STILL be flagged even on blueprint style
    sub_res = _run_panel_ocr_audit(
        image_path=img_path,
        slot=slot,
        config_manager=_FakeCfgMgr(),  # type: ignore[arg-type]
        engine_registry=_FakeRegistry(
            _FakeTiinyAdapter(
                [{"text": "WE MUST LAUNCH NOW", "score": 0.91, "norm_box": (0.16, 0.85, 0.84, 0.93)}]
            )
        ),  # type: ignore[arg-type]
        style_preset="blueprint_cyber_manual",
    )
    assert sub_res["has_bottom_subtitle"] is True
    assert sub_res["has_baked_text"] is True


def test_tall_narrow_slot_balloon_placement_and_bipolar_slider_lora_flatbuffer(tmp_path: Path) -> None:
    # Bipolar negative slider weight must validate and encode cleanly
    spec = LoraSpec(file="age_slider_lora_f16.ckpt", weight=-1.4, mode="all")
    assert spec.weight == -1.4
    fb = build_generation_configuration_fbs(
        width=512,
        height=512,
        model="playground_v2.5_q6p_q8p.ckpt",
        loras=[{"file": "age_slider_lora_f16.ckpt", "weight": -1.4, "mode": "all"}],
    )
    assert isinstance(fb, (bytes, bytearray)) and len(fb) > 64

    # Render dramatic_reveal_triptych_3panel with dialogue in tall narrow s1 (380x1236)
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        client.post(
            "/api/projects",
            json={
                "slug": "tall-balloon-test",
                "title": "Narrow Column",
                "initial_template": "dramatic_reveal_triptych_3panel",
            },
        )
        pdir = app.state.project_store.project_dir("tall-balloon-test")
        panel_png = pdir / "panels" / "p1_s1.png"
        panel_png.parent.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (512, 1280), color=(22, 28, 42))
        d = ImageDraw.Draw(im)
        d.ellipse([150, 420, 360, 680], fill=(225, 190, 165))
        im.save(panel_png)

        r_tall = client.patch(
            "/api/projects/tall-balloon-test/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [
                            {
                                "speaker": "Vigil",
                                "text": "The cathedral bells have not rung since winter began.",
                                "style": "speech",
                                "position": "top_left",
                            }
                        ]
                    }
                }
            },
        )
        assert r_tall.status_code == 200, r_tall.text
        proj = app.state.project_store.get_project("tall-balloon-test")
        assert proj.pages[0].template_id == "dramatic_reveal_triptych_3panel"
        proj.pages[0].slots["s1"].renders = [
            PanelRender(
                render_id="ren_tall_01",
                image_path="panels/p1_s1.png",
                width=512,
                height=1280,
                seed=12345,
                engine_id="blueprint-local",
                model="test-model",
            )
        ]
        proj.pages[0].slots["s1"].active_render_id = "ren_tall_01"
        app.state.project_store.save_project(proj)
        out_png = tmp_path / "triptych_page.png"
        meta: dict[str, Any] = {}
        render_koma_page(
            proj.pages[0],
            out_png,
            comic_title=proj.title,
            project_root=pdir,
            metadata_out=meta,
        )
        with Image.open(out_png) as rendered:
            assert rendered.size == (1280, 1816)
        s1_entry = next(
            (e for e in (meta.get("panel_lettering") or []) if e.get("slot_id") == "s1"),
            {},
        )
        s1_balloons = s1_entry.get("resolved_balloons") or []
        assert len(s1_balloons) == 1
        bx0, by0, bx1, by1 = s1_balloons[0]["local_bbox"]
        assert (bx1 - bx0) >= 180.0, f"Tall narrow balloon stayed cramped: width={bx1 - bx0}"
        assert (by1 - by0) < (bx1 - bx0) * 1.4, f"Tall narrow balloon became vertical pillar: {(bx1 - bx0)}x{(by1 - by0)}"


def test_mcp_66_tools_script_to_storyboard_and_expression_preset(tmp_path: Path) -> None:
    assert len(MCP_TOOLS) == 80
    tool_names = {t["name"] for t in MCP_TOOLS}
    assert "script_to_storyboard" in tool_names
    assert "apply_slot_expression_preset" in tool_names

    app = _make_test_app(tmp_path)

    async def _run() -> None:
        import httpx

        transport = httpx.ASGITransport(app=app)
        server = PanelPressMCPServer(lambda: httpx.AsyncClient(transport=transport, base_url="http://test"))
        try:
            await server.call_tool(
                "create_project",
                {"slug": "mcp-w11-story", "title": "Storyboard Smoke", "template_id": "turning_point_4panel"},
            )
            sb = await server.call_tool(
                "script_to_storyboard",
                {
                    "slug": "mcp-w11-story",
                    "style_preset": "art_deco_gilded_noir",
                    "scenes": [
                        {
                            "title": "The Spiral Reveal",
                            "pacing": "spiral",
                            "beats": [
                                {"description": "Grand Art Deco atrium", "caption": "New York, 1929."},
                                {
                                    "description": "Detective enters in rain",
                                    "speaker": "Cole",
                                    "dialogue": "Stay close.",
                                    "panel_type": "character",
                                },
                                {"description": "Golden elevator doors part", "sfx": "DING!"},
                                {"description": "Shadowy gloved hand on lever"},
                                {"description": "Close-up of brass key glinting"},
                            ],
                        },
                        {
                            "title": "Echoes of the Vault",
                            "pacing": "flashback",
                            "beats": [
                                {"description": "Present vault doorway"},
                                {"description": "Memory of ten years ago"},
                                {"description": "Rival silhouette escaping"},
                                {"description": "Wide reckoning on rooftop", "dialogue": "Not again.", "speaker": "Cole"},
                            ],
                        },
                    ],
                },
            )
            sb_data = json.loads(sb["content"][0]["text"])
            assert sb_data["ok"] is True, sb_data
            assert sb_data["pages_storyboarded"] == 2
            assert sb_data["pages"][0]["template_id"] == "golden_spiral_5panel"
            assert sb_data["pages"][1]["template_id"] == "cinematic_flashback_4panel"

            # Environment slot s1 fails fast with clear error instead of silently dropping LoRAs
            env_err = await server.call_tool(
                "apply_slot_expression_preset",
                {"slug": "mcp-w11-story", "slot_id": "s1", "page_number": 1, "smile": 1.0},
            )
            assert env_err.get("isError") is True

            # Character slot s2 persists bipolar slider LoRAs across updates
            expr = await server.call_tool(
                "apply_slot_expression_preset",
                {
                    "slug": "mcp-w11-story",
                    "slot_id": "s2",
                    "page_number": 1,
                    "smile": 1.3,
                    "age": -0.8,
                    "fix_hands": True,
                    "hyper_8step": True,
                },
            )
            expr_data = json.loads(expr["content"][0]["text"])
            assert expr_data["ok"] is True
            by_file = {item["file"]: item["weight"] for item in expr_data["loras"]}
            assert by_file["smiling_slider_lora_f16.ckpt"] == 1.3
            assert by_file["age_slider_lora_f16.ckpt"] == -0.8
            assert by_file["fix_hands_slider_lora_f16.ckpt"] == 0.85
            assert by_file["hyper_sdxl_8_step_lora_f16.ckpt"] == 0.8

            # Zeroing out smile removes only smiling_slider while preserving the rest
            expr2 = await server.call_tool(
                "apply_slot_expression_preset",
                {"slug": "mcp-w11-story", "slot_id": "s2", "page_number": 1, "smile": 0.0},
            )
            expr2_data = json.loads(expr2["content"][0]["text"])
            by_file2 = {item["file"]: item["weight"] for item in expr2_data["loras"]}
            assert "smiling_slider_lora_f16.ckpt" not in by_file2
            assert by_file2["age_slider_lora_f16.ckpt"] == -0.8

            # Edge cases for script_to_storyboard:
            # 1) All-empty scenes fail fast
            empty_sb = await server.call_tool(
                "script_to_storyboard",
                {"slug": "mcp-w11-story", "scenes": [{"title": "Blank", "beats": []}]},
            )
            assert empty_sb.get("isError") is True

            # 2) More beats than chosen template's slot count fails fast cleanly (not 404)
            over_sb = await server.call_tool(
                "script_to_storyboard",
                {
                    "slug": "mcp-w11-story",
                    "scenes": [
                        {
                            "title": "Too Many Beats",
                            "template_id": "turning_point_4panel",
                            "beats": [{"description": f"Beat {i}"} for i in range(5)],
                        }
                    ],
                },
            )
            assert over_sb.get("isError") is True

            # 3) Leading empty scene still reuses blank Page 1 + style synonyms normalize cleanly
            await server.call_tool(
                "create_project",
                {"slug": "mcp-w11-edge", "title": "Edge Storyboard", "template_id": "turning_point_4panel"},
            )
            edge_sb = await server.call_tool(
                "script_to_storyboard",
                {
                    "slug": "mcp-w11-edge",
                    "scenes": [
                        {"title": "Empty Lead", "beats": []},
                        {
                            "title": "Real Opening",
                            "beats": [
                                {"description": "Hero enters", "speaker": "Cole", "dialogue": "Stop!", "dialogue_style": "yell"},
                                {"description": "Door slams"},
                            ],
                        },
                    ],
                },
            )
            edge_data = json.loads(edge_sb["content"][0]["text"])
            assert edge_data["ok"] is True, edge_data
            assert edge_data["pages"][0]["page_number"] == 1
            p_edge = app.state.project_store.get_project("mcp-w11-edge")
            assert p_edge.pages[0].slots["s1"].balloons[0].style == "shout"
        finally:
            await server.aclose()

    asyncio.run(_run())


def test_wave11_review_regressions_sfx_woodcut_ocr_tiiny_clone_and_subtitles(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    # 1. SFX v3 lexicon sync: SHIMMER & APPLAUSE are canonical and NOT rewritten to CRACK!
    for w in ("SHIMMER!", "APPLAUSE!", "ARCANE!", "PORTAL!", "CHEER!", "SPARKLE!"):
        assert is_canonical_sfx(w), f"{w} should be canonical SFX"

    # 2. Woodcut/charcoal OCR calibration suppresses tall-vertical fold & corner gouge slivers
    img_path = tmp_path / "woodcut.png"
    Image.new("RGB", (896, 832), color=(240, 236, 224)).save(img_path)

    class _FakeTiinyOCR:
        def __init__(self, lines: list[dict[str, Any]]) -> None:
            self._lines = lines

        def ocr_image(self, engine: Any, image_path: Path, **kwargs: Any) -> dict[str, Any]:
            return {"model": "pp-ocrv6-medium", "width": 896, "height": 832, "lines": self._lines}

    class _FakeCfgMgr:
        def load(self) -> Any:
            class _Eng:
                enabled = True
                adapter = "tiiny_ai"

            class _Cfg:
                engines = [_Eng()]

            return _Cfg()

    class _FakeReg:
        def __init__(self, adp: Any) -> None:
            self._adp = adp

        def get_writer_adapter(self, name: str) -> Any:
            return self._adp

        def get_image_adapter(self, name: str) -> Any:
            return self._adp

    wc_slot = Slot(slot_id="s2", panel_id="p1_s2", chunks=["woodcut relief print clockmaker", "", "", ""])
    wc_clean = _run_panel_ocr_audit(
        image_path=img_path,
        slot=wc_slot,
        config_manager=_FakeCfgMgr(),  # type: ignore[arg-type]
        engine_registry=_FakeReg(
            _FakeTiinyOCR(
                [
                    {"text": "drrorandom", "score": 0.61, "norm_box": (0.8672, 0.982, 0.9743, 0.9952)},
                    {"text": "WO", "score": 0.72, "norm_box": (0.0768, 0.6975, 0.2669, 0.9944)},
                ]
            )
        ),  # type: ignore[arg-type]
        style_preset="woodcut_linocut_noir",
    )
    assert wc_clean["has_bottom_subtitle"] is False
    assert wc_clean["has_baked_text"] is False

    # Real bottom subtitle on woodcut is STILL detected
    wc_real = _run_panel_ocr_audit(
        image_path=img_path,
        slot=wc_slot,
        config_manager=_FakeCfgMgr(),  # type: ignore[arg-type]
        engine_registry=_FakeReg(
            _FakeTiinyOCR(
                [{"text": "MIDNIGHT NEVER ENDS", "score": 0.89, "norm_box": (0.18, 0.85, 0.82, 0.92)}]
            )
        ),  # type: ignore[arg-type]
        style_preset="woodcut_linocut_noir",
    )
    assert wc_real["has_bottom_subtitle"] is True
    assert wc_real["has_baked_text"] is True

    # 3. Subtitle sidecars: no double-offset on missing end_sec, sanitize '-->' & overlap
    srt, vtt, cnt = build_subtitle_sidecars(
        [
            {"kind": "balloon", "speaker": "A", "text": "One --> Two\nLine2", "start_sec": 1.0},
            {"kind": "balloon", "speaker": "B", "text": "Next line", "start_sec": 1.5, "speech_end_sec": 3.0},
        ],
        time_offset_sec=2.0,
    )
    assert cnt == 2
    assert "00:00:03,000 --> 00:00:03,490" in srt  # clamped cleanly before second cue at 3.5s
    assert "00:00:03,500 --> 00:00:05,000" in srt
    assert "One -> Two Line2" in vtt

    # Collision-free page range suffixes for >6 pages
    assert build_page_range_suffix([1, 2, 3, 4, 5, 6]) != build_page_range_suffix([1, 2, 3, 4, 5, 6, 7])

    # 4. Tiiny zero-shot voice cloning routes to Qwen3-TTS-12Hz-1.7B-Base with data URI & cache invalidation
    app = _make_test_app(tmp_path)
    tiiny_eng = EngineConfig(
        id="local-tiiny",
        name="Local Tiiny",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:18843",
        enabled=True,
    )
    app.state.config_manager.upsert_engine(tiiny_eng)
    adp = TiinyAdapter()
    app.state.engine_registry.register_writer_adapter("tiiny_ai", adp)

    captured_payloads: list[dict[str, Any]] = []
    fake_out_wav = _make_tiny_wav_bytes(0.2, sr=24000)

    def _fake_discover(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "up": True,
            "url": "http://127.0.0.1:18843",
            "tts_models": [TIINY_TTS_CLONE_MODEL],
            "running_tts_models": [TIINY_TTS_CLONE_MODEL],
        }

    def _fake_http_bytes(method: str, url: str, *, payload: Any = None, **kwargs: Any) -> bytes:
        captured_payloads.append(dict(payload or {}))
        return fake_out_wav

    monkeypatch.setattr("panelpress.adapters.tiiny.discover_tiiny", _fake_discover)
    monkeypatch.setattr("panelpress.adapters.tiiny.ensure_tiiny_model_loaded", lambda *a, **k: True)
    monkeypatch.setattr("panelpress.adapters.tiiny._http_bytes", _fake_http_bytes)

    with TestClient(app) as client:
        client.post(
            "/api/projects",
            json={
                "slug": "tiiny-clone-e2e",
                "title": "Clone Issue",
                "template_id": "turning_point_4panel",
                "default_tts_engine_id": "local-tiiny",
            },
        )
        client.put(
            "/api/projects/tiiny-clone-e2e/cast/bramble",
            json={"name": "Bramble", "voice_engine_id": "local-tiiny"},
        )
        wav1 = _make_tiny_wav_bytes(0.25, sr=16000)
        up1 = client.post(
            "/api/projects/tiiny-clone-e2e/cast/bramble/voice-ref",
            files={"file": ("b1.wav", wav1, "audio/wav")},
            data={"ref_text": "First reference phrase."},
        )
        assert up1.status_code == 200, up1.text
        client.patch(
            "/api/projects/tiiny-clone-e2e/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [{"speaker": "Bramble", "text": "Hello from cloned Tiiny!"}],
                        "sfx": [{"text": "SHIMMER!"}],
                    }
                }
            },
        )
        pdir = app.state.project_store.project_dir("tiiny-clone-e2e")
        proj = app.state.project_store.get_project("tiiny-clone-e2e")
        script1 = build_playback_script(
            proj,
            pdir,
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            requested_engine_id="local-tiiny",
        )
        bal_beat1 = next(b for b in script1["beats"] if b["kind"] == "balloon")
        synth1 = synthesize_text_cached(
            project_slug="tiiny-clone-e2e",
            project_dir=pdir,
            text=bal_beat1["text"],
            instruct=bal_beat1["voice_instruct"],
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            requested_engine_id="local-tiiny",
            ref_audio=pdir / "audio" / "voice_refs" / "bramble_ref.wav",
            ref_text="First reference phrase.",
        )
        assert synth1["cache_key"] == bal_beat1["cache_key"]
        assert synth1["model"] == TIINY_TTS_CLONE_MODEL
        assert len(captured_payloads) == 1
        assert captured_payloads[0]["model"] == TIINY_TTS_CLONE_MODEL
        assert str(captured_payloads[0]["ref_audio"]).startswith("data:audio/wav;base64,")
        assert captured_payloads[0]["ref_text"] == "First reference phrase."
        assert "instruct" not in captured_payloads[0]

        # Replacing clip with different bytes MUST invalidate the cache key!
        wav2 = _make_tiny_wav_bytes(0.45, sr=16000)
        up2 = client.post(
            "/api/projects/tiiny-clone-e2e/cast/bramble/voice-ref",
            files={"file": ("b2.wav", wav2, "audio/wav")},
            data={"ref_text": ""},
        )
        assert up2.status_code == 200
        assert up2.json()["voice_ref_text"] == ""
        proj2 = app.state.project_store.get_project("tiiny-clone-e2e")
        script2 = build_playback_script(
            proj2,
            pdir,
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            requested_engine_id="local-tiiny",
        )
        bal_beat2 = next(b for b in script2["beats"] if b["kind"] == "balloon")
        assert bal_beat2["cache_key"] != bal_beat1["cache_key"]
        assert bal_beat2["cached"] is False

        # Non-WAV upload (real OGG encoded via ffmpeg) auto-transcodes to 24kHz mono PCM WAV
        import shutil
        import subprocess

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            src_wav = tmp_path / "src_transcode.wav"
            dst_ogg = tmp_path / "src_transcode.ogg"
            src_wav.write_bytes(wav2)
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src_wav), "-c:a", "libopus", str(dst_ogg)],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and dst_ogg.is_file():
                up_ogg = client.post(
                    "/api/projects/tiiny-clone-e2e/cast/bramble/voice-ref",
                    files={"file": ("voice.ogg", dst_ogg.read_bytes(), "audio/ogg")},
                    data={"ref_text": "Transcoded OGG clip."},
                )
                assert up_ogg.status_code == 200, up_ogg.text
                ob = up_ogg.json()
                assert ob["voice_ref_audio_path"] == "audio/voice_refs/bramble_ref.wav"
                assert ob["content_type"] == "audio/wav"
                fetched = client.get(ob["voice_ref_audio_url"])
                assert fetched.status_code == 200
                assert fetched.content[:4] == b"RIFF"

        # Series clone copies voice_ref_audio_path file cleanly into Issue #2!
        clone_resp = client.post(
            "/api/projects/tiiny-clone-e2e/clone-chapter",
            json={"title": "Clone Issue #2"},
        )
        assert clone_resp.status_code in (200, 201), clone_resp.text
        cloned_slug = clone_resp.json()["project"]["slug"]
        c_proj = app.state.project_store.get_project(cloned_slug)
        c_pdir = app.state.project_store.project_dir(cloned_slug)
        assert c_proj.cast["bramble"].voice_ref_audio_path is not None
        assert (c_pdir / c_proj.cast["bramble"].voice_ref_audio_path).is_file()

        # Auto-Polish preserves SHIMMER! instead of rewriting to CRACK!
        pol = client.post(
            "/api/projects/tiiny-clone-e2e/pages/1/auto-polish",
            json={"use_vlm": False, "heal_ocr_baked_text": False},
        )
        assert pol.status_code == 200, pol.text
        p_after = app.state.project_store.get_project("tiiny-clone-e2e")
        assert p_after.pages[0].slots["s1"].sfx[0].text == "SHIMMER!"
