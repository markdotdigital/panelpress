"""Wave 9 verification suite: Motion Comic MP4 export, Tiiny PP-OCRv6 baked-text QA,
SDXL gender fallback & subtitle guards, Qwen 2.1 LoRA compat, 25 styles / 26 templates,
and expressive dialogue stage-cue prosody."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.drawthings_client import compile_drawthings_prompt
from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.tiiny import TIINY_OCR_MODEL, ocr_tiiny_image
from panelpress.app import create_app
from panelpress.audio_service import (
    audio_cache_key,
    build_playback_script,
    export_audio_drama_mix,
    parse_dialogue_stage_cues,
)
from panelpress.compositor.koma import apply_style_print_finish, render_koma_page
from panelpress.compositor.video_export import (
    _sample_camera_frame,
    compute_stage_viewport,
    ease_in_out_cubic,
)
from panelpress.config import ConfigManager
from panelpress.mcp_server import MCP_TOOLS
from panelpress.model_manager import _normalize_arch_group, annotate_model_catalog_entry
from panelpress.models import (
    Balloon,
    CastMember,
    EngineConfig,
    Page,
    PageChromeConfig,
    ProjectState,
    SfxItem,
    Slot,
)
from panelpress.project_store import ProjectStore
from panelpress.qa_service import _build_autofix_patch_from_qa, audit_panel_image
from panelpress.style_presets import GENRE_STYLE_PRESETS, resolve_style_preset
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W, resolve_template_id


def _make_sample_panel(path: Path, color: tuple[int, int, int] = (48, 86, 132)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (640, 640), color=color)
    draw = ImageDraw.Draw(im)
    draw.rectangle([80, 90, 560, 540], fill=(220, 175, 130), outline=(24, 24, 30), width=6)
    draw.ellipse([210, 150, 430, 380], fill=(242, 210, 185), outline=(20, 20, 24), width=4)
    im.save(path, "PNG")
    im.close()
    return path


def _make_test_app(tmp_path: Path) -> tuple[TestClient, ProjectStore, ConfigManager, EngineRegistry]:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n  - id: blueprint-local\n    name: Blueprint\n"
        "    role: image\n    adapter: blueprint\n    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    client = TestClient(app)
    return client, app.state.project_store, app.state.config_manager, app.state.engine_registry


# ---------------------------------------------------------------------------
# 1. Qwen Image 2.1 vs Qwen Image v1 LoRA compatibility
# ---------------------------------------------------------------------------


def test_qwen21_lora_compat_does_not_overreport_v1_loras() -> None:
    assert _normalize_arch_group("qwen_image_2.1", "qwen", "qwen_image_2.1_turbo_q8p.ckpt") == "qwen_image_2.1"
    assert _normalize_arch_group("qwen_image_2.1", "qwen", "qwen_image_2.1_q8p.ckpt") == "qwen_image_2.1"
    assert (
        _normalize_arch_group(
            "qwen_image", "qwen", "qwen_edit_2509_fusion_lora_f16.ckpt", asset_kind="lora"
        )
        == "qwen_image"
    )

    installed_only_21_and_sdxl = {"qwen_image_2.1", "sdxl"}
    qwen_v1_lora = annotate_model_catalog_entry(
        {
            "file": "qwen_edit_2509_fusion_lora_f16.ckpt",
            "name": "Qwen Edit 2509 Fusion",
            "family": "qwen",
            "version": "qwen_image",
            "asset_kind": "lora",
        },
        installed_arch_groups=installed_only_21_and_sdxl,
    )
    assert qwen_v1_lora["compatible_with_installed"] is False

    sdxl_lora = annotate_model_catalog_entry(
        {
            "file": "pixel_art_xl_v1.1_lora_f16.ckpt",
            "name": "Pixel Art XL v1.1",
            "family": "sdxl",
            "version": "sdxl_base_v0.9",
            "asset_kind": "lora",
        },
        installed_arch_groups=installed_only_21_and_sdxl,
    )
    assert sdxl_lora["compatible_with_installed"] is True

    # When a v1 qwen_image checkpoint IS installed, v1 LoRA reports compatible
    qwen_v1_lora_with_v1 = annotate_model_catalog_entry(
        {
            "file": "qwen_edit_2509_fusion_lora_f16.ckpt",
            "name": "Qwen Edit 2509 Fusion",
            "family": "qwen",
            "version": "qwen_image",
            "asset_kind": "lora",
        },
        installed_arch_groups={"qwen_image", "qwen_image_2.1"},
    )
    assert qwen_v1_lora_with_v1["compatible_with_installed"] is True


# ---------------------------------------------------------------------------
# 2. SDXL gender fallback & dialogue subtitle negative guard
# ---------------------------------------------------------------------------


def test_sdxl_gender_fallback_respects_male_and_neutral_cast_members() -> None:
    male_member = CastMember(
        id="c_marcus",
        name="Marcus",
        canonical_hair_lock="short silver hair, weathered beard, brass monocle",
        default_wardrobe="brown tweed waistcoat and leather satchel",
        voice_description="warm gravelly baritone",
    )
    pos_male, neg_male = compile_drawthings_prompt(
        positive="Marcus inspecting a pocket watch, brown tweed waistcoat, mid-dialogue dramatic expression, amber gaslight, 16-bit pixel art illustration",
        negative="worst quality",
        cast={"c_marcus": male_member},
        character_profile_ids=["c_marcus"],
        model_name="nova_anime_xl_f16.ckpt",
    )
    assert "1boy, solo" in pos_male
    assert "1girl" not in pos_male
    # Dialogue cues inject subtitle negative guards on SDXL
    assert "anime subtitles" in neg_male.lower()
    assert "subtitles" in neg_male.lower()

    neutral_member = CastMember(
        id="c_envoy",
        name="The Envoy",
        canonical_hair_lock="brass owl visor mask, hooded crimson cloak",
        default_wardrobe="ornate traveler cape",
    )
    pos_neutral, _ = compile_drawthings_prompt(
        positive="The Envoy standing on a foggy pier, ornate traveler cape, moonlit harbour mist, layered papercut diorama",
        negative="worst quality",
        cast={"c_envoy": neutral_member},
        character_profile_ids=["c_envoy"],
        model_name="nova_anime_xl_f16.ckpt",
    )
    assert "1girl" not in pos_neutral
    assert "1boy" not in pos_neutral
    assert "solo" in pos_neutral

    female_member = CastMember(
        id="c_elena",
        name="Elena",
        canonical_hair_lock="long auburn braided hair, young woman, emerald eyes",
        default_wardrobe="ivory linen blouse and sage corset",
    )
    pos_female, _ = compile_drawthings_prompt(
        positive="Elena lifting a gilded astrolabe, ivory linen blouse, warm sunlit conservatory, Alphonse Mucha art nouveau",
        negative="worst quality",
        cast={"c_elena": female_member},
        character_profile_ids=["c_elena"],
        model_name="nova_anime_xl_f16.ckpt",
    )
    assert "1girl, solo" in pos_female


# ---------------------------------------------------------------------------
# 3. Tiiny NPU PP-OCRv6 baked-text & subtitle QA integration
# ---------------------------------------------------------------------------


def test_tiiny_pp_ocr_flags_bottom_subtitles_and_respects_intentional_signage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel_img = _make_sample_panel(tmp_path / "panel_sub.png")

    class _FakeTiinyOcrAdapter:
        def __init__(self, lines: list[dict[str, Any]]) -> None:
            self._lines = lines

        def ocr_image(self, engine: EngineConfig, image_path: Path, **kwargs: Any) -> dict[str, Any]:
            return {
                "model": TIINY_OCR_MODEL,
                "text": " ".join(str(x["text"]) for x in self._lines),
                "lines": self._lines,
                "width": 640,
                "height": 640,
            }

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n  - id: tiiny-npu\n    name: Tiiny NPU\n"
        "    role: both\n    adapter: tiiny_ai\n    endpoint: http://127.0.0.1:18843\n    enabled: true\n",
        encoding="utf-8",
    )
    cm = ConfigManager(config_path=cfg_path, local_config_path=tmp_path / "local.yaml")
    reg = EngineRegistry()

    # Case A: Bottom-band subtitle detected -> fail QA + trigger autofix strip of mid-dialogue
    reg.register_writer_adapter(
        "tiiny_ai",
        _FakeTiinyOcrAdapter(
            [{"text": "WE MUST HURRY!", "score": 0.94, "norm_box": (0.18, 0.85, 0.82, 0.94)}]
        ),  # type: ignore[arg-type]
    )
    slot_sub = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=["Hero running", "coat", "mid-dialogue intense gaze", "anime style"],
    )
    report = audit_panel_image(
        image_path=panel_img,
        slot=slot_sub,
        config_manager=cm,
        engine_registry=reg,
        use_vlm=False,
        use_ocr=True,
    )
    assert report.ocr_baked_text_detected is True
    assert report.passed is False
    assert report.reroll_recommended is True
    assert report.score <= 58
    assert "baked_subtitle_ocr" in report.defects
    assert report.ocr_detected_texts == ["WE MUST HURRY!"]
    assert report.ocr_model == TIINY_OCR_MODEL

    proj = ProjectState(slug="ocrtest", title="OCR Test", pages=[Page(page_number=1, template_id="full_bleed_splash_1panel", slots={"s1": slot_sub})])
    fixed_chunks, fixed_neg, applied = _build_autofix_patch_from_qa(slot_sub, proj, report)
    assert "mid-dialogue" not in fixed_chunks[2].lower()
    assert "anime subtitles" in fixed_neg.lower()
    assert any("subtitles" in a.lower() for a in applied)

    # Case B: Mid-panel neon sign explicitly requested in prompt -> NOT false-flagged!
    reg.register_writer_adapter(
        "tiiny_ai",
        _FakeTiinyOcrAdapter(
            [{"text": "RAMEN", "score": 0.91, "norm_box": (0.22, 0.25, 0.48, 0.34)}]
        ),  # type: ignore[arg-type]
    )
    slot_sign = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=["Rainy alley with glowing neon sign reading RAMEN", "", "cyberpunk night", "comic art"],
    )
    rep_sign = audit_panel_image(
        image_path=panel_img,
        slot=slot_sign,
        config_manager=cm,
        engine_registry=reg,
        use_vlm=False,
        use_ocr=True,
    )
    assert rep_sign.ocr_baked_text_detected is False
    assert rep_sign.passed is True

    # Case C: Mid-panel gibberish on non-sign slot -> flagged as baked_text_ocr
    slot_clean = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=["Hero in forest clearing", "cloak", "morning light", "comic art"],
    )
    rep_gib = audit_panel_image(
        image_path=panel_img,
        slot=slot_clean,
        config_manager=cm,
        engine_registry=reg,
        use_vlm=False,
        use_ocr=True,
    )
    assert rep_gib.ocr_baked_text_detected is True
    assert "baked_text_ocr" in rep_gib.defects
    assert rep_gib.passed is False

    # Case D: Live parser sanity for ocr_tiiny_image — verifies use_layout=False, image-block skip, and poly fallback
    seen_payloads: list[dict[str, Any]] = []

    def _fake_http_bytes(method: str, url: str, payload: dict[str, Any] | None = None, **kw: Any) -> bytes:
        if isinstance(payload, dict):
            seen_payloads.append(payload)
        return json.dumps(
            {
                "model": "pp-ocrv6-medium",
                "data": [
                    {
                        "text": "TESTSUB",
                        "lines": [
                            {"text": "", "score": 0.6, "box": [0, 0, 640, 640], "type": "image"},
                            {"text": "TESTSUB", "score": 0.95, "box": [64, 576, 576, 620], "type": "text"},
                            {
                                "text": "POLYLINE",
                                "score": 0.88,
                                "poly": [[128, 520], [512, 520], [512, 560], [128, 560]],
                                "type": "text",
                            },
                        ],
                    }
                ],
            }
        ).encode("utf-8")

    monkeypatch.setattr("panelpress.adapters.tiiny._http_bytes", _fake_http_bytes)
    parsed = ocr_tiiny_image("http://127.0.0.1:18843", panel_img)
    assert seen_payloads and seen_payloads[0].get("use_layout") is False
    assert [ln["text"] for ln in parsed["lines"]] == ["TESTSUB", "POLYLINE"]
    assert parsed["lines"][0]["norm_box"] == (0.1, 0.9, 0.9, 0.9688)
    assert parsed["lines"][1]["norm_box"] == (0.2, 0.8125, 0.8, 0.875)

    # Case E: Bottom-band pseudo-glyph banner (e.g. 5 CJK glyphs at 0.34 confidence, wide strip) IS caught,
    # while single-character decorative hits and mid-panel low-conf artifacts are NOT false-flagged.
    reg.register_writer_adapter(
        "tiiny_ai",
        _FakeTiinyOcrAdapter(
            [
                {"text": "中", "score": 0.92, "norm_box": (0.4, 0.5, 0.55, 0.6)},
                {"text": "状会舍传渠", "score": 0.336, "norm_box": (0.38, 0.883, 0.61, 0.923)},
            ]
        ),  # type: ignore[arg-type]
    )
    rep_pseudo = audit_panel_image(
        image_path=panel_img,
        slot=slot_clean,
        config_manager=cm,
        engine_registry=reg,
        use_vlm=False,
        use_ocr=True,
    )
    assert rep_pseudo.ocr_baked_text_detected is True
    assert "baked_subtitle_ocr" in rep_pseudo.defects
    assert rep_pseudo.ocr_detected_texts == ["状会舍传渠"]


# ---------------------------------------------------------------------------
# 4. New Styles (25), Print Finishes (10), Borders (18), Templates (26)
# ---------------------------------------------------------------------------


def test_new_styles_finishes_borders_and_templates_render_cleanly(tmp_path: Path) -> None:
    assert len(GENRE_STYLE_PRESETS) == 31
    assert len(KOMA_TEMPLATES) == 32

    sg = resolve_style_preset("stained_glass")
    bp = resolve_style_preset("cyanotype")
    assert sg is not None and sg["id"] == "stained_glass_gothic"
    assert bp is not None and bp["id"] == "blueprint_cyber_manual"

    src = Image.new("RGB", (256, 256), color=(180, 92, 68))
    draw = ImageDraw.Draw(src)
    draw.rectangle([32, 32, 224, 224], fill=(240, 210, 120))
    cathedral = apply_style_print_finish(src, "cathedral_glow", seed_key="sg1")
    cyano = apply_style_print_finish(src, "cyanotype_print", seed_key="bp1")
    assert cathedral.size == src.size and cathedral.mode == "RGB"
    assert cyano.size == src.size and cyano.mode == "RGB"
    # Cyanotype print shifts RGB heavily into Prussian-blue channel dominance (B > R)
    c_arr = np.asarray(cyano, dtype=np.float32)
    assert float(c_arr[:, :, 2].mean()) > float(c_arr[:, :, 0].mean()) + 30.0
    src.close()
    cathedral.close()
    cyano.close()

    assert resolve_template_id("action_slash") == "manga_action_slash_4panel"
    assert resolve_template_id("character_spotlight") == "character_spotlight_3panel"

    panel_png = _make_sample_panel(tmp_path / "p.png")
    for tpl_id, border_style, finish in (
        ("manga_action_slash_4panel", "stained_glass_lead", "cathedral_glow"),
        ("character_spotlight_3panel", "cyanotype_grid", "cyanotype_print"),
    ):
        meta = KOMA_TEMPLATES[tpl_id]
        slots: dict[str, Slot] = {}
        for s in meta["slots"]:
            nw, nh = s["native_size"]
            assert nw >= 512 and nh >= 512 and nw % 64 == 0 and nh % 64 == 0
            x0, y0, x1, y1 = s["bbox"]
            assert 0 <= x0 < x1 <= PAGE_W and 0 <= y0 < y1 <= PAGE_H
            slots[s["slot_id"]] = Slot(slot_id=s["slot_id"], panel_id=f"p1_{s['slot_id']}")
        pg = Page(page_number=1, template_id=tpl_id, scene_header="TEST BEAT", slots=slots)
        out_png = tmp_path / f"{tpl_id}.png"
        render_koma_page(
            {
                "page_number": 1,
                "template_id": tpl_id,
                "scene_header": pg.scene_header,
                "panels": [
                    {"panel_id": f"p1_{sid}", "image_path": str(panel_png)}
                    for sid in meta["slot_ids"]
                ],
            },
            out_png,
            comic_title="WAVE 9 TEST",
            page_chrome=PageChromeConfig(border_style=border_style, print_finish=finish),
        )
        with Image.open(out_png) as rendered:
            assert rendered.size == (PAGE_W, PAGE_H)
            assert rendered.mode == "RGB"


# ---------------------------------------------------------------------------
# 5. Expressive Stage-Cue Prosody & Beat Timings
# ---------------------------------------------------------------------------


def test_parse_dialogue_stage_cues_strips_directions_and_routes_style() -> None:
    txt, style, mult = parse_dialogue_stage_cues("(whispering) Stay behind the archway.", "speech")
    assert txt == "Stay behind the archway."
    assert style == "whisper"
    assert mult == 1.0

    txt2, style2, mult2 = parse_dialogue_stage_cues("(urgently) Open the vault gate?!", "speech")
    assert txt2 == "Open the vault gate?!"
    assert style2 == "speech"
    assert mult2 > 1.05

    txt3, style3, mult3 = parse_dialogue_stage_cues("(shouting) Hold the line!", "speech")
    assert txt3 == "Hold the line!"
    assert style3 == "shout"

    # Explicit non-default balloon style is respected over inline cue
    txt4, style4, _ = parse_dialogue_stage_cues("(whispering) Never mind!", "shout")
    assert txt4 == "Never mind!"
    assert style4 == "shout"

    # Square-bracket stage cues (common in LLM scripts) also strip cleanly and route style
    txt5, style5, _ = parse_dialogue_stage_cues("[whispering] The seals are waking.", "speech")
    assert txt5 == "The seals are waking."
    assert style5 == "whisper"

    txt6, style6, _ = parse_dialogue_stage_cues("[shouting] Behold the dawn rose!", "speech")
    assert txt6 == "Behold the dawn rose!"
    assert style6 == "shout"

    # Mismatched delimiters are NOT stripped
    txt7, style7, _ = parse_dialogue_stage_cues("(whispering] keep literal", "speech")
    assert txt7 == "(whispering] keep literal"
    assert style7 == "speech"


# ---------------------------------------------------------------------------
# 6. Native Motion Comic MP4 Export (Real ffmpeg E2E + Edge Cases + MCP #62)
# ---------------------------------------------------------------------------


def test_motion_comic_video_export_e2e_and_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(MCP_TOOLS) == 80
    assert any(t["name"] == "export_motion_comic_video" for t in MCP_TOOLS)
    assert ease_in_out_cubic(0.0) == 0.0
    assert ease_in_out_cubic(1.0) == 1.0
    vp = compute_stage_viewport([0.1, 0.1, 0.5, 0.5], (1280, 720))
    assert vp[2] > 0 and vp[3] > 0
    assert abs((vp[2] / vp[3]) - (1280.0 / 720.0)) < 0.02

    client, store, cm, reg = _make_test_app(tmp_path)
    r_create = client.post(
        "/api/projects",
        json={"slug": "motion-demo", "title": "Motion Demo", "page_count": 1},
    )
    assert r_create.status_code == 201
    pdir = store.project_dir("motion-demo")
    proj = store.get_project("motion-demo")
    _make_sample_panel(pdir / "panels" / "p1_s1.png")

    s1 = proj.pages[0].slots["s1"]
    s1.balloons = [Balloon(speaker="Hero", text="(whispering) Watch the ridge.", style="speech")]
    s1.sfx = [SfxItem(text="WHOOSH!")]
    store.save_project(proj)

    # First verify beat_timings come back from export_audio_drama_mix
    mix_res = export_audio_drama_mix(
        slug="motion-demo",
        project_store=store,
        config_manager=cm,
        engine_registry=reg,
        synthesize_missing=False,
        stereo=True,
    )
    assert mix_res["ok"] is True
    assert len(mix_res["beat_timings"]) >= 2
    assert mix_res["beat_timings"][0]["start_sec"] == 0.0
    assert mix_res["beat_timings"][0]["end_sec"] > 0.0

    # Missing ffmpeg -> clean HTTP 503
    monkeypatch.setattr("panelpress.compositor.video_export.resolve_ffmpeg_binary", lambda: None)
    r_503 = client.post("/api/projects/motion-demo/export/video", json={"fps": 12})
    assert r_503.status_code == 503
    monkeypatch.undo()

    # Unknown slug -> 404
    assert client.post("/api/projects/nonexistent-slug/export/video", json={}).status_code == 404
    # Invalid aspect ratio -> 422
    assert client.post("/api/projects/motion-demo/export/video", json={"aspect_ratio": "ultrawide"}).status_code == 422

    # Real ffmpeg MP4 encode verification (landscape + subtitles, and portrait)
    r_vid = client.post(
        "/api/projects/motion-demo/export/video",
        json={
            "aspect_ratio": "landscape",
            "fps": 12,
            "burn_subtitles": True,
            "synthesize_missing": False,
            "stereo": True,
        },
    )
    assert r_vid.status_code == 200, r_vid.text
    body = r_vid.json()
    assert body["ok"] is True
    assert body["width"] == 1280
    assert body["height"] == 720
    assert body["fps"] == 12
    assert body["burn_subtitles"] is True
    assert body["size_bytes"] > 4096
    mp4_file = pdir / body["video_path"]
    assert mp4_file.is_file()
    header = mp4_file.read_bytes()[:16]
    assert b"ftyp" in header
    assert body["poster_path"] and (pdir / body["poster_path"]).is_file()

    # Portrait 9:16 encode verification
    r_port = client.post(
        "/api/projects/motion-demo/export/video",
        json={
            "aspect_ratio": "portrait",
            "fps": 12,
            "synthesize_missing": False,
        },
    )
    assert r_port.status_code == 200, r_port.text
    pbody = r_port.json()
    assert pbody["width"] == 720 and pbody["height"] == 1280
    assert (pdir / pbody["video_path"]).is_file()

    # Verify actual H.264 + AAC stereo streams by decoding/probing via the resolved ffmpeg binary
    from panelpress.compositor.video_export import resolve_ffmpeg_binary

    ffmpeg_bin = resolve_ffmpeg_binary()
    assert ffmpeg_bin is not None
    probe_proc = subprocess.run(
        [ffmpeg_bin, "-i", str(mp4_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    probe_info = (probe_proc.stderr or "") + (probe_proc.stdout or "")
    assert "Video: h264" in probe_info
    assert "1280x720" in probe_info
    assert "Audio: aac" in probe_info
    assert "stereo" in probe_info


# ---------------------------------------------------------------------------
# 7. Deep Regression Tests for Wave 9 Hardening Fixes
# ---------------------------------------------------------------------------


def test_cast_member_real_fields_gender_and_stylized_skin_clone_gate() -> None:
    from panelpress.qa_service import _evaluate_extra_face_clone_gate

    # Real CastMember fields (`archetype` + `sheet_notes`) trigger `1boy, solo` even when hair_lock is gender-neutral
    kane = CastMember(
        id="c_kane",
        name="Kane",
        canonical_hair_lock="short dark hair, scar across brow",
        default_wardrobe="long grey coat",
        archetype="Grizzled male detective",
        sheet_notes="tall rugged man in his 40s",
    )
    pos, _ = compile_drawthings_prompt(
        positive="Kane examining a clue in the alley",
        negative="worst quality",
        cast={"c_kane": kane},
        character_profile_ids=["c_kane"],
        model_name="nova_anime_xl_f16.ckpt",
    )
    assert "1boy, solo" in pos
    assert "1girl" not in pos

    # Noisy HSV skin_focal_cluster is exempt on blocky pixel art, while vlm_critic still catches real clones
    px_slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="character",
        character_profile_ids=["c_kane"],
        chunks=["Kane crouching in dungeon", "tunic", "torchlight", "16-bit SNES pixel art RPG illustration"],
    )
    two_boxes = [(0.14, 0.14, 0.34, 0.42), (0.64, 0.14, 0.84, 0.42)]
    trig_skin, _, _ = _evaluate_extra_face_clone_gate(
        px_slot, two_boxes, face_detection_method="skin_focal_cluster", style_preset="pixel_art_16bit"
    )
    assert trig_skin is False
    trig_vlm, _, _ = _evaluate_extra_face_clone_gate(
        px_slot, two_boxes, face_detection_method="vlm_critic", style_preset="pixel_art_16bit"
    )
    assert trig_vlm is True


def test_lettering_strips_stage_cues_and_speed_aware_audio_cache_keys(tmp_path: Path) -> None:
    panel_png = _make_sample_panel(tmp_path / "bal_panel.png")
    out_png = tmp_path / "bal_page.png"
    meta: dict[str, Any] = {}
    render_koma_page(
        {
            "page_number": 1,
            "template_id": "full_bleed_splash_1panel",
            "scene_header": "STAGE CUE TEST",
            "panels": [
                {
                    "panel_id": "p1_s1",
                    "image_path": str(panel_png),
                    "dialogue": [
                        {"speaker": "Marcus", "text": "(whispering) Keep low.", "style": "speech"},
                        {"speaker": "Marcus", "text": "(shouting) Vault door!", "style": "speech"},
                    ],
                }
            ],
        },
        out_png,
        comic_title="CUE TEST",
        metadata_out=meta,
    )
    resolved = meta["panel_lettering"][0]["resolved_balloons"]
    assert [b["style"] for b in resolved] == ["whisper", "shout"]

    # Speed-aware audio_cache_key: backward compatible at 1.0, distinct at 1.25 / prosody speed
    k_base = audio_cache_key("kokoro:af_bella", "warm", "Watch out!", style="speech")
    k_one = audio_cache_key("kokoro:af_bella", "warm", "Watch out!", style="speech", speed=1.0)
    k_fast = audio_cache_key("kokoro:af_bella", "warm", "Watch out!", style="speech", speed=1.25)
    assert k_base == k_one
    assert k_fast != k_base

    client, store, cm, reg = _make_test_app(tmp_path)
    client.post("/api/projects", json={"slug": "cue-sync", "title": "Cue Sync", "page_count": 1})
    proj = store.get_project("cue-sync")
    proj.cast["marcus"] = CastMember(id="marcus", name="Marcus", voice_speed=1.2)
    proj.pages[0].slots["s1"].balloons = [
        Balloon(speaker="Marcus", text="(urgently) Watch the ridge?!", style="speech")
    ]
    store.save_project(proj)
    script = build_playback_script(proj, store.project_dir("cue-sync"), config_manager=cm, engine_registry=reg)
    beat0 = script["beats"][0]
    assert beat0["text"] == "Watch the ridge?!"
    assert beat0["prosody_speed_mult"] > 1.05
    mix = export_audio_drama_mix(
        slug="cue-sync",
        project_store=store,
        config_manager=cm,
        engine_registry=reg,
        synthesize_missing=False,
    )
    # Burned subtitles receive clean spoken text without raw "(urgently)" stage cues
    assert "(urgently)" not in mix["beat_timings"][0]["text"].lower()
    assert mix["beat_timings"][0]["text"] == "Watch the ridge?!"


def test_video_viewport_preserves_tall_panels_and_multipage_cache_eviction(tmp_path: Path) -> None:
    # Tall panel (character_spotlight_3panel s1: 704x1716) in 16:9 landscape must NOT clip top or bottom!
    tall_bbox = [32 / PAGE_W, 68 / PAGE_H, 736 / PAGE_W, 1784 / PAGE_H]
    cx, cy, vw, vh = compute_stage_viewport(tall_bbox, (1280, 720))
    assert abs((vw / vh) - (1280.0 / 720.0)) < 1e-3
    assert vh >= (1784 - 68) * 1.15
    # Verify actual sampled pixels preserve bright top & bottom strips of the tall panel inside 1280x720
    stage = Image.new("RGB", (PAGE_W, PAGE_H), color=(20, 20, 28))
    d = ImageDraw.Draw(stage)
    d.rectangle([32, 68, 736, 130], fill=(255, 40, 40))  # Top header band
    d.rectangle([32, 1720, 736, 1784], fill=(40, 255, 80))  # Bottom edge band
    frame = _sample_camera_frame(stage, (cx, cy, vw, vh), (1280, 720), zoom_factor=1.0)
    arr = np.asarray(frame)
    has_red_top = bool(np.any((arr[:, :, 0] > 200) & (arr[:, :, 1] < 80)))
    has_green_bot = bool(np.any((arr[:, :, 1] > 200) & (arr[:, :, 0] < 80)))
    stage.close()
    frame.close()
    assert has_red_top and has_green_bot

    # Multi-page export: Page 1 full-bleed (spotlight returns base_st) + Page 2 6-panel (triggers >6 cache evictions) + Page 3
    client, store, cm, reg = _make_test_app(tmp_path)
    client.post("/api/projects", json={"slug": "multi-vid", "title": "Multi Vid", "page_count": 3})
    proj = store.get_project("multi-vid")
    pdir = store.project_dir("multi-vid")
    _make_sample_panel(pdir / "panels" / "p1_s1.png", (60, 100, 160))
    proj.pages[0].template_id = "full_bleed_splash_1panel"
    proj.pages[0].slots = {
        "s1": Slot(
            slot_id="s1",
            panel_id="p1_s1",
            balloons=[Balloon(speaker="Hero", text="(whispering) Page one begins.")],
        )
    }
    proj.pages[1].template_id = "asymmetric_6panel_grid"
    proj.pages[1].slots = {
        f"s{i}": Slot(
            slot_id=f"s{i}",
            panel_id=f"p2_s{i}",
            balloons=[Balloon(speaker="Hero", text=f"Panel {i}.")],
        )
        for i in range(1, 7)
    }
    proj.pages[2].template_id = "character_spotlight_3panel"
    proj.pages[2].slots = {
        f"s{i}": Slot(
            slot_id=f"s{i}",
            panel_id=f"p3_s{i}",
            balloons=[Balloon(speaker="Hero", text=f"Finale {i}.")],
        )
        for i in range(1, 4)
    }
    store.save_project(proj)

    r_vid = client.post(
        "/api/projects/multi-vid/export/video",
        json={"aspect_ratio": "landscape", "fps": 12, "burn_subtitles": True, "synthesize_missing": False},
    )
    assert r_vid.status_code == 200, r_vid.text
    vb = r_vid.json()
    assert vb["ok"] is True
    assert vb["size_bytes"] > 4096
    assert (pdir / vb["video_path"]).is_file()
