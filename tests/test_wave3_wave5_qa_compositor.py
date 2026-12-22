"""Clean-room tests for Wave 3 (QA clone gate, page critic, speaker grounding, torso exclusion) & Wave 5 (typography, front-cover dedup, dynamic back-cover dossier)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult
from panelpress.compositor.koma import (
    _compute_back_cover_layout,
    _normalize_interior_scene_label,
    page_model_to_koma_spec,
    render_koma_page,
)
from panelpress.compositor.lettering import (
    _rect_intersection_area,
    normalize_panel_data,
    render_panel_lettering,
    resolve_balloon_placement,
    sanitize_comic_text,
)
from panelpress.models import (
    Balloon,
    EngineConfig,
    Page,
    PanelRender,
    Slot,
    StudioConfig,
    VlmQaReport,
)
from panelpress.page_critic import audit_composited_page
from panelpress.qa_service import audit_panel_image


def _draw_two_face_panel(
    out_path: Path,
    *,
    size: tuple[int, int] = (1024, 640),
    left_box: tuple[float, float, float, float] = (0.14, 0.14, 0.34, 0.42),
    right_box: tuple[float, float, float, float] = (0.64, 0.14, 0.84, 0.42),
) -> Path:
    w, h = size
    im = Image.new("RGB", (w, h), (22, 28, 44))
    draw = ImageDraw.Draw(im)
    for gx in range(0, w, 96):
        draw.line([(gx, 0), (gx, h)], fill=(38, 48, 72), width=2)
    for x0n, y0n, x1n, y1n in (left_box, right_box):
        fx0, fy0, fx1, fy1 = int(x0n * w), int(y0n * h), int(x1n * w), int(y1n * h)
        draw.ellipse([fx0, fy0, fx1, fy1], fill=(234, 188, 156), outline=(42, 26, 20), width=3)
        ew = max(4, (fx1 - fx0) // 6)
        eh = max(4, (fy1 - fy0) // 8)
        ey = fy0 + (fy1 - fy0) // 3
        draw.ellipse([fx0 + ew, ey, fx0 + ew * 2, ey + eh], fill=(20, 24, 38))
        draw.ellipse([fx1 - ew * 2, ey, fx1 - ew, ey + eh], fill=(20, 24, 38))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "PNG")
    im.close()
    return out_path


class _FakeCfg:
    def load(self) -> StudioConfig:
        return StudioConfig(
            engines=[
                EngineConfig(
                    id="w-vlm",
                    name="Fake VLM",
                    role="writer",
                    adapter="lm_studio",
                    endpoint="http://127.0.0.1:1234",
                    default_model="qwen3.5-vl-9b",
                    enabled=True,
                )
            ]
        )

    def get_engine(self, eid: str) -> EngineConfig | None:
        return self.load().engines[0] if eid == "w-vlm" else None


class _FakeVlmReg:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def get_writer_adapter(self, _name: str) -> Any:
        payload = self._payload

        class _W:
            def chat(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
                return {"model": "qwen3.5-vl-9b", "content": json.dumps(payload)}

        return _W()

    def probe(self, eng: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=eng.id,
            adapter=eng.adapter,
            status="online",
            online=True,
            vlm_models=["qwen3.5-vl-9b"],
            loaded_models=["qwen3.5-vl-9b"],
        )


# ---------------------------------------------------------------------------
# Wave 3.1: Deterministic Extra-Face Clone Gate
# ---------------------------------------------------------------------------


def test_qa_clone_gate_fails_extra_faces_and_cannot_be_overridden_by_vlm(tmp_path: Path) -> None:
    two_face_png = _draw_two_face_panel(tmp_path / "clone_duo.png")
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="character",
        character_profile_ids=["elena"],
        chunks=["Elena standing alone", "dark trenchcoat", "looking ahead", "rainy street"],
    )

    # 1. Deterministic CV-only check (use_vlm=False) catches 2 prominent faces for 1 bound character
    rep_cv = audit_panel_image(image_path=two_face_png, slot=slot, use_vlm=False)
    assert rep_cv.passed is False
    assert rep_cv.facial_coherence_ok is False
    assert rep_cv.reroll_recommended is True
    assert rep_cv.score <= 48
    assert "unexpected_extra_faces_cv" in rep_cv.defects
    assert "2 prominent face(s)" in rep_cv.notes

    # 2. VLM cannot override deterministic clone failure even when VLM returns pass=True, score=95
    fake_reg = _FakeVlmReg(
        {
            "pass": True,
            "score": 95,
            "subject_count": 1,
            "twin_clone_detected": False,
            "finger_anatomy_ok": True,
            "facial_coherence_ok": True,
            "prompt_adherence_ok": True,
            "identity_match_ok": True,
            "face_bbox": [0.14, 0.14, 0.34, 0.42],
            "face_bboxes": [[0.14, 0.14, 0.34, 0.42]],
            "defects": [],
            "reroll_recommended": False,
            "notes": "Looks good.",
        }
    )
    rep_vlm = audit_panel_image(
        image_path=two_face_png,
        slot=slot,
        config_manager=_FakeCfg(),  # type: ignore[arg-type]
        engine_registry=fake_reg,  # type: ignore[arg-type]
        use_vlm=True,
    )
    assert rep_vlm.passed is False
    assert rep_vlm.facial_coherence_ok is False
    assert rep_vlm.reroll_recommended is True
    assert rep_vlm.score <= 48
    assert "unexpected_extra_faces_cv" in rep_vlm.defects

    # 3. Post-VLM face_bboxes > expected_count also triggers when CV saw no faces
    blank_struct = tmp_path / "struct.png"
    im = Image.new("RGB", (768, 768), (28, 36, 56))
    ImageDraw.Draw(im).rectangle([80, 80, 680, 680], outline=(100, 140, 200), width=4)
    im.save(blank_struct, "PNG")
    im.close()
    fake_reg_two = _FakeVlmReg(
        {
            "pass": True,
            "score": 93,
            "subject_count": 2,
            "twin_clone_detected": False,
            "finger_anatomy_ok": True,
            "facial_coherence_ok": True,
            "prompt_adherence_ok": True,
            "identity_match_ok": True,
            "face_bboxes": [[0.14, 0.14, 0.34, 0.42], [0.60, 0.14, 0.80, 0.42]],
            "defects": [],
            "reroll_recommended": False,
            "notes": "Two faces visible.",
        }
    )
    rep_post_vlm = audit_panel_image(
        image_path=blank_struct,
        slot=slot,
        config_manager=_FakeCfg(),  # type: ignore[arg-type]
        engine_registry=fake_reg_two,  # type: ignore[arg-type]
        use_vlm=True,
    )
    assert rep_post_vlm.passed is False
    assert rep_post_vlm.score <= 48
    assert "unexpected_extra_faces_cv" in rep_post_vlm.defects


def test_qa_clone_gate_exemptions_crowd_tiny_background_and_environment(tmp_path: Path) -> None:
    # 1. Crowd keyword exemption
    two_face_png = _draw_two_face_panel(tmp_path / "crowd_duo.png")
    for kw in ("busy crowd behind her", "curious bystanders", "group of commuters"):
        crowd_slot = Slot(
            slot_id="s1",
            panel_id="p1_s1",
            panel_type="character",
            character_profile_ids=["elena"],
            chunks=["Elena walking", "coat", kw, "subway platform"],
        )
        rep = audit_panel_image(image_path=two_face_png, slot=crowd_slot, use_vlm=False)
        assert "unexpected_extra_faces_cv" not in rep.defects
        assert rep.passed is True

    # 2. Tiny background-face exemption (< 0.25 * primary_area and < 0.015 of frame)
    # Primary face: 0.28 x 0.36 = 0.1008; tiny background face: 0.08 x 0.10 = 0.008 (< 0.015 and < 0.0252)
    tiny_bg_png = _draw_two_face_panel(
        tmp_path / "tiny_bg.png",
        left_box=(0.18, 0.16, 0.46, 0.52),
        right_box=(0.76, 0.22, 0.84, 0.32),
    )
    solo_slot = Slot(
        slot_id="s2",
        panel_id="p1_s2",
        panel_type="character",
        character_profile_ids=["elena"],
        chunks=["Elena in alley", "trenchcoat", "looking back", "rain"],
    )
    rep_tiny = audit_panel_image(image_path=tiny_bg_png, slot=solo_slot, use_vlm=False)
    assert "unexpected_extra_faces_cv" not in rep_tiny.defects
    assert rep_tiny.passed is True

    # 3. Environment panel exemption
    env_slot = Slot(
        slot_id="s3",
        panel_id="p1_s3",
        panel_type="environment",
        character_profile_ids=["elena"],
        chunks=["empty plaza", "", "", "night"],
    )
    rep_env = audit_panel_image(image_path=two_face_png, slot=env_slot, use_vlm=False)
    assert "unexpected_extra_faces_cv" not in rep_env.defects


# ---------------------------------------------------------------------------
# Wave 3.2: Page Critic Clone Propagation & Visual-Review Coverage Notes
# ---------------------------------------------------------------------------


def test_page_critic_propagates_clone_defect_and_reports_vlm_coverage(tmp_path: Path) -> None:
    panel_img = _draw_two_face_panel(tmp_path / "p_clone.png")
    page_png = tmp_path / "page_001.png"

    clone_qa = VlmQaReport(
        passed=False,
        score=48,
        vlm_mode="deterministic_local",
        facial_coherence_ok=False,
        all_face_bboxes=[(0.14, 0.14, 0.34, 0.42), (0.64, 0.14, 0.84, 0.42)],
        defects=["unexpected_extra_faces_cv"],
        reroll_recommended=True,
    )
    vlm_ok_qa = VlmQaReport(
        passed=True,
        score=94,
        vlm_mode="tiiny_vlm",
        vlm_model="qwen3.5-vl-9b",
        all_face_bboxes=[(0.25, 0.15, 0.55, 0.45)],
    )
    cv_only_qa = VlmQaReport(
        passed=True,
        score=92,
        vlm_mode="deterministic_local",
    )

    page = Page(
        page_number=1,
        template_id="turning_point_4panel",
        scene_header="OPENING",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_id="p1_s1",
                character_profile_ids=["elena"],
                renders=[
                    PanelRender(
                        render_id="r1",
                        image_path=str(panel_img),
                        width=1024,
                        height=640,
                        seed=1,
                        engine_id="blueprint-local",
                        qa_report=clone_qa,
                    )
                ],
                active_render_id="r1",
            ),
            "s2": Slot(
                slot_id="s2",
                panel_id="p1_s2",
                character_profile_ids=["kaelen"],
                renders=[
                    PanelRender(
                        render_id="r2",
                        image_path=str(panel_img),
                        width=1024,
                        height=640,
                        seed=2,
                        engine_id="blueprint-local",
                        qa_report=vlm_ok_qa,
                    )
                ],
                active_render_id="r2",
            ),
            "s3": Slot(
                slot_id="s3",
                panel_id="p1_s3",
                panel_type="environment",
                renders=[
                    PanelRender(
                        render_id="r3",
                        image_path=str(panel_img),
                        width=1024,
                        height=640,
                        seed=3,
                        engine_id="blueprint-local",
                        qa_report=cv_only_qa,
                    )
                ],
                active_render_id="r3",
            ),
            "s4": Slot(slot_id="s4", panel_id="p1_s4"),
        },
    )
    meta_out: dict[str, Any] = {}
    render_koma_page(page, page_png, comic_title="TEST", metadata_out=meta_out)
    report = audit_composited_page(page, page_png, meta_out, use_vlm=False)

    assert report.passed is False
    assert report.cross_panel_consistency_ok is False
    assert report.score < 100
    clone_issues = [iss for iss in report.issues if iss.code == "slot_clone_or_extra_faces"]
    assert len(clone_issues) == 1
    assert clone_issues[0].severity == "error"
    assert clone_issues[0].slot_id == "s1"
    # 3 rendered slots (s1, s2, s3), 1 VLM-audited (s2)
    assert "1/3" in report.notes
    assert "VLM" in report.notes
    assert "basic local checks" in report.notes.lower()


# ---------------------------------------------------------------------------
# Wave 3.3: Multi-Face Speaker Grounding & Torso Exclusion
# ---------------------------------------------------------------------------


def test_normalize_panel_data_forwards_character_profile_ids_and_chunks() -> None:
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        character_profile_ids=["elena", "kaelen"],
        chunks=["Elena on left", "coat", "talking", "cafe"],
    )
    norm = normalize_panel_data(slot)
    assert norm["character_profile_ids"] == ["elena", "kaelen"]
    assert norm["chunks"] == ["Elena on left", "coat", "talking", "cafe"]

    page = Page(
        page_number=1,
        template_id="turning_point_4panel",
        slots={
            "s1": slot,
            "s2": Slot(slot_id="s2", panel_id="p1_s2"),
            "s3": Slot(slot_id="s3", panel_id="p1_s3"),
            "s4": Slot(slot_id="s4", panel_id="p1_s4"),
        },
    )
    spec = page_model_to_koma_spec(page, cast_names={"elena": "Dr. Elena Vance", "kaelen": "Kaelen Voss"})
    assert spec["cast_names"] == {"elena": "Dr. Elena Vance", "kaelen": "Kaelen Voss"}
    assert spec["panels"][0]["character_profile_ids"] == ["elena", "kaelen"]


def test_multiface_speaker_grounding_uses_cast_order_and_prompt_cues() -> None:
    slot_bbox = {"bbox": [0, 0, 800, 600], "polygon": [[0, 0], [800, 0], [800, 600], [0, 600]]}
    two_faces = [[0.10, 0.18, 0.30, 0.46], [0.68, 0.18, 0.88, 0.46]]

    # 1. Cast order + cast_names matching when Kaelen (index 1) speaks first without position hints
    im1 = Image.new("RGB", (800, 600), (24, 28, 40))
    slot_cast = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        character_profile_ids=["elena_vance", "kaelen_voss"],
        chunks=["two detectives in alley", "trenchcoats", "discussing clues", "night"],
        balloons=[
            Balloon(speaker="Voss", text="Check the alley.", position="auto"),
            Balloon(speaker="Elena", text="Already on it.", position="auto"),
        ],
    )
    pdata1 = normalize_panel_data(slot_cast)
    pdata1["face_bboxes"] = two_faces
    sum1 = render_panel_lettering(
        im1,
        slot_bbox,
        pdata1,
        cast_names={"elena_vance": "Dr. Elena Vance", "kaelen_voss": "Kaelen Voss"},
    )
    im1.close()
    assert sum1["resolved_balloons"][0]["speaker"] == "Voss"
    assert sum1["resolved_balloons"][0]["tail_target_norm"][0] > 0.65
    assert sum1["resolved_balloons"][1]["speaker"] == "Elena"
    assert sum1["resolved_balloons"][1]["tail_target_norm"][0] < 0.35

    # 2. Prompt positional cues override cast order ("Kaelen on the left, Elena on the right")
    im2 = Image.new("RGB", (800, 600), (24, 28, 40))
    slot_cues = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        character_profile_ids=["elena_vance", "kaelen_voss"],
        chunks=["Kaelen on the left, Elena on the right", "jackets", "talking", "station"],
        balloons=[
            Balloon(speaker="Kaelen", text="Train is leaving.", position="auto"),
            Balloon(speaker="Elena", text="Let's move.", position="auto"),
        ],
    )
    pdata2 = normalize_panel_data(slot_cues)
    pdata2["face_bboxes"] = two_faces
    sum2 = render_panel_lettering(
        im2,
        slot_bbox,
        pdata2,
        cast_names={"elena_vance": "Dr. Elena Vance", "kaelen_voss": "Kaelen Voss"},
    )
    im2.close()
    assert sum2["resolved_balloons"][0]["tail_target_norm"][0] < 0.35
    assert sum2["resolved_balloons"][1]["tail_target_norm"][0] > 0.65

    # 3. Foreground (larger face) and seated (lower cy face) cues
    im3 = Image.new("RGB", (800, 600), (24, 28, 40))
    fg_left_seated_right = [
        [0.08, 0.12, 0.36, 0.48],  # left, larger (foreground, area=0.1008, cy=0.30)
        [0.66, 0.42, 0.84, 0.64],  # right, smaller, lower (seated, area=0.0396, cy=0.53)
    ]
    slot_fg = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        character_profile_ids=["elena", "kaelen"],
        chunks=["Kaelen in the foreground, Elena seated behind desk", "coats", "talking", "office"],
        balloons=[
            Balloon(speaker="Kaelen", text="Listen closely.", position="auto"),
            Balloon(speaker="Elena", text="I hear you.", position="auto"),
        ],
    )
    pdata3 = normalize_panel_data(slot_fg)
    pdata3["face_bboxes"] = fg_left_seated_right
    sum3 = render_panel_lettering(im3, slot_bbox, pdata3)
    im3.close()
    assert sum3["resolved_balloons"][0]["tail_target_norm"][0] < 0.35  # Kaelen -> foreground (left)
    assert sum3["resolved_balloons"][1]["tail_target_norm"][0] > 0.65  # Elena -> seated (right)


def test_torso_chest_exclusion_zone_for_non_closeup_balloons() -> None:
    # Face centered at [220..380, 120..260] -> torso band [164..436, 260..414] (1.1 * 140 = 154)
    panel = Image.new("RGB", (600, 600), (235, 235, 240))
    face_info = {
        "face_bbox": [220 / 600, 120 / 600, 380 / 600, 260 / 600],
        "eye_band_bbox": [230 / 600, 150 / 600, 370 / 600, 200 / 600],
        "tail_target": [0.5, 0.38],
        "all_face_bboxes": [[220 / 600, 120 / 600, 380 / 600, 260 / 600]],
        "all_eye_band_bboxes": [[230 / 600, 150 / 600, 370 / 600, 200 / 600]],
        "all_tail_targets": [[0.5, 0.38]],
    }
    _, box = resolve_balloon_placement(
        slot_rgb=panel,
        bw=180.0,
        bh=110.0,
        is_caption=False,
        requested_pos="bottom_center",
        is_closeup=False,
        face_info=face_info,
        placed_boxes=[],
        target_tail_px=(300.0, 228.0),
    )
    torso_11x = (220.0 - 0.35 * 160.0, 260.0, 380.0 + 0.35 * 160.0, 260.0 + 1.1 * 140.0)
    assert _rect_intersection_area(box, torso_11x) == 0.0
    panel.close()


# ---------------------------------------------------------------------------
# Wave 5: Native Dashes, Front Cover Tagline Dedup & Dynamic Back Cover Dossier
# ---------------------------------------------------------------------------


def test_wave5_native_dashes_preserved_and_scene_label_normalized() -> None:
    assert sanitize_comic_text("Wait—don't move!") == "Wait—don't move!"
    assert sanitize_comic_text("Pages 1–4 — final cut") == "Pages 1–4 — final cut"
    assert _normalize_interior_scene_label("PAGE 2 — Scene 2 — Harbor", None, 3) == "SCENE 2 — HARBOR"
    assert _normalize_interior_scene_label("PAGE 2 – Scene 2 – Harbor", None, 3) == "SCENE 2 — HARBOR"


def test_wave5_front_cover_tagline_deduplication(tmp_path: Path) -> None:
    out_cover = tmp_path / "front_cover.png"
    tagline_text = "Beneath Sector 04, every signal rewrites the archive."
    spec = {
        "page_number": 1,
        "template_id": "front_cover_hero",
        "scene_header": "FRONT COVER",
        "cover_meta": {
            "cover_title": "CHRONOS ARCHIVE",
            "cover_subtitle": "ISSUE ONE",
            "tagline": tagline_text,
        },
        "panels": [
            {
                "slot_id": "s1",
                "panel_id": "p1_s1",
                "panel_type": "character",
                "captions": [
                    {"text": f'"{tagline_text}"', "position": "bottom_center"},
                    {"text": "Sector 04, Midnight.", "position": "top_left"},
                ],
                "balloons": [],
                "sfx": [],
            },
            {
                "slot_id": "s2",
                "panel_id": "p1_s2",
                "panel_type": "character",
                "captions": [],
                "balloons": [],
                "sfx": [],
            },
        ],
    }
    meta_out: dict[str, Any] = {}
    render_koma_page(spec, out_cover, comic_title="CHRONOS ARCHIVE", metadata_out=meta_out)
    assert out_cover.is_file()

    s1_lettering = next(p for p in meta_out["panel_lettering"] if p["slot_id"] == "s1")
    # Duplicate tagline caption must be suppressed while distinct caption remains
    assert len(s1_lettering["resolved_balloons"]) == 1
    assert len(spec["panels"][0]["captions"]) == 2  # Original spec untouched


def test_wave5_dynamic_back_cover_dossier_layout_zero_overlap(tmp_path: Path) -> None:
    col_y0 = 1690
    prev_syn_y1 = 9999
    for num_rows in (1, 2, 3):
        syn_y0, syn_y1, dos_y0, dos_y1 = _compute_back_cover_layout(num_rows)
        assert syn_y0 == 1042
        assert dos_y1 == 1674
        assert syn_y1 < dos_y0, f"Synopsis overlapped dossier for {num_rows} rows"
        assert dos_y1 < col_y0, f"Dossier overlapped colophon for {num_rows} rows"
        assert syn_y1 <= prev_syn_y1
        prev_syn_y1 = syn_y1

    # 1 row (2 fields) expands synopsis lower than 3 rows (6 fields)
    _, syn_y1_one_row, dos_y0_one_row, _ = _compute_back_cover_layout(1)
    _, syn_y1_three_rows, dos_y0_three_rows, _ = _compute_back_cover_layout(3)
    assert syn_y1_one_row > syn_y1_three_rows
    assert dos_y0_one_row > dos_y0_three_rows

    # Render 2-field and 6-field back covers and verify pixel-level layout bounds
    for count, fields in (
        (2, [{"label": "INVESTIGATOR", "value": "Dr. Elena Vance"}, {"label": "STATUS", "value": "ACTIVE"}]),
        (
            6,
            [
                {"label": "INVESTIGATOR", "value": "Dr. Elena Vance"},
                {"label": "CLEARANCE", "value": "Tier-4"},
                {"label": "SECTOR", "value": "Vault 04"},
                {"label": "EDITION", "value": "300 DPI B5"},
                {"label": "STATUS", "value": "ACTIVE"},
                {"label": "ARCHIVE ID", "value": "PP-STUDIO-001"},
            ],
        ),
    ):
        out_p = tmp_path / f"back_{count}.png"
        render_koma_page(
            {
                "page_number": 4,
                "template_id": "back_cover_dossier",
                "scene_header": "BACK COVER",
                "cover_meta": {
                    "cover_title": "CHRONOS ARCHIVE",
                    "synopsis": " ".join(["Telemetry inside Quantum Relay Vault 04 spikes repeatedly."] * 6),
                    "dossier_fields": fields,
                },
                "panels": [
                    {"slot_id": "s1", "panel_id": "p4_s1", "panel_type": "environment"},
                    {"slot_id": "s2", "panel_id": "p4_s2", "panel_type": "character"},
                ],
            },
            out_p,
            comic_title="CHRONOS ARCHIVE",
        )
        assert out_p.is_file()
        with Image.open(out_p) as im:
            assert im.size == (1280, 1816)
            arr = np.asarray(im)
            # 18px gutter gap between synopsis and dossier stays clean gutter color (#F4F5F8) for 2-field cover
            if count == 2:
                gap_band = arr[syn_y1_one_row + 4 : dos_y0_one_row - 4, 60:780]
                assert int(np.mean(gap_band)) > 230


def test_page_critic_skips_blueprint_wireframes_and_uses_plain_english(tmp_path: Path) -> None:
    """Blueprint placeholders must not trigger cross-panel palette drift or raw internal IDs."""
    from panelpress.models import CastMember, Page, PanelRender, ProjectState, Slot
    from panelpress.page_critic import audit_composited_page

    pdir = tmp_path / "proj"
    (pdir / "panels").mkdir(parents=True)
    (pdir / "pages").mkdir(parents=True)
    bright_img = pdir / "panels" / "p1_s1.png"
    dark_bp_img = pdir / "panels" / "p1_s2.png"
    page_img = pdir / "pages" / "page_001.png"
    Image.new("RGB", (512, 512), (240, 220, 200)).save(bright_img)
    Image.new("RGB", (512, 512), (10, 15, 25)).save(dark_bp_img)
    Image.new("RGB", (1280, 1816), (255, 255, 255)).save(page_img)

    proj = ProjectState(
        slug="plain-critic",
        title="Plain Critic",
        cast={"elena_vance": CastMember(id="elena_vance", name="Elena Vance")},
        pages=[
            Page(
                page_number=1,
                template_id="front_cover_hero",
                composite_path="pages/page_001.png",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        character_profile_ids=["elena_vance"],
                        active_render_id="ren_real",
                        renders=[
                            PanelRender(
                                render_id="ren_real",
                                image_path="panels/p1_s1.png",
                                width=512,
                                height=512,
                                seed=1,
                                engine_id="mac-drawthings",
                                model="flux_3_klein_q8p.ckpt",
                            )
                        ],
                    ),
                    "s2": Slot(
                        slot_id="s2",
                        panel_id="p1_s2",
                        character_profile_ids=["elena_vance"],
                        active_render_id="ren_bp",
                        renders=[
                            PanelRender(
                                render_id="ren_bp",
                                image_path="panels/p1_s2.png",
                                width=512,
                                height=512,
                                seed=2,
                                engine_id="blueprint-local",
                                model="blueprint-grid-v1",
                            )
                        ],
                    ),
                },
            )
        ],
    )
    report = audit_composited_page(
        proj.pages[0], page_img, {}, project=proj, project_dir=pdir, use_vlm=False
    )
    drift_issues = [i for i in report.issues if i.code == "cross_panel_consistency_drift"]
    assert drift_issues == []


def test_qa_clone_gate_ignores_crimson_coat_and_amber_lantern_props(tmp_path: Path) -> None:
    prop_img = tmp_path / "solo_lantern_crimson.png"
    im = Image.new("RGB", (1024, 640), (18, 22, 34))
    draw = ImageDraw.Draw(im)
    # Real face (peach skin with eye ovals)
    draw.ellipse([380, 90, 560, 290], fill=(234, 188, 156))
    draw.ellipse([425, 165, 452, 185], fill=(22, 24, 34))
    draw.ellipse([488, 165, 515, 185], fill=(22, 24, 34))
    # Crimson fabric patch + glowing amber lantern prop that previously triggered warm_deep_skin
    draw.rectangle([120, 220, 310, 480], fill=(142, 77, 69))
    draw.ellipse([660, 180, 820, 390], fill=(153, 94, 47))
    im.save(prop_img, "PNG")
    im.close()

    solo_slot = Slot(
        slot_id="s1",
        panel_id="p3_s1",
        panel_type="character",
        character_profile_ids=["kaito"],
        chunks=["Kaito in crimson cloak holding lantern", "ferry dock", "mist", "night"],
    )
    rep = audit_panel_image(image_path=prop_img, slot=solo_slot, use_vlm=False)
    assert "unexpected_extra_faces_cv" not in rep.defects
    assert rep.passed is True

    # Ensure genuine two-face synthetic panel still fails strictly
    two_face_png = _draw_two_face_panel(tmp_path / "still_two_faces.png")
    rep_clone = audit_panel_image(image_path=two_face_png, slot=solo_slot, use_vlm=False)
    assert "unexpected_extra_faces_cv" in rep_clone.defects
    assert rep_clone.passed is False


def test_page_critic_vlm_hybrid_coverage_note_clarifies_full_page_review(tmp_path: Path) -> None:
    panel_img = _draw_two_face_panel(tmp_path / "p_single.png", left_box=(0.35, 0.16, 0.65, 0.48), right_box=(0.76, 0.22, 0.84, 0.30))
    page_png = tmp_path / "page_hybrid.png"
    page = Page(
        page_number=1,
        template_id="front_cover_hero",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_id="p1_s1",
                character_profile_ids=["kaito"],
                renders=[
                    PanelRender(
                        render_id="r1",
                        image_path=str(panel_img),
                        width=1024,
                        height=640,
                        seed=1,
                        engine_id="blueprint-local",
                        qa_report=VlmQaReport(passed=True, score=92, vlm_mode="deterministic_local"),
                    )
                ],
                active_render_id="r1",
            ),
            "s2": Slot(slot_id="s2", panel_id="p1_s2"),
        },
    )
    meta_out: dict[str, Any] = {}
    render_koma_page(page, page_png, comic_title="HYBRID TEST", metadata_out=meta_out)
    fake_vlm = _FakeVlmReg(
        {
            "pass": True,
            "balloon_face_ok": True,
            "reading_order_ok": True,
            "cross_panel_consistency_ok": True,
            "issues": [],
            "notes": "Clean full-page layout.",
        }
    )
    report = audit_composited_page(
        page,
        page_png,
        meta_out,
        config_manager=_FakeCfg(),  # type: ignore[arg-type]
        engine_registry=fake_vlm,  # type: ignore[arg-type]
        use_vlm=True,
    )
    assert report.mode == "vlm_hybrid"
    assert "Full-page visual review (VLM) completed" in report.notes
    assert "0/1 rendered panel(s) individually VLM-audited" in report.notes


def test_qa_clone_gate_ignores_stylized_monochrome_heuristic_and_keeps_real_gates() -> None:
    from panelpress.qa_service import _evaluate_extra_face_clone_gate

    solo = Slot(slot_id="s4", panel_id="p3_s4", character_profile_ids=["saya"])
    three_boxes = [
        (0.35, 0.0, 0.70, 0.30),
        (0.0, 0.02, 0.22, 0.28),
        (0.72, 0.09, 0.94, 0.34),
    ]
    trig_bw, _, _ = _evaluate_extra_face_clone_gate(
        solo, three_boxes, face_detection_method="stylized_head_eye_cluster"
    )
    assert trig_bw is False

    trig_skin, _, _ = _evaluate_extra_face_clone_gate(
        solo, three_boxes, face_detection_method="skin_focal_cluster"
    )
    assert trig_skin is True

    trig_vlm, _, _ = _evaluate_extra_face_clone_gate(
        solo, three_boxes, face_detection_method="vlm_critic"
    )
    assert trig_vlm is True


def test_explicit_coords_sfx_slides_off_overlapping_balloon() -> None:
    im = Image.new("RGB", (1024, 768), (22, 26, 36))
    slot_bbox = {"bbox": [0, 0, 1024, 768], "polygon": [[0, 0], [1024, 0], [1024, 768], [0, 768]]}
    pdata = {
        "slot_id": "s3",
        "shot_scale": "medium_shot",
        "character_profile_ids": ["ren"],
        "face_bboxes": [[0.22, 0.22, 0.45, 0.56]],
        "balloons": [
            {
                "speaker": "Ren",
                "text": "Wait... that beam isn't the local express.",
                "style": "thought",
                "position": "top_right",
            }
        ],
        "sfx": [
            {
                "text": "SHHHK",
                "position": "auto",
                "coords": [0.76, 0.16],
                "color": "#FFFFFF",
                "outline_color": "#000000",
            }
        ],
    }
    summary = render_panel_lettering(im, slot_bbox, pdata)
    im.close()
    assert len(summary["resolved_balloons"]) == 1
    assert len(summary["resolved_sfx"]) == 1
    bx0, by0, bx1, by1 = summary["resolved_balloons"][0]["canvas_bbox"]
    sx0, sy0, sx1, sy1 = summary["resolved_sfx"][0]["canvas_bbox"]
    inter_w = max(0.0, min(bx1, sx1) - max(bx0, sx0))
    inter_h = max(0.0, min(by1, sy1) - max(by0, sy0))
    assert inter_w * inter_h == 0.0
