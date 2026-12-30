"""Tests for R2 Post-Composite Page Critic (`src/panelpress/page_critic.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult, WriterEngineAdapter
from panelpress.adapters.registry import EngineRegistry
from panelpress.compositor.koma import render_koma_page
from panelpress.config import ConfigManager
from panelpress.models import (
    Balloon,
    CastMember,
    EngineConfig,
    LocationProfile,
    Page,
    PanelRender,
    ProjectState,
    SfxItem,
    Slot,
)
from panelpress.page_critic import audit_composited_page


def _make_portrait_panel(path: Path, bg_rgb: tuple[int, int, int], face_rgb: tuple[int, int, int]) -> Path:
    im = Image.new("RGB", (896, 832), bg_rgb)
    draw = ImageDraw.Draw(im)
    draw.ellipse([280, 140, 616, 520], fill=face_rgb, outline=(25, 20, 20), width=4)
    draw.ellipse([360, 260, 415, 300], fill=(250, 250, 250), outline=(20, 20, 20), width=3)
    draw.ellipse([480, 260, 535, 300], fill=(250, 250, 250), outline=(20, 20, 20), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()
    return path


def _make_page_with_4_slots(tmp_path: Path, *, img_a: Path, img_b: Path | None = None) -> Page:
    b_path = img_b or img_a
    slots = {
        "s1": Slot(
            slot_id="s1",
            panel_id="p1_s1",
            character_profile_ids=["hero"],
            renders=[
                PanelRender(
                    render_id="r1",
                    image_path=str(img_a),
                    width=896,
                    height=832,
                    seed=1,
                    engine_id="blueprint-local",
                )
            ],
            balloons=[
                Balloon(speaker="Hero", text="Stay sharp!", position="top_left"),
                Balloon(speaker="Hero", text="They are coming.", position="bottom_right"),
            ],
            sfx=[SfxItem(text="CRASH", position="bottom_left")],
        ),
        "s2": Slot(
            slot_id="s2",
            panel_id="p1_s2",
            character_profile_ids=["hero"],
            renders=[
                PanelRender(
                    render_id="r2",
                    image_path=str(b_path),
                    width=896,
                    height=832,
                    seed=2,
                    engine_id="blueprint-local",
                )
            ],
            balloons=[Balloon(speaker="Hero", text="Right behind us!", position="top_right")],
        ),
        "s3": Slot(
            slot_id="s3",
            panel_id="p1_s3",
            renders=[
                PanelRender(
                    render_id="r3",
                    image_path=str(img_a),
                    width=1024,
                    height=960,
                    seed=3,
                    engine_id="blueprint-local",
                )
            ],
        ),
        "s4": Slot(
            slot_id="s4",
            panel_id="p1_s4",
            renders=[
                PanelRender(
                    render_id="r4",
                    image_path=str(img_a),
                    width=768,
                    height=896,
                    seed=4,
                    engine_id="blueprint-local",
                )
            ],
        ),
    }
    return Page(page_number=1, template_id="turning_point_4panel", scene_header="OPENING", slots=slots)


def test_page_critic_passes_clean_composited_page(tmp_path: Path) -> None:
    p_img = _make_portrait_panel(tmp_path / "panel_a.png", (30, 40, 65), (235, 195, 175))
    page = _make_page_with_4_slots(tmp_path, img_a=p_img)
    out_png = tmp_path / "page_001.png"
    meta_out: dict[str, Any] = {}
    render_koma_page(page, out_png, comic_title="TEST", metadata_out=meta_out)

    proj = ProjectState(
        slug="critic-ok",
        title="TEST",
        cast={"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="short black hair")},
        pages=[page],
    )
    report = audit_composited_page(page, out_png, meta_out, project=proj, use_vlm=False)
    assert report.passed is True
    assert report.score >= 95
    assert report.mode == "deterministic_local"
    assert report.balloon_face_ok is True
    assert report.tail_starburst_bounds_ok is True
    assert report.reading_order_ok is True
    assert report.sfx_spelling_ok is True
    assert report.cross_panel_consistency_ok is True
    assert report.issues == []


def test_page_critic_detects_balloon_face_and_eye_collisions(tmp_path: Path) -> None:
    p_img = _make_portrait_panel(tmp_path / "panel_face.png", (30, 40, 65), (235, 195, 175))
    page = _make_page_with_4_slots(tmp_path, img_a=p_img)
    out_png = tmp_path / "page_001.png"
    Image.new("RGB", (1280, 1816), "#f4f5f8").save(out_png)

    # s1 bbox in turning_point_4panel is (32, 68, 628, 660) -> w=596, h=592
    # face norm [0.25, 0.25, 0.75, 0.75] -> canvas [181, 216, 479, 512]
    # eye norm [0.30, 0.35, 0.70, 0.45] -> canvas [210.8, 275.2, 449.2, 334.4]
    meta_out = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "detected_face_bboxes": [[0.25, 0.25, 0.75, 0.75]],
                "detected_eye_band_bboxes": [[0.30, 0.35, 0.70, 0.45]],
                "resolved_balloons": [
                    {
                        "speaker": "Hero",
                        "style": "speech",
                        "draw_tail": True,
                        "tail_target_canvas": [330.0, 480.0],
                        # Directly overlaps the eye band (> 0.02)
                        "canvas_bbox": [220.0, 270.0, 420.0, 350.0],
                    }
                ],
                "resolved_sfx": [],
            }
        ],
    }

    report = audit_composited_page(page, out_png, meta_out, use_vlm=False)
    assert report.balloon_face_ok is False
    assert report.passed is False
    assert any(iss.code == "balloon_face_collision" and iss.severity == "error" for iss in report.issues)

    # Minor harmless graze (< 0.02 eye, < 0.15 face) should NOT fail
    meta_safe = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "detected_face_bboxes": [[0.25, 0.25, 0.75, 0.75]],
                "detected_eye_band_bboxes": [[0.30, 0.35, 0.70, 0.45]],
                "resolved_balloons": [
                    {
                        "speaker": "Hero",
                        "style": "speech",
                        "draw_tail": True,
                        "tail_target_canvas": [330.0, 480.0],
                        "canvas_bbox": [40.0, 80.0, 190.0, 220.0],
                    }
                ],
                "resolved_sfx": [],
            }
        ],
    }
    safe_report = audit_composited_page(page, out_png, meta_safe, use_vlm=False)
    assert safe_report.balloon_face_ok is True


def test_page_critic_bounds_checks_interior_vs_cover(tmp_path: Path) -> None:
    p_img = _make_portrait_panel(tmp_path / "panel_b.png", (30, 40, 65), (235, 195, 175))
    page = _make_page_with_4_slots(tmp_path, img_a=p_img)
    out_png = tmp_path / "page_001.png"
    Image.new("RGB", (1280, 1816), "#f4f5f8").save(out_png)

    # Shout balloon right at s1 edge [32, 68, 628, 660]: 1.03x expansion pushes past x0=32 by > 2px
    meta_clipped = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "resolved_balloons": [
                    {
                        "speaker": "Hero",
                        "style": "shout",
                        "draw_tail": True,
                        "tail_target_canvas": [650.0, 300.0],  # Outside s1 x1=628
                        "canvas_bbox": [32.0, 100.0, 320.0, 220.0],  # 1.03x pushes left edge to 27.68 (< 30.0)
                    }
                ],
                "resolved_sfx": [],
            }
        ],
    }
    report = audit_composited_page(page, out_png, meta_clipped, use_vlm=False)
    assert report.tail_starburst_bounds_ok is False
    assert report.passed is False
    codes = {iss.code for iss in report.issues}
    assert "clipped_balloon_or_starburst" in codes
    assert "clipped_tail" in codes

    # Cover page skips reading_order_ok and slot-border clipping, while still checking trim [6,6,1274,1810]
    cover_page = Page(
        page_number=1,
        template_id="front_cover_hero",
        slots={
            "s1": Slot(slot_id="s1", panel_id="p1_s1"),
            "s2": Slot(slot_id="s2", panel_id="p1_s2"),
        },
    )
    meta_cover_ok = {
        "template_id": "front_cover_hero",
        "is_cover": True,
        "panel_lettering": [
            {
                "slot_id": "s2",  # s2 bbox is [868, 1236, 1220, 1668]
                "resolved_balloons": [
                    {
                        "speaker": "Hero",
                        "style": "speech",
                        "draw_tail": True,
                        "tail_target_canvas": [800.0, 1300.0],  # outside s2, inside page trim
                        "canvas_bbox": [900.0, 1500.0, 1100.0, 1600.0],
                    },
                    {
                        "speaker": "Hero",
                        "style": "speech",
                        "draw_tail": True,
                        "tail_target_canvas": [820.0, 1320.0],
                        # Inverted order compared to first balloon, should be skipped on cover
                        "canvas_bbox": [820.0, 1250.0, 1020.0, 1350.0],
                    },
                ],
                "resolved_sfx": [],
            }
        ],
    }
    cover_rep = audit_composited_page(cover_page, out_png, meta_cover_ok, use_vlm=False)
    assert cover_rep.reading_order_ok is True
    assert cover_rep.tail_starburst_bounds_ok is True
    assert cover_rep.passed is True


def test_page_critic_reading_order_ltr_and_rtl(tmp_path: Path) -> None:
    p_img = _make_portrait_panel(tmp_path / "panel_ro.png", (30, 40, 65), (235, 195, 175))
    page = _make_page_with_4_slots(tmp_path, img_a=p_img)
    out_png = tmp_path / "page_001.png"
    Image.new("RGB", (1280, 1816), "#f4f5f8").save(out_png)

    # Same row: first balloon on right, second on left -> invalid in LTR, valid in RTL
    meta_rtl_order = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "resolved_balloons": [
                    {"speaker": "A", "style": "speech", "draw_tail": False, "canvas_bbox": [400.0, 90.0, 560.0, 170.0]},
                    {"speaker": "B", "style": "speech", "draw_tail": False, "canvas_bbox": [80.0, 95.0, 240.0, 175.0]},
                ],
                "resolved_sfx": [],
            }
        ],
    }
    ltr_proj = ProjectState(slug="ltr-p", reading_direction="ltr", pages=[page])
    rtl_proj = ProjectState(slug="rtl-p", reading_direction="rtl", pages=[page])

    rep_ltr = audit_composited_page(page, out_png, meta_rtl_order, project=ltr_proj, use_vlm=False)
    assert rep_ltr.reading_order_ok is False
    assert any(iss.code == "reading_order_violation" for iss in rep_ltr.issues)

    rep_rtl = audit_composited_page(page, out_png, meta_rtl_order, project=rtl_proj, use_vlm=False)
    assert rep_rtl.reading_order_ok is True

    # Vertical inversion (> 24px higher than earlier balloon) fails in both LTR and RTL
    meta_vert_bad = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "resolved_balloons": [
                    {"speaker": "A", "style": "speech", "draw_tail": False, "canvas_bbox": [400.0, 220.0, 560.0, 300.0]},
                    {"speaker": "B", "style": "speech", "draw_tail": False, "canvas_bbox": [80.0, 90.0, 240.0, 170.0]},
                ],
                "resolved_sfx": [],
            }
        ],
    }
    rep_vert = audit_composited_page(page, out_png, meta_vert_bad, project=rtl_proj, use_vlm=False)
    assert rep_vert.reading_order_ok is False
    assert any(iss.code == "reading_order_violation" for iss in rep_vert.issues)


def test_page_critic_sfx_spelling_and_mood_blacklist(tmp_path: Path) -> None:
    p_img = _make_portrait_panel(tmp_path / "panel_sfx.png", (30, 40, 65), (235, 195, 175))
    page = _make_page_with_4_slots(tmp_path, img_a=p_img)
    page.slots["s1"].sfx = [SfxItem(text="WARMTH")]
    page.slots["s2"].sfx = [SfxItem(text="KRAKCK")]
    out_png = tmp_path / "page_001.png"
    meta_out: dict[str, Any] = {}
    render_koma_page(page, out_png, metadata_out=meta_out)

    rep = audit_composited_page(page, out_png, meta_out, use_vlm=False)
    assert rep.sfx_spelling_ok is False
    assert rep.passed is False
    sfx_issues = [iss for iss in rep.issues if iss.code == "awkward_or_misspelled_sfx"]
    assert len(sfx_issues) == 2
    by_slot = {iss.slot_id: iss for iss in sfx_issues}
    assert by_slot["s1"].details["blacklisted_mood"] is True
    assert by_slot["s2"].details["suggestion"] == "CRACK"


class _FakeSpreadWriter(WriterEngineAdapter):
    def __init__(self, reply_text: str | None = None, fail: bool = False) -> None:
        self._reply_text = reply_text
        self._fail = fail

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            models=["qwen3.5-vl-9b"],
            vlm_models=["qwen3.5-vl-9b"],
            loaded_models=["qwen3.5-vl-9b"],
        )

    def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        if self._fail:
            raise RuntimeError("VLM unreachable")
        return {"content": self._reply_text or "", "model": "qwen3.5-vl-9b"}


def test_page_critic_cross_panel_consistency_and_vlm_hybrid(tmp_path: Path) -> None:
    warm_img = _make_portrait_panel(tmp_path / "warm.png", (215, 95, 70), (245, 175, 130))
    cold_img = _make_portrait_panel(tmp_path / "cold.png", (15, 195, 220), (45, 210, 230))
    page = _make_page_with_4_slots(tmp_path, img_a=warm_img, img_b=cold_img)
    out_png = tmp_path / "page_001.png"
    meta_out: dict[str, Any] = {}
    render_koma_page(page, out_png, metadata_out=meta_out)

    # Same scene -> extreme luma/chroma divergence must fail cross_panel_consistency_ok
    proj_same_scene = ProjectState(
        slug="drift-same",
        cast={"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="black hair")},
        pages=[page],
    )
    rep_drift = audit_composited_page(page, out_png, meta_out, project=proj_same_scene, use_vlm=False)
    assert rep_drift.cross_panel_consistency_ok is False
    assert any(iss.code == "cross_panel_consistency_drift" for iss in rep_drift.issues)

    # Distinct lighting scenes -> allowed without false positive
    page.slots["s1"].location_id = "sunlit_plaza"
    page.slots["s2"].location_id = "neon_alley"
    proj_diff_scene = ProjectState(
        slug="drift-diff",
        cast={"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="black hair")},
        locations={
            "sunlit_plaza": LocationProfile(id="sunlit_plaza", name="Plaza", lighting_mood="warm noon sunlight"),
            "neon_alley": LocationProfile(id="neon_alley", name="Alley", lighting_mood="cold blue neon night"),
        },
        pages=[page],
    )
    rep_diff_scene = audit_composited_page(page, out_png, meta_out, project=proj_diff_scene, use_vlm=False)
    assert rep_diff_scene.cross_panel_consistency_ok is True

    # Online VLM spread critic integration + offline graceful fallback
    cfg_path = tmp_path / "studio.yaml"
    loc_path = tmp_path / "studio.local.yaml"
    cfg_mgr = ConfigManager(cfg_path, loc_path)
    eng = EngineConfig(
        id="npu-vlm",
        name="NPU VLM",
        role="writer",
        adapter="openai_compat",
        enabled=True,
        endpoint="http://127.0.0.1:18000",
        default_model="qwen3.5-vl-9b",
        extra={"vlm_models": ["qwen3.5-vl-9b"]},
    )
    cfg_mgr.upsert_engine(eng)

    reg_ok = EngineRegistry()
    reg_ok.register_writer_adapter(
        "openai_compat",
        _FakeSpreadWriter(
            reply_text='{"cross_panel_consistency_ok": false, "notes": "Jacket hue shifted on s2.", "issues": []}'
        ),
    )
    rep_vlm = audit_composited_page(
        page,
        out_png,
        meta_out,
        project=proj_diff_scene,
        config_manager=cfg_mgr,
        engine_registry=reg_ok,
        use_vlm=True,
    )
    assert rep_vlm.mode == "vlm_hybrid"
    assert rep_vlm.vlm_model == "qwen3.5-vl-9b"
    assert rep_vlm.cross_panel_consistency_ok is False

    reg_fail = EngineRegistry()
    reg_fail.register_writer_adapter("openai_compat", _FakeSpreadWriter(fail=True))
    rep_fallback = audit_composited_page(
        page,
        out_png,
        meta_out,
        project=proj_diff_scene,
        config_manager=cfg_mgr,
        engine_registry=reg_fail,
        use_vlm=True,
    )
    assert rep_fallback.mode == "deterministic_local"
    assert rep_fallback.cross_panel_consistency_ok is True


def test_page_critic_interior_safe_bounds_cross_gutter_and_neighbor_face_guard(
    tmp_path: Path,
) -> None:
    p_img = _make_portrait_panel(tmp_path / "panel_cg.png", (30, 40, 65), (235, 195, 175))
    page = _make_page_with_4_slots(tmp_path, img_a=p_img)
    out_png = tmp_path / "page_cg.png"
    Image.new("RGB", (1280, 1816), "#f4f5f8").save(out_png)

    # 1. Intentional cross_gutter balloon & SFX crossing slot border inside _INTERIOR_SAFE_BOUNDS
    #    (and tail_target_canvas just outside s1 near a recessed edge) must PASS cleanly.
    meta_cg_ok = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",  # bbox (32, 68, 628, 660)
                "detected_face_bboxes": [[0.20, 0.25, 0.45, 0.55]],
                "detected_eye_band_bboxes": [[0.22, 0.32, 0.43, 0.42]],
                "resolved_balloons": [
                    {
                        "speaker": "Hero",
                        "style": "speech",
                        "draw_tail": True,
                        "crossed_gutter": True,
                        "tail_target_canvas": [635.0, 220.0],
                        "canvas_bbox": [520.0, 82.0, 665.0, 170.0],
                    }
                ],
                "resolved_sfx": [
                    {
                        "text": "CRACK!",
                        "crossed_gutter": True,
                        "canvas_bbox": [540.0, 560.0, 660.0, 675.0],
                    }
                ],
            },
            {
                "slot_id": "s2",  # bbox (624, 68, 1248, 640) -> face far away on right side
                "detected_face_bboxes": [[0.65, 0.25, 0.90, 0.55]],
                "detected_eye_band_bboxes": [[0.67, 0.32, 0.88, 0.42]],
                "resolved_balloons": [],
                "resolved_sfx": [],
            },
        ],
    }
    rep_ok = audit_composited_page(page, out_png, meta_cg_ok, use_vlm=False)
    assert rep_ok.tail_starburst_bounds_ok is True
    assert rep_ok.balloon_face_ok is True
    assert rep_ok.passed is True

    # 2. Interior cross_gutter balloon & SFX clipping the y=0..55 folio header bar (y0=42 < 58) must FAIL
    meta_header_clip = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "resolved_balloons": [
                    {
                        "speaker": "Hero",
                        "style": "speech",
                        "draw_tail": False,
                        "crossed_gutter": True,
                        "canvas_bbox": [120.0, 42.0, 320.0, 120.0],
                    }
                ],
                "resolved_sfx": [
                    {
                        "text": "BOOM!",
                        "crossed_gutter": True,
                        "canvas_bbox": [400.0, 44.0, 520.0, 110.0],
                    }
                ],
            }
        ],
    }
    rep_hdr = audit_composited_page(page, out_png, meta_header_clip, use_vlm=False)
    assert rep_hdr.tail_starburst_bounds_ok is False
    assert sum(1 for iss in rep_hdr.issues if iss.code == "clipped_balloon_or_starburst") == 2

    # 3. Neighbor face/eye collision check when crossed_gutter=True
    #    s2 bbox (624, 68, 1248, 640): face at [0.05..0.30, 0.20..0.55] -> x=[655..811], eye y=[182..250]
    meta_neighbor_hit = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "resolved_balloons": [
                    {
                        "speaker": "Hero",
                        "style": "speech",
                        "draw_tail": False,
                        "crossed_gutter": True,
                        "canvas_bbox": [580.0, 165.0, 740.0, 260.0],
                    }
                ],
                "resolved_sfx": [],
            },
            {
                "slot_id": "s2",
                "detected_face_bboxes": [[0.05, 0.20, 0.30, 0.55]],
                "detected_eye_band_bboxes": [[0.08, 0.26, 0.27, 0.36]],
                "resolved_balloons": [],
                "resolved_sfx": [],
            },
        ],
    }
    rep_nb = audit_composited_page(page, out_png, meta_neighbor_hit, use_vlm=False)
    assert rep_nb.balloon_face_ok is False
    assert any(
        iss.code == "balloon_face_collision" and iss.details.get("crossed_gutter") is True
        for iss in rep_nb.issues
    )


def test_openrouter_probe_https_timeout_loaded_models_and_vlm_default_fallback(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import io
    import json
    import urllib.request

    from panelpress.adapters.writer import OpenRouterAdapter
    from panelpress.qa_service import _discover_vlm_candidates

    # 1. Verify OpenAICompatAdapter.probe uses 6.0s timeout on HTTPS and includes active in loaded_models
    recorded_timeouts: list[float] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: Any) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        recorded_timeouts.append(float(timeout))
        payload = {"data": [{"id": "aion-labs/aion-1.0"}, {"id": "google/gemini-2.5-flash"}]}
        return _FakeResp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-not-real")
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    or_eng = EngineConfig(
        id="openrouter-cloud",
        name="OpenRouter",
        role="writer",
        adapter="openrouter",
        enabled=True,
        endpoint="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_model="google/gemini-2.5-flash",
    )
    probe_res = OpenRouterAdapter().probe(or_eng)
    assert recorded_timeouts == [6.0]
    assert probe_res.online is True
    assert probe_res.active_model == "google/gemini-2.5-flash"
    assert "google/gemini-2.5-flash" in probe_res.loaded_models

    # 2. Verify _discover_vlm_candidates falls back to vision-capable default_model when probe.vlm_models is empty
    cfg_mgr = ConfigManager(tmp_path / "studio.yaml", tmp_path / "studio.local.yaml")
    cfg_mgr.upsert_engine(or_eng)
    text_only_eng = EngineConfig(
        id="text-only-or",
        name="Text Only",
        role="writer",
        adapter="openai_compat",
        enabled=True,
        endpoint="https://api.example.com/v1",
        default_model="meta-llama/llama-3.1-8b-instruct",
    )
    cfg_mgr.upsert_engine(text_only_eng)

    class _EmptyVlmProbeAdapter(WriterEngineAdapter):
        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=[],
                vlm_models=[],
                loaded_models=[],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            return {"content": "{}"}

    reg = EngineRegistry()
    reg.register_writer_adapter("openrouter", _EmptyVlmProbeAdapter())
    reg.register_writer_adapter("openai_compat", _EmptyVlmProbeAdapter())

    cands, _warn, status = _discover_vlm_candidates(cfg_mgr, reg)
    assert status == "ok"
    assert [(e.id, m) for e, m in cands] == [("openrouter-cloud", "google/gemini-2.5-flash")]

