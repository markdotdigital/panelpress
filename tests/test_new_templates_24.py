"""Geometry, compositing, RTL ordering, and PDF invariants across all 24 Koma-Wari templates."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from panelpress.audio_service import _ordered_template_slots
from panelpress.compositor import KOMA_TEMPLATES, PAGE_H, PAGE_W, export_project_pdf, render_koma_page
from panelpress.models import Balloon, Page, PanelRender, Slot
from panelpress.templates_meta import (
    TEMPLATE_ALIASES,
    recommend_template_for_beat,
    resolve_template_id,
)

NEW_TEMPLATES = (
    "full_bleed_splash_1panel",
    "manga_4koma_strip",
    "diagonal_shonen_clash_5panel",
    "cinematic_9panel_grid",
    "l_shape_anchor_4panel",
    "panorama_and_beats_5panel",
    "dual_parallel_split_6panel",
    "spotlight_center_5panel",
)


def _make_panel_img(path: Path, size: tuple[int, int] = (768, 768), rgb: tuple[int, int, int] = (60, 110, 170)) -> Path:
    im = Image.new("RGB", size, rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()
    return path


def test_all_24_templates_geometry_and_native_alignment() -> None:
    assert len(KOMA_TEMPLATES) == 30
    for tpl_id, meta in KOMA_TEMPLATES.items():
        slots = meta["slots"]
        assert len(slots) == meta["slot_count"] == len(meta["slot_ids"])
        seen_ids = set()
        for s in slots:
            sid = s["slot_id"]
            assert sid not in seen_ids
            seen_ids.add(sid)
            x0, y0, x1, y1 = s["bbox"]
            assert 0 <= x0 < x1 <= PAGE_W, f"{tpl_id}.{sid} x out of bounds"
            assert 0 <= y0 < y1 <= PAGE_H, f"{tpl_id}.{sid} y out of bounds"
            assert (x1 - x0) >= 200 and (y1 - y0) >= 200, f"{tpl_id}.{sid} too small"
            poly = s["polygon"]
            assert len(poly) >= 3
            for px, py in poly:
                assert 0 <= px <= PAGE_W and 0 <= py <= PAGE_H, f"{tpl_id}.{sid} poly out of bounds"
            nw, nh = s["native_size"]
            assert nw >= 512 and nh >= 512, f"{tpl_id}.{sid} native_size below 512px"
            assert nw % 64 == 0 and nh % 64 == 0, f"{tpl_id}.{sid} native_size not 64px aligned"
            if s.get("is_inset"):
                assert sid in meta["inset_slots"]

    # Every alias resolves to a valid canonical template
    for alias, target in TEMPLATE_ALIASES.items():
        assert resolve_template_id(alias) == target
        assert target in KOMA_TEMPLATES


def test_new_8_templates_render_color_bw_rtl_and_pdf(tmp_path: Path) -> None:
    panel_paths = [
        _make_panel_img(tmp_path / f"p_{i}.png", rgb=(30 + i * 20, 70 + i * 12, 130 + (i * 15) % 90))
        for i in range(9)
    ]
    pages: list[Page] = []
    for p_idx, tpl_id in enumerate(NEW_TEMPLATES, start=1):
        meta = KOMA_TEMPLATES[tpl_id]
        slots: dict[str, Slot] = {}
        for s_idx, sid in enumerate(meta["slot_ids"]):
            nw, nh = meta["slots"][s_idx]["native_size"]
            slots[sid] = Slot(
                slot_id=sid,
                panel_id=f"p{p_idx}_{sid}",
                renders=[
                    PanelRender(
                        render_id=f"r_{p_idx}_{sid}",
                        image_path=str(panel_paths[s_idx % len(panel_paths)]),
                        width=nw,
                        height=nh,
                        seed=100 + s_idx,
                        engine_id="blueprint-local",
                    )
                ],
                balloons=[Balloon(speaker="Hero", text="Watch this!", position="auto")] if s_idx == 0 else [],
            )
        page = Page(page_number=p_idx, template_id=tpl_id, scene_header=tpl_id.upper(), slots=slots)
        pages.append(page)

        for rmode in ("color", "bw_manga"):
            out_png = tmp_path / f"{tpl_id}_{rmode}.png"
            render_koma_page(page, out_png, render_mode=rmode, reading_direction="rtl" if rmode == "bw_manga" else "ltr")
            with Image.open(out_png) as im:
                assert im.size == (PAGE_W, PAGE_H)
                assert im.mode == "RGB"

        rtl_order = _ordered_template_slots(tpl_id, "rtl")
        assert len(rtl_order) == len(meta["slots"])
        assert {s["slot_id"] for s in rtl_order} == set(meta["slot_ids"])

    # Confirm RTL places s2 (top-right) before s1 (top-left) on dual_parallel_split_6panel & cinematic_9panel_grid
    assert [s["slot_id"] for s in _ordered_template_slots("dual_parallel_split_6panel", "rtl")[:2]] == ["s2", "s1"]
    assert [s["slot_id"] for s in _ordered_template_slots("cinematic_9panel_grid", "rtl")[:3]] == ["s3", "s2", "s1"]

    # Confirm 300 DPI Tankobon PDF export succeeds across all 8 new layouts
    out_pages = [tmp_path / f"{tpl_id}_color.png" for tpl_id in NEW_TEMPLATES]
    pdf_path = tmp_path / "new_templates.pdf"
    export_project_pdf(out_pages, pdf_path)
    assert pdf_path.is_file() and pdf_path.stat().st_size > 10_000


def test_recommend_template_matches_new_layouts() -> None:
    assert recommend_template_for_beat(scene_header="Tense 9-panel countdown") == "cinematic_9panel_grid"
    assert recommend_template_for_beat(scene_header="Comedic 4koma gag punchline") == "manga_4koma_strip"
    assert recommend_template_for_beat(scene_header="Parallel rival POV split timeline") == "dual_parallel_split_6panel"
    assert recommend_template_for_beat(scene_header="Diagonal clash explosion") == "diagonal_shonen_clash_5panel"
    assert recommend_template_for_beat(scene_header="Single splash full page reveal") == "full_bleed_splash_1panel"
    assert recommend_template_for_beat(scene_header="Spotlight centerpiece artifact") == "spotlight_center_5panel"
    assert recommend_template_for_beat(scene_header="Panorama horizon beats") == "panorama_and_beats_5panel"
    assert recommend_template_for_beat(scene_header="L-shape tall anchor cutaway") == "l_shape_anchor_4panel"
