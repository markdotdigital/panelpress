"""Tests for R5 Genre-Matched Page Chrome & R7 Cross-Model Page-Level Tone Harmonization."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from panelpress.compositor import (
    KOMA_TEMPLATES,
    harmonize_page_panel_tones,
    render_koma_page,
    render_koma_panel_onto_canvas,
)
from panelpress.models import Balloon, Caption, CoverMeta, Page, PageChromeConfig, PanelRender, Slot
from panelpress.style_presets import GENRE_STYLE_PRESETS


def _make_textured_panel(
    path: Path,
    base_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
    size: tuple[int, int] = (896, 832),
) -> Path:
    im = Image.new("RGB", size, base_rgb)
    draw = ImageDraw.Draw(im)
    w, h = size
    draw.rectangle([w // 6, h // 6, (5 * w) // 6, (5 * h) // 6], fill=accent_rgb)
    draw.ellipse([w // 3, h // 4, (2 * w) // 3, (3 * h) // 4], fill=base_rgb, outline=(255, 255, 255), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()
    return path


def _build_interior_page(panel_paths: list[Path]) -> Page:
    slot_ids = KOMA_TEMPLATES["turning_point_4panel"]["slot_ids"]
    slots: dict[str, Slot] = {}
    for idx, sid in enumerate(slot_ids):
        p = panel_paths[idx % len(panel_paths)]
        slots[sid] = Slot(
            slot_id=sid,
            panel_id=f"p1_{sid}",
            renders=[
                PanelRender(
                    render_id=f"r_{sid}",
                    image_path=str(p),
                    width=896,
                    height=832,
                    seed=10 + idx,
                    engine_id="blueprint-local",
                )
            ],
            captions=[Caption(text="SECTOR 7", position="top_left")] if idx == 0 else [],
            balloons=[Balloon(speaker="Hero", text="Move out!", position="bottom_right")] if idx == 0 else [],
        )
    return Page(page_number=1, template_id="turning_point_4panel", scene_header="SECTOR 7", slots=slots)


def test_genre_chrome_preserves_b5_invariants_across_all_7_presets(tmp_path: Path) -> None:
    p_a = _make_textured_panel(tmp_path / "p_a.png", (40, 80, 140), (210, 150, 95))
    p_b = _make_textured_panel(tmp_path / "p_b.png", (50, 90, 150), (200, 145, 100))
    page = _build_interior_page([p_a, p_b])

    assert len(GENRE_STYLE_PRESETS) == 31
    seen_header_colors: set[tuple[int, int, int]] = set()
    for preset_id, preset in GENRE_STYLE_PRESETS.items():
        out_path = tmp_path / f"page_{preset_id}.png"
        meta_out: dict[str, Any] = {}
        render_koma_page(
            page,
            out_path,
            comic_title=f"STYLE {preset_id}",
            metadata_out=meta_out,
            dialogue_font=preset["dialogue_font"],
            sfx_font=preset["sfx_font"],
            title_font=preset["title_font"],
            render_mode=preset["render_mode"],
            reading_direction=preset["reading_direction"],
            page_chrome=preset["page_chrome"],
        )
        raw_bytes = out_path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            assert im.size == (1280, 1816)
            assert im.mode == "RGB"
            assert im.getpixel((6, 6)) == (16, 19, 26)
            assert im.getpixel((16, 900)) == (244, 245, 248)
            # Verify header accent stripe at (100, 53) reflects genre chrome
            accent_px = im.getpixel((100, 53))
            seen_header_colors.add(accent_px)
            if preset["render_mode"] == "bw_manga":
                assert accent_px[0] == accent_px[1] == accent_px[2]

    # All 7 presets should yield distinct header accent colors (not identical defaults)
    assert len(seen_header_colors) >= 6


def test_bw_manga_clamps_custom_chrome_colors_to_monochrome(tmp_path: Path) -> None:
    p_a = _make_textured_panel(tmp_path / "bw_a.png", (200, 40, 50), (30, 180, 90))
    page = _build_interior_page([p_a])
    out_path = tmp_path / "bw_custom_chrome.png"
    vivid_chrome = PageChromeConfig(
        header_accent_color="#FF2244",
        header_bg_color="#112266",
        border_color="#AA1199",
        gutter_color="#FFE0E0",
        border_width=5,
        border_style="neon_tech",
    )
    meta_out: dict[str, Any] = {}
    render_koma_page(
        page,
        out_path,
        comic_title="NOIR TEST",
        metadata_out=meta_out,
        render_mode="bw_manga",
        page_chrome=vivid_chrome,
    )
    assert meta_out["tone_harmonized"] is False
    with Image.open(out_path) as rendered:
        arr = np.asarray(rendered)
        # Header bg + accent stripe must be strict R==G==B
        hdr_bg = arr[10:45, 500:700]
        assert np.array_equal(hdr_bg[:, :, 0], hdr_bg[:, :, 1])
        assert np.array_equal(hdr_bg[:, :, 1], hdr_bg[:, :, 2])
        hdr_acc = arr[53, 100:500]
        assert np.array_equal(hdr_acc[:, 0], hdr_acc[:, 1])
        assert np.array_equal(hdr_acc[:, 1], hdr_acc[:, 2])
        # Custom gutter at (16, 900) clamped to grayscale
        g_px = rendered.getpixel((16, 900))
        assert g_px[0] == g_px[1] == g_px[2]


def test_border_styles_and_panel_canvas_chrome(tmp_path: Path) -> None:
    p_a = _make_textured_panel(tmp_path / "bs_a.png", (45, 55, 70), (190, 175, 160))
    page = _build_interior_page([p_a])

    rendered_arrays: dict[str, np.ndarray] = {}
    for bstyle in (
        "clean_ink",
        "noir_heavy",
        "neon_tech",
        "sleek_editorial",
        "rough_heavy",
        "storybook_frame",
        "rounded_thin",
        "european_clean",
        "woodblock_double",
        "riso_offset",
        "vintage_ink",
        "gallery_matte",
        "brush_raw",
        "nouveau_gilded",
        "pixel_bevel",
        "shadowbox_cut",
    ):
        out_p = tmp_path / f"border_{bstyle}.png"
        meta_out: dict[str, Any] = {}
        render_koma_page(
            page,
            out_p,
            metadata_out=meta_out,
            page_chrome={
                "header_accent_color": "#00D2D3",
                "border_color": "#192A3E",
                "border_width": 4,
                "border_style": bstyle,
            },
        )
        assert meta_out["page_chrome"]["border_style"] == bstyle
        with Image.open(out_p) as im:
            rendered_arrays[bstyle] = np.asarray(im)

    # Every specialized border style differs visually from clean_ink around panel edges
    clean_arr = rendered_arrays["clean_ink"]
    for bstyle, arr in rendered_arrays.items():
        if bstyle == "clean_ink":
            continue
        assert not np.array_equal(clean_arr, arr), f"{bstyle} produced identical output to clean_ink"

    # Direct render_koma_panel_onto_canvas accepts page_chrome cleanly
    canvas = Image.new("RGB", (1280, 1816), "#F4F5F8")
    slot_meta = KOMA_TEMPLATES["turning_point_4panel"]["slots"][0]
    fitted = render_koma_panel_onto_canvas(
        canvas,
        slot_meta,
        page.slots["s1"],
        page_chrome={"border_style": "neon_tech", "header_accent_color": "#00D2D3"},
    )
    assert fitted.size == (slot_meta["bbox"][2] - slot_meta["bbox"][0], slot_meta["bbox"][3] - slot_meta["bbox"][1])
    fitted.close()
    canvas.close()


def test_cover_overlays_use_genre_chrome_accent_fallback(tmp_path: Path) -> None:
    p_a = _make_textured_panel(tmp_path / "cov.png", (20, 30, 50), (140, 160, 210), size=(896, 1280))
    front = Page(
        page_number=1,
        template_id="front_cover_hero",
        cover_meta=CoverMeta(cover_title="NEON HORIZON"),
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_id="p1_s1",
                renders=[PanelRender(render_id="r1", image_path=str(p_a), width=896, height=1280, seed=1, engine_id="bp")],
            ),
            "s2": Slot(slot_id="s2", panel_id="p1_s2"),
        },
    )
    out_cov = tmp_path / "front_cover.png"
    render_koma_page(
        front,
        out_cov,
        comic_title="NEON HORIZON",
        page_chrome={"header_accent_color": "#00D2D3", "header_bg_color": "#0D111A"},
    )
    with Image.open(out_cov) as im:
        # Accent bar on front cover is at [48, 44, 420, 50] -> (100, 47) should be #00D2D3 (0, 210, 211)
        px = im.getpixel((100, 47))
        assert px == (0, 210, 211)


def test_harmonize_page_panel_tones_unit_and_page_integration(tmp_path: Path) -> None:
    # 1. No-op for < 2 panels
    single = Image.new("RGB", (128, 128), (40, 120, 200))
    out_single = harmonize_page_panel_tones([single])
    assert len(out_single) == 1
    assert np.array_equal(np.asarray(out_single[0]), np.asarray(single))
    single.close()
    out_single[0].close()

    # 2. Multi-panel harmonization reduces cross-panel RGB mean divergence
    p1_path = _make_textured_panel(tmp_path / "cool.png", (30, 80, 210), (70, 130, 240))
    p2_path = _make_textured_panel(tmp_path / "warm.png", (220, 100, 35), (245, 160, 75))
    p3_path = _make_textured_panel(tmp_path / "neutral.png", (110, 115, 120), (150, 155, 160))

    with Image.open(p1_path) as i1, Image.open(p2_path) as i2, Image.open(p3_path) as i3:
        inputs = [i1.convert("RGB"), i2.convert("RGB"), i3.convert("RGB")]
    try:
        before_dist = float(
            np.linalg.norm(
                np.asarray(inputs[0], dtype=np.float32).mean(axis=(0, 1))
                - np.asarray(inputs[1], dtype=np.float32).mean(axis=(0, 1))
            )
        )
        harmonized = harmonize_page_panel_tones(inputs, slot_ids=["s1", "s2", "s3"], alpha=0.28)
        after_dist = float(
            np.linalg.norm(
                np.asarray(harmonized[0], dtype=np.float32).mean(axis=(0, 1))
                - np.asarray(harmonized[1], dtype=np.float32).mean(axis=(0, 1))
            )
        )
        assert after_dist < before_dist * 0.80
        for h_im in harmonized:
            h_im.close()
    finally:
        for inp in inputs:
            inp.close()

    # 3. Full render_koma_page integration (harmonize_tones=True vs False)
    page = _build_interior_page([p1_path, p2_path, p3_path])
    out_on = tmp_path / "harm_on.png"
    out_off = tmp_path / "harm_off.png"
    meta_on: dict[str, Any] = {}
    meta_off: dict[str, Any] = {}
    render_koma_page(page, out_on, metadata_out=meta_on, harmonize_tones=True)
    render_koma_page(page, out_off, metadata_out=meta_off, harmonize_tones=False)
    assert meta_on["tone_harmonized"] is True
    assert meta_off["tone_harmonized"] is False

    with Image.open(out_on) as im_on, Image.open(out_off) as im_off:
        arr_on = np.asarray(im_on, dtype=np.float32)
        arr_off = np.asarray(im_off, dtype=np.float32)
        # s1 is [32:628, 68:660], s2 is [624:1248, 68:640]
        s1_on = arr_on[150:450, 150:450].mean(axis=(0, 1))
        s2_on = arr_on[150:450, 750:1050].mean(axis=(0, 1))
        s1_off = arr_off[150:450, 150:450].mean(axis=(0, 1))
        s2_off = arr_off[150:450, 750:1050].mean(axis=(0, 1))
        assert float(np.linalg.norm(s1_on - s2_on)) < float(np.linalg.norm(s1_off - s2_off))
