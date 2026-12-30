"""Koma-Wari B5 Dynamic Portrait Page Compositor (1280x1816, 3-pass rendering + tankobon covers)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from panelpress.compositor.fonts import (
    get_comic_font,
    get_title_font,
    measure_text_width,
)
from panelpress.compositor.lettering import (
    normalize_panel_data,
    render_panel_lettering,
    sanitize_comic_text,
)
from panelpress.models import CoverMeta, Page, PageChromeConfig, Slot
from panelpress.project_store import resolve_safe_repo_path
from panelpress.templates_meta import (
    GUTTER_COLOR,
    HEADER_BG_COLOR,
    INK_BORDER_COLOR,
    KOMA_TEMPLATES,
    PAGE_H,
    PAGE_W,
    resolve_template_id,
)


def get_slot_spec(template_name: str, slot_index: int) -> dict[str, Any]:
    """Return the canonical slot geometry dict for a template name/alias and slot index."""
    canonical = resolve_template_id(template_name)
    slots = KOMA_TEMPLATES[canonical]["slots"]
    if slot_index < 0 or slot_index >= len(slots):
        raise IndexError(
            f"Slot index {slot_index} out of range for template {canonical}"
        )
    return slots[slot_index]


def expand_polygon(
    poly: list[tuple[int, int]] | list[list[int]],
    pad: int,
) -> list[tuple[int, int]]:
    """Expand a polygon outward from its centroid by `pad` pixels for floating inset mattes."""
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    out: list[tuple[int, int]] = []
    for x, y in poly:
        dx = x - cx
        dy = y - cy
        sx = pad if dx >= 0 else -pad
        sy = pad if dy >= 0 else -pad
        out.append((int(x + sx), int(y + sy)))
    return out


def compute_fit_crop_window(
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    crop_center: tuple[float, float] = (0.5, 0.35),
) -> tuple[float, float, float, float]:
    """
    Compute the visible normalized sub-rectangle `(u0, v0, u1, v1)` in `[0..1]`
    of `src_size` retained by `ImageOps.fit(..., dst_size, centering=crop_center)`.
    """
    iw, ih = max(1, int(src_size[0])), max(1, int(src_size[1]))
    bw, bh = max(1, int(dst_size[0])), max(1, int(dst_size[1]))
    src_ar = iw / float(ih)
    dst_ar = bw / float(bh)
    if abs(src_ar - dst_ar) <= 0.015:
        return (0.0, 0.0, 1.0, 1.0)
    cx = max(0.0, min(1.0, float(crop_center[0])))
    cy = max(0.0, min(1.0, float(crop_center[1])))
    if src_ar > dst_ar:
        vis_w = max(1e-4, min(1.0, dst_ar / src_ar))
        u0 = cx * (1.0 - vis_w)
        return (u0, 0.0, u0 + vis_w, 1.0)
    vis_h = max(1e-4, min(1.0, src_ar / dst_ar))
    v0 = cy * (1.0 - vis_h)
    return (0.0, v0, 1.0, v0 + vis_h)


def _remap_norm_rect_for_crop(
    rect: list[Any] | tuple[Any, ...] | None,
    crop_window: tuple[float, float, float, float],
) -> list[float] | None:
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
    except (TypeError, ValueError):
        return None
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 1.5:
        return list(rect)  # Pixel-space explicit rect; leave untouched
    u0, v0, u1, v1 = crop_window
    uw = max(1e-4, u1 - u0)
    vh = max(1e-4, v1 - v0)
    nx0 = max(0.0, min(1.0, (x0 - u0) / uw))
    ny0 = max(0.0, min(1.0, (y0 - v0) / vh))
    nx1 = max(0.0, min(1.0, (x1 - u0) / uw))
    ny1 = max(0.0, min(1.0, (y1 - v0) / vh))
    if (nx1 - nx0) < 0.03 or (ny1 - ny0) < 0.03:
        return None
    return [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)]


def remap_panel_faces_for_crop(
    panel_data: dict[str, Any] | Slot,
    crop_window: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Return normalized panel dict with face/eye bboxes mapped into the fitted slot viewport."""
    pdata = normalize_panel_data(panel_data)
    if crop_window == (0.0, 0.0, 1.0, 1.0):
        return pdata
    remapped = dict(pdata)
    if isinstance(pdata.get("face_bboxes"), list):
        mapped_list = [
            m
            for fb in pdata["face_bboxes"]
            if (m := _remap_norm_rect_for_crop(fb, crop_window)) is not None
        ]
        if mapped_list:
            remapped["face_bboxes"] = mapped_list
        else:
            remapped.pop("face_bboxes", None)
    if pdata.get("face_bbox") is not None:
        m_fb = _remap_norm_rect_for_crop(pdata["face_bbox"], crop_window)
        if m_fb is not None:
            remapped["face_bbox"] = m_fb
        else:
            remapped.pop("face_bbox", None)
    if isinstance(pdata.get("eye_band_bboxes"), list):
        mapped_eb = [
            m
            for eb in pdata["eye_band_bboxes"]
            if (m := _remap_norm_rect_for_crop(eb, crop_window)) is not None
        ]
        if mapped_eb:
            remapped["eye_band_bboxes"] = mapped_eb
        else:
            remapped.pop("eye_band_bboxes", None)
    if pdata.get("eye_band_bbox") is not None:
        m_eb = _remap_norm_rect_for_crop(pdata["eye_band_bbox"], crop_window)
        if m_eb is not None:
            remapped["eye_band_bbox"] = m_eb
        else:
            remapped.pop("eye_band_bbox", None)
    if isinstance(pdata.get("speaker_face_bboxes"), dict):
        mapped_spk: dict[str, list[float]] = {}
        for sk, srect in pdata["speaker_face_bboxes"].items():
            m_sr = _remap_norm_rect_for_crop(srect, crop_window)
            if m_sr is not None:
                mapped_spk[str(sk)] = m_sr
        if mapped_spk:
            remapped["speaker_face_bboxes"] = mapped_spk
        else:
            remapped.pop("speaker_face_bboxes", None)
    return remapped


def apply_bw_manga_panel_grade(rgb: Image.Image) -> Image.Image:
    """
    Convert a fitted RGB panel image into crisp B&W manga ink + deterministic 4x4 Bayer
    halftone screentone shading in midtones, returning RGB (R==G==B) for canonical print.
    """
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    if gray.size == 0:
        return rgb.convert("RGB")
    norm = gray / 255.0
    # Crisp ink S-curve: deepen shadows and brighten paper whites
    curved = np.clip((norm - 0.5) * 1.28 + 0.5, 0.0, 1.0)
    curved = curved * curved * (3.0 - 2.0 * curved)
    luma = curved * 255.0

    bayer4 = (
        np.array(
            [
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5],
            ],
            dtype=np.float32,
        )
        + 0.5
    ) / 16.0
    h, w = luma.shape
    tiled = np.tile(bayer4, ((h + 3) // 4, (w + 3) // 4))[:h, :w] * 255.0
    tone_dots = np.where(luma >= tiled, 245.0, 26.0)
    mid_mask = (luma >= 52.0) & (luma <= 216.0)
    graded = np.where(mid_mask, luma * 0.68 + tone_dots * 0.32, luma)
    u8 = np.clip(np.rint(graded), 0, 255).astype(np.uint8)
    rgb_arr = np.stack([u8, u8, u8], axis=2)
    return Image.fromarray(rgb_arr, mode="RGB")


def apply_style_print_finish(
    rgb: Image.Image,
    finish: str | None,
    *,
    seed_key: str = "",
) -> Image.Image:
    """
    Apply a deterministic print/paper/press post-processing finish to a fitted RGB panel.
    Preserves exact dimensions and RGB mode; `sumie_ink_wash` and `bw_screentone` preserve strict R==G==B.
    """
    mode = str(finish or "none").strip().lower()
    if mode in ("", "none", "auto"):
        return rgb.convert("RGB")
    if mode == "bw_screentone":
        return apply_bw_manga_panel_grade(rgb)

    src = rgb.convert("RGB")
    w, h = src.size
    if w < 4 or h < 4:
        return src

    seed_int = int(
        hashlib.sha256(f"{mode}:{w}x{h}:{seed_key}".encode()).hexdigest()[:8], 16
    )
    rng = np.random.default_rng(seed_int)
    arr = np.asarray(src, dtype=np.float32)

    if mode == "risograph_overprint":
        # Subtle 2px coral/teal misregistration (edge-clamped to avoid wraparound seams) + soy-ink grain
        r_shift = np.pad(arr[:, :, 0], ((1, 0), (2, 0)), mode="edge")[:-1, :-2]
        b_shift = np.pad(arr[:, :, 2], ((0, 1), (0, 1)), mode="edge")[1:, 1:]
        out = arr.copy()
        out[:, :, 0] = arr[:, :, 0] * 0.62 + r_shift * 0.38
        out[:, :, 2] = arr[:, :, 2] * 0.65 + b_shift * 0.35
        grain = rng.normal(0.0, 5.5, size=(h, w, 1)).astype(np.float32)
        out = out * np.array([1.02, 1.0, 0.97], dtype=np.float32) + grain
        # Soft paper-white floor & deep soy-navy ink shadows
        out = np.clip(out * 0.96 + 6.0, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "vintage_ben_day":
        # Angled 45-degree Ben-Day halftone dot screen in midtones + Silver Age newsprint warmth
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        period = 5.0
        u = (xx + yy) * (math.pi / period)
        v = (xx - yy) * (math.pi / period)
        dots = (np.sin(u) * np.sin(v)) * 0.5 + 0.5  # [0..1]
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mid_weight = np.clip(1.0 - np.abs(luma - 135.0) / 105.0, 0.0, 1.0)
        dot_mod = 1.0 + (dots - 0.5) * 0.16 * mid_weight
        out = arr * dot_mod[:, :, None]
        # Warm newsprint ink curve
        out = out * np.array([1.03, 1.005, 0.935], dtype=np.float32)
        grain = rng.normal(0.0, 2.5, size=(h, w, 1)).astype(np.float32)
        out = np.clip(out + grain, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "retro_ova_halation":
        # 1990s theatrical OVA cel halation bloom on highlights + warm optical film grain
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        hi_mask = np.clip((luma - 172.0) / 83.0, 0.0, 1.0)[:, :, None]
        hi_u8 = np.clip(np.rint(arr * hi_mask), 0, 255).astype(np.uint8)
        hi_img = Image.fromarray(hi_u8, mode="RGB")
        try:
            bloom_img = hi_img.filter(ImageFilter.GaussianBlur(radius=6))
            try:
                bloom = np.asarray(bloom_img, dtype=np.float32) * np.array(
                    [1.08, 0.94, 0.92], dtype=np.float32
                )
            finally:
                bloom_img.close()
        finally:
            hi_img.close()
        # Screen blend halation + subtle warm shadow lift + 35mm grain
        a_norm = arr / 255.0
        b_norm = np.clip(bloom / 255.0, 0.0, 1.0) * 0.28
        screened = (1.0 - (1.0 - a_norm) * (1.0 - b_norm)) * 255.0
        grain = rng.normal(0.0, 3.2, size=(h, w, 1)).astype(np.float32)
        out = np.clip(screened * 0.985 + 3.0 + grain, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "ukiyoe_washi":
        # Organic directional mulberry washi paper fibers + mineral pigment tone balance
        coarse_h = max(2, h // 4)
        coarse_w = max(2, w // 4)
        h_fibers = rng.normal(0.0, 1.0, size=(coarse_h, max(2, coarse_w // 4))).astype(np.float32)
        v_fibers = rng.normal(0.0, 1.0, size=(max(2, coarse_h // 4), coarse_w)).astype(np.float32)
        hf_img = Image.fromarray(
            np.clip(h_fibers * 36.0 + 128.0, 0, 255).astype(np.uint8), mode="L"
        ).resize((w, h), Image.Resampling.BILINEAR)
        vf_img = Image.fromarray(
            np.clip(v_fibers * 36.0 + 128.0, 0, 255).astype(np.uint8), mode="L"
        ).resize((w, h), Image.Resampling.BILINEAR)
        try:
            fiber_field = (
                (np.asarray(hf_img, dtype=np.float32) - 128.0) * 0.65
                + (np.asarray(vf_img, dtype=np.float32) - 128.0) * 0.35
            ) / 128.0
        finally:
            hf_img.close()
            vf_img.close()
        fine = rng.normal(0.0, 2.0, size=(h, w)).astype(np.float32)
        paper_mult = (1.0 + fiber_field * 0.055)[:, :, None]
        out = arr * paper_mult * np.array([1.018, 1.004, 0.96], dtype=np.float32) + fine[:, :, None]
        out = np.clip(out, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "sumie_ink_wash":
        # Monochrome wet-brush sumi-e ink curve + organic washi fiber paper tooth (strict R==G==B)
        gray = np.asarray(src.convert("L"), dtype=np.float32)
        norm = gray / 255.0
        # Expressive sumi ink S-curve with airy paper highlights and rich wet-ink blacks
        curved = np.clip((norm - 0.48) * 1.32 + 0.50, 0.0, 1.0)
        curved = curved * curved * (3.0 - 2.0 * curved)
        coarse_h = max(2, h // 4)
        coarse_w = max(2, w // 12)
        fibers = rng.normal(0.0, 1.0, size=(coarse_h, coarse_w)).astype(np.float32)
        f_img = Image.fromarray(
            np.clip(fibers * 38.0 + 128.0, 0, 255).astype(np.uint8), mode="L"
        ).resize((w, h), Image.Resampling.BILINEAR)
        try:
            f_arr = (np.asarray(f_img, dtype=np.float32) - 128.0) / 128.0
        finally:
            f_img.close()
        fine = rng.normal(0.0, 2.8, size=(h, w)).astype(np.float32)
        washed = curved * 255.0 * (1.0 + f_arr * 0.065) + fine
        u8 = np.clip(np.rint(washed), 0, 255).astype(np.uint8)
        return Image.fromarray(np.stack([u8, u8, u8], axis=2), mode="RGB")

    if mode == "gouache_canvas":
        # Subtle cold-press canvas tooth + velvety matte highlight compression
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        weave = (np.sin(xx * 1.55) * 0.5 + np.sin(yy * 1.55) * 0.5) * 2.8
        tooth = rng.normal(0.0, 2.4, size=(h, w)).astype(np.float32) + weave
        out = arr + tooth[:, :, None]
        # Velvety matte rolloff above 232 so highlights feel like opaque gouache pigment
        out = np.where(out > 232.0, 232.0 + (out - 232.0) * 0.55, out)
        out = np.clip(out, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "pixel_crisp":
        # Crisp 16-bit quantized color luster & micro-contrast without smearing pixel boundaries
        quant = np.rint(arr / 10.0) * 10.0
        out = arr * 0.55 + quant * 0.45
        out = np.clip((out - 127.5) * 1.06 + 127.5, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "cathedral_glow":
        # Backlit stained-glass jewel vibrancy + rich dark lead shadow depth + luminous highlight bloom
        luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[:, :, None]
        sat = luma + (arr - luma) * 1.24
        # Slight jewel-glass S-curve & warm backlit highlight glow
        hi_mask = np.clip((luma - 160.0) / 95.0, 0.0, 1.0)
        hi_u8 = np.clip(np.rint(sat * hi_mask), 0, 255).astype(np.uint8)
        hi_img = Image.fromarray(hi_u8, mode="RGB")
        try:
            bloom_img = hi_img.filter(ImageFilter.GaussianBlur(radius=5))
            try:
                bloom = np.asarray(bloom_img, dtype=np.float32) * np.array(
                    [1.06, 0.99, 1.04], dtype=np.float32
                )
            finally:
                bloom_img.close()
        finally:
            hi_img.close()
        a_norm = np.clip(sat / 255.0, 0.0, 1.0)
        b_norm = np.clip(bloom / 255.0, 0.0, 1.0) * 0.26
        screened = (1.0 - (1.0 - a_norm) * (1.0 - b_norm)) * 255.0
        # Subtle rippled glass texture
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ripple = (np.sin(xx * 0.22 + yy * 0.07) * np.cos(yy * 0.19)) * 3.0
        out = np.clip((screened - 124.0) * 1.07 + 124.0 + ripple[:, :, None], 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "cyanotype_print":
        # Prussian-blue photographic cyanotype blueprint tone mapping + fine drafting grid grain
        gray = np.asarray(src.convert("L"), dtype=np.float32) / 255.0
        # Invert-friendly contrast curve keeping bright highlights crisp cyan-white and shadows deep Prussian navy
        curved = np.clip((gray - 0.45) * 1.28 + 0.50, 0.0, 1.0)
        dark_rgb = np.array([11.0, 34.0, 74.0], dtype=np.float32)
        mid_rgb = np.array([28.0, 96.0, 168.0], dtype=np.float32)
        hi_rgb = np.array([232.0, 247.0, 255.0], dtype=np.float32)
        low_t = np.clip(curved * 2.0, 0.0, 1.0)[:, :, None]
        hi_t = np.clip((curved - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
        mapped = np.where(
            curved[:, :, None] < 0.5,
            dark_rgb + (mid_rgb - dark_rgb) * low_t,
            mid_rgb + (hi_rgb - mid_rgb) * hi_t,
        )
        grain = rng.normal(0.0, 2.4, size=(h, w, 1)).astype(np.float32)
        out = np.clip(mapped + grain, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "woodcut_relief":
        # High-contrast carved linocut relief ink on warm cream rag paper with fine horizontal gouge grain
        gray = np.asarray(src.convert("L"), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gouge = np.sin(yy * 0.95 + np.sin(xx * 0.05) * 2.2) * 14.0
        pushed = np.clip((gray + gouge - 126.0) * 1.65 + 126.0, 0.0, 255.0) / 255.0
        ink_rgb = np.array([20.0, 17.0, 15.0], dtype=np.float32)
        paper_rgb = np.array([242.0, 232.0, 214.0], dtype=np.float32)
        fiber = rng.normal(0.0, 2.6, size=(h, w, 1)).astype(np.float32)
        out = np.clip(ink_rgb + (paper_rgb - ink_rgb) * pushed[:, :, None] + fiber, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "miniature_tiltshift":
        # Warm stop-motion miniature tilt-shift shallow-DOF + soft matte plasticine highlight rolloff
        blurred_im = src.filter(ImageFilter.GaussianBlur(radius=3.2))
        try:
            blur_arr = np.asarray(blurred_im, dtype=np.float32)
        finally:
            blurred_im.close()
        yy_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        # Keep center focus band (0.28..0.72) sharp, gently soften extreme top/bottom foreground planes
        blur_weight = np.clip((np.abs(yy_norm - 0.50) - 0.22) / 0.28, 0.0, 1.0) ** 1.5 * 0.65
        blended = arr * (1.0 - blur_weight[:, :, None]) + blur_arr * blur_weight[:, :, None]
        # Warm tungsten studio tint + gentle saturation lift + matte specular shoulder
        luma = (0.299 * blended[:, :, 0] + 0.587 * blended[:, :, 1] + 0.114 * blended[:, :, 2])[:, :, None]
        warm = luma + (blended - luma) * 1.12
        warm = warm * np.array([1.03, 1.00, 0.96], dtype=np.float32)
        warm = np.where(warm > 234.0, 234.0 + (warm - 234.0) * 0.50, warm)
        out = np.clip(warm, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "gold_foil_emboss":
        # 1920s Art Deco lacquered shadow depth + gilded champagne-gold highlight luster + fine cotton tooth
        luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[:, :, None]
        # Deepen obsidian blacks while adding warm metallic sheen to bright gold/champagne speculars
        contrasted = np.clip((arr - 122.0) * 1.12 + 120.0, 0.0, 255.0)
        gold_mask = np.clip((luma - 155.0) / 100.0, 0.0, 1.0)
        gold_tint = np.array([1.07, 1.02, 0.88], dtype=np.float32)
        gilded = contrasted * (1.0 - gold_mask * 0.45) + (contrasted * gold_tint) * (gold_mask * 0.45)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sheen = (np.sin((xx + yy) * 0.035) * 4.5) * gold_mask[:, :, 0]
        grain = rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
        out = np.clip(gilded + sheen[:, :, None] + grain, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "charcoal_vellum":
        # Raw compressed charcoal & white chalk tonal grade on warm tan laid vellum paper
        gray = np.asarray(src.convert("L"), dtype=np.float32) / 255.0
        curved = np.clip((gray - 0.48) * 1.38 + 0.50, 0.0, 1.0)
        charcoal_rgb = np.array([26.0, 23.0, 21.0], dtype=np.float32)
        vellum_rgb = np.array([224.0, 212.0, 190.0], dtype=np.float32)
        chalk_rgb = np.array([248.0, 244.0, 236.0], dtype=np.float32)
        low_t = np.clip(curved / 0.72, 0.0, 1.0)[:, :, None]
        hi_t = np.clip((curved - 0.72) / 0.28, 0.0, 1.0)[:, :, None]
        mapped = np.where(
            curved[:, :, None] < 0.72,
            charcoal_rgb + (vellum_rgb - charcoal_rgb) * low_t,
            vellum_rgb + (chalk_rgb - vellum_rgb) * hi_t,
        )
        # Subtle laid paper tooth (fine horizontal laid lines + fibrous grain)
        yy = np.arange(h, dtype=np.float32)[:, None]
        laid = np.sin(yy * 1.35) * 2.2
        tooth = rng.normal(0.0, 3.6, size=(h, w, 1)).astype(np.float32)
        out = np.clip(mapped + laid[:, :, None] + tooth, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "vhs_chromatic_bloom":
        # Subtle RGB chromatic lens dispersion + magenta/cyan highlight bloom + fine VHS scanlines
        r_ch = np.pad(arr[:, :, 0], ((0, 0), (2, 0)), mode="edge")[:, :-2]
        b_ch = np.pad(arr[:, :, 2], ((0, 0), (0, 2)), mode="edge")[:, 2:]
        chroma = arr.copy()
        chroma[:, :, 0] = arr[:, :, 0] * 0.72 + r_ch * 0.28
        chroma[:, :, 2] = arr[:, :, 2] * 0.72 + b_ch * 0.28
        luma = (0.299 * chroma[:, :, 0] + 0.587 * chroma[:, :, 1] + 0.114 * chroma[:, :, 2])[:, :, None]
        hi_u8 = np.clip(np.rint(chroma * np.clip((luma - 158.0) / 97.0, 0.0, 1.0)), 0, 255).astype(np.uint8)
        hi_img = Image.fromarray(hi_u8, mode="RGB")
        try:
            bloom_img = hi_img.filter(ImageFilter.GaussianBlur(radius=6))
            try:
                bloom = np.asarray(bloom_img, dtype=np.float32) * np.array([1.10, 0.90, 1.12], dtype=np.float32)
            finally:
                bloom_img.close()
        finally:
            hi_img.close()
        screened = (1.0 - (1.0 - chroma / 255.0) * (1.0 - np.clip(bloom / 255.0, 0.0, 1.0) * 0.28)) * 255.0
        yy = np.arange(h, dtype=np.float32)[:, None]
        scanline = (1.0 - 0.045 * ((yy % 3.0) == 0.0).astype(np.float32))[:, :, None]
        out = np.clip(screened * scanline, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    if mode == "gilded_parchment":
        # Aged cream calfskin vellum fiber tooth + warm iron-gall ink shadows + gilt-gold highlight sheen
        luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[:, :, None]
        warm = arr * np.array([1.03, 1.005, 0.925], dtype=np.float32)
        gold_mask = np.clip((luma - 175.0) / 80.0, 0.0, 1.0)
        gilt = warm * (1.0 - gold_mask * 0.35) + (warm * np.array([1.06, 1.01, 0.85], dtype=np.float32)) * (gold_mask * 0.35)
        coarse_h = max(2, h // 6)
        coarse_w = max(2, w // 6)
        mottle = rng.normal(0.0, 1.0, size=(coarse_h, coarse_w)).astype(np.float32)
        m_img = Image.fromarray(np.clip(mottle * 28.0 + 128.0, 0, 255).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        try:
            vellum_field = (np.asarray(m_img, dtype=np.float32) - 128.0) / 128.0
        finally:
            m_img.close()
        grain = rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
        out = np.clip(gilt * (1.0 + vellum_field[:, :, None] * 0.045) + grain, 0.0, 255.0)
        return Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")

    return src


def _clamp_hex_grayscale(hex_color: str, fallback: str = "#141414") -> str:
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return fallback
    lum = max(0, min(255, int(round(0.299 * r + 0.587 * g + 0.114 * b))))
    return f"#{lum:02X}{lum:02X}{lum:02X}"


_BORDER_STYLE_AUTO_FINISH: dict[str, str] = {
    "riso_offset": "risograph_overprint",
    "vintage_ink": "vintage_ben_day",
    "woodblock_double": "ukiyoe_washi",
    "european_clean": "ukiyoe_washi",
    "nouveau_gilded": "ukiyoe_washi",
    "pixel_bevel": "pixel_crisp",
    "gallery_matte": "gouache_canvas",
    "shadowbox_cut": "gouache_canvas",
    "brush_raw": "sumie_ink_wash",
    "stained_glass_lead": "cathedral_glow",
    "cyanotype_grid": "cyanotype_print",
    "woodcut_carved": "woodcut_relief",
    "clay_diorama": "miniature_tiltshift",
    "art_deco_gilded": "gold_foil_emboss",
    "charcoal_deckle": "charcoal_vellum",
    "vaporwave_chrome": "vhs_chromatic_bloom",
    "codex_filigree": "gilded_parchment",
}


def _resolve_effective_print_finish(
    chrome: dict[str, Any],
    *,
    render_mode: str = "color",
) -> str:
    raw = str(chrome.get("print_finish") or "none").strip().lower()
    is_bw = str(render_mode or "color").strip().lower() == "bw_manga"
    if raw == "auto":
        if is_bw:
            bstyle = str(chrome.get("border_style") or "").strip().lower()
            return "sumie_ink_wash" if bstyle == "brush_raw" else "bw_screentone"
        bstyle = str(chrome.get("border_style") or "").strip().lower()
        return _BORDER_STYLE_AUTO_FINISH.get(bstyle, "none")
    if is_bw:
        return "sumie_ink_wash" if raw == "sumie_ink_wash" else "bw_screentone"
    return raw


def _normalize_page_chrome(
    page_chrome: PageChromeConfig | dict[str, Any] | None,
    *,
    render_mode: str = "color",
) -> dict[str, Any]:
    """Normalize PageChromeConfig and enforce strict monochrome clamping in `bw_manga` mode."""
    if isinstance(page_chrome, PageChromeConfig):
        cfg = page_chrome.model_dump(mode="python")
    elif isinstance(page_chrome, dict):
        cfg = PageChromeConfig.model_validate(page_chrome).model_dump(mode="python")
    else:
        cfg = PageChromeConfig().model_dump(mode="python")

    is_bw = str(render_mode or "color").strip().lower() == "bw_manga"
    if is_bw:
        bg = str(cfg.get("header_bg_color") or "#10131A").upper()
        acc = str(cfg.get("header_accent_color") or "#E5484D").upper()
        cfg["header_bg_color"] = "#141414" if bg == "#10131A" else _clamp_hex_grayscale(bg, "#141414")
        cfg["header_accent_color"] = "#E6E6E6" if acc == "#E5484D" else _clamp_hex_grayscale(acc, "#E6E6E6")
        cfg["border_color"] = _clamp_hex_grayscale(str(cfg.get("border_color") or "#10131A"), "#121212")
        raw_gutter = str(cfg.get("gutter_color") or GUTTER_COLOR).upper()
        # Preserve canonical #F4F5F8 default gutter for B5 geometry invariants unless customized
        cfg["gutter_color"] = (
            GUTTER_COLOR
            if raw_gutter == GUTTER_COLOR.upper()
            else _clamp_hex_grayscale(raw_gutter, "#F5F5F5")
        )
    else:
        raw_gutter = str(cfg.get("gutter_color") or GUTTER_COLOR)
        cfg["gutter_color"] = GUTTER_COLOR if raw_gutter.upper() == GUTTER_COLOR.upper() else raw_gutter
    cfg["print_finish"] = _resolve_effective_print_finish(cfg, render_mode=render_mode)
    return cfg


def harmonize_page_panel_tones(
    panels: list[Image.Image],
    *,
    slot_ids: list[str] | None = None,
    alpha: float = 0.28,
) -> list[Image.Image]:
    """
    Gently harmonize color/luminance across rendered panels on the same page toward a shared
    page-level anchor (median RGB mean/std weighted toward anchor slot `s1`).
    """
    if len(panels) < 2 or alpha <= 0.0:
        return [im.convert("RGB") for im in panels]

    eff_alpha = max(0.0, min(1.0, float(alpha)))
    arrays = [np.asarray(im.convert("RGB"), dtype=np.float32) for im in panels]
    means = np.stack([arr.mean(axis=(0, 1)) for arr in arrays], axis=0)
    stds = np.stack([arr.std(axis=(0, 1)) for arr in arrays], axis=0)

    med_mean = np.median(means, axis=0)
    med_std = np.median(stds, axis=0)
    if slot_ids and "s1" in slot_ids:
        s1_idx = slot_ids.index("s1")
        target_mean = 0.65 * med_mean + 0.35 * means[s1_idx]
        target_std = 0.65 * med_std + 0.35 * stds[s1_idx]
    else:
        target_mean = med_mean
        target_std = med_std

    out: list[Image.Image] = []
    for arr, p_mean, p_std in zip(arrays, means, stds, strict=False):
        non_flat = p_std >= 4.0
        raw_scale = np.where(
            non_flat,
            1.0 + eff_alpha * ((np.maximum(target_std, 4.0) / np.maximum(p_std, 12.0)) - 1.0),
            1.0,
        )
        scale = np.clip(raw_scale, 0.75, 1.35)
        shifted = (arr - p_mean) * scale + p_mean + eff_alpha * (target_mean - p_mean)
        u8 = np.clip(np.rint(shifted), 0, 255).astype(np.uint8)
        out.append(Image.fromarray(u8, mode="RGB"))
    return out


def _draw_panel_border_chrome(
    draw: ImageDraw.ImageDraw,
    poly: list[tuple[int, int]],
    chrome: dict[str, Any],
) -> None:
    bcolor = str(chrome.get("border_color") or INK_BORDER_COLOR)
    bwidth = max(1, min(12, int(chrome.get("border_width") or 4)))
    bstyle = str(chrome.get("border_style") or "clean_ink")
    accent = str(chrome.get("header_accent_color") or "#E5484D")

    if bstyle == "noir_heavy":
        draw.polygon(poly, outline=bcolor, width=max(5, bwidth))
        inner = expand_polygon(poly, -4)
        draw.polygon(inner, outline=accent, width=1)
    elif bstyle == "neon_tech":
        draw.polygon(poly, outline=bcolor, width=bwidth)
        inner = expand_polygon(poly, -2)
        n = len(inner)
        for i in range(n):
            p_cur = inner[i]
            p_prev = inner[(i - 1) % n]
            p_next = inner[(i + 1) % n]
            for nb in (p_prev, p_next):
                dx = nb[0] - p_cur[0]
                dy = nb[1] - p_cur[1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist > 4.0:
                    step = min(18.0, dist * 0.22)
                    draw.line(
                        [p_cur, (int(p_cur[0] + dx / dist * step), int(p_cur[1] + dy / dist * step))],
                        fill=accent,
                        width=2,
                    )
    elif bstyle == "sleek_editorial":
        draw.polygon(poly, outline=bcolor, width=bwidth)
        if len(poly) >= 2:
            draw.line([poly[0], poly[1]], fill=accent, width=max(2, bwidth // 2))
    elif bstyle == "rough_heavy":
        draw.polygon(poly, outline=bcolor, width=max(6, bwidth))
        draw.polygon(expand_polygon(poly, -3), outline=bcolor, width=2)
    elif bstyle == "storybook_frame":
        draw.polygon(poly, outline=bcolor, width=bwidth)
        draw.polygon(expand_polygon(poly, -5), outline=accent, width=2)
    elif bstyle == "rounded_thin":
        draw.polygon(poly, outline=bcolor, width=min(3, bwidth))
        inner = expand_polygon(poly, -3)
        n = len(inner)
        for i in range(n):
            p_cur = inner[i]
            p_next = inner[(i + 1) % n]
            dx = p_next[0] - p_cur[0]
            dy = p_next[1] - p_cur[1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > 6.0:
                step = min(12.0, dist * 0.16)
                draw.line(
                    [p_cur, (int(p_cur[0] + dx / dist * step), int(p_cur[1] + dy / dist * step))],
                    fill=accent,
                    width=1,
                )
    elif bstyle == "european_clean":
        # Crisp Franco-Belgian Ligne Claire uniform hairline frame with delicate matte gap
        draw.polygon(poly, outline=bcolor, width=2)
        inner = expand_polygon(poly, -4)
        draw.polygon(inner, outline=bcolor, width=1)
    elif bstyle == "woodblock_double":
        # Traditional Ukiyo-e double-ruled ink border with subtle vermilion/accent corner seals
        draw.polygon(poly, outline=bcolor, width=max(4, bwidth))
        inner = expand_polygon(poly, -6)
        draw.polygon(inner, outline=accent, width=2)
        for px, py in expand_polygon(poly, -3):
            draw.rectangle([px - 3, py - 3, px + 3, py + 3], fill=accent)
    elif bstyle == "riso_offset":
        # Risograph misregistered dual-ink offset border
        shifted = [(px + 3, py + 3) for px, py in poly]
        draw.polygon(shifted, outline=accent, width=max(2, bwidth - 1))
        draw.polygon(poly, outline=bcolor, width=max(2, bwidth - 1))
    elif bstyle == "vintage_ink":
        # Silver-Age / pulp print frame with outer heavy rule + offset corner ticks
        draw.polygon(poly, outline=bcolor, width=max(4, bwidth))
        inner = expand_polygon(poly, -4)
        draw.polygon(inner, outline=accent, width=1)
        mid = expand_polygon(poly, 2)
        n = len(mid)
        for i in range(n):
            p0 = mid[i]
            p1 = mid[(i + 1) % n]
            mx, my = (p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2
            draw.ellipse([mx - 2, my - 2, mx + 2, my + 2], fill=bcolor)
    elif bstyle == "gallery_matte":
        # Museum / gouache gallery frame with clean inner reveal rule
        draw.polygon(expand_polygon(poly, 2), outline=accent, width=2)
        draw.polygon(poly, outline=bcolor, width=max(3, bwidth))
        draw.polygon(expand_polygon(poly, -6), outline=bcolor, width=1)
    elif bstyle == "brush_raw":
        # Expressive sumi-e hand-brushed double stroke with subtle tapered ink breaks
        draw.polygon(poly, outline=bcolor, width=max(5, bwidth + 1))
        n = len(poly)
        for i in range(n):
            p0 = poly[i]
            p1 = poly[(i + 1) % n]
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            off_x = -2 if (i % 2 == 0) else 2
            off_y = 2 if (i % 2 == 0) else -2
            draw.line(
                [
                    (int(p0[0] + dx * 0.08 + off_x), int(p0[1] + dy * 0.08 + off_y)),
                    (int(p0[0] + dx * 0.92 + off_x), int(p0[1] + dy * 0.92 + off_y)),
                ],
                fill=bcolor,
                width=2,
            )
    elif bstyle == "nouveau_gilded":
        # Alphonse Mucha Art Nouveau double gilded frame with botanical corner medallions
        draw.polygon(poly, outline=bcolor, width=max(4, bwidth))
        inner = expand_polygon(poly, -5)
        draw.polygon(inner, outline=accent, width=2)
        inner2 = expand_polygon(poly, -9)
        draw.polygon(inner2, outline=bcolor, width=1)
        for px, py in expand_polygon(poly, -4):
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=accent, outline=bcolor, width=1)
    elif bstyle == "pixel_bevel":
        # 16-bit retro RPG stepped double-bevel frame with bright corner pixel studs
        draw.polygon(poly, outline=bcolor, width=max(4, bwidth))
        inner = expand_polygon(poly, -4)
        draw.polygon(inner, outline=accent, width=2)
        for px, py in expand_polygon(poly, -2):
            draw.rectangle([px - 4, py - 4, px + 4, py + 4], fill=accent)
            draw.rectangle([px - 2, py - 2, px + 2, py + 2], fill=bcolor)
    elif bstyle == "shadowbox_cut":
        # Recessed layered papercut shadowbox frame with interior drop-depth reveal
        draw.polygon(expand_polygon(poly, 2), outline=bcolor, width=max(3, bwidth))
        draw.polygon(poly, outline=accent, width=2)
        inner = expand_polygon(poly, -5)
        draw.polygon(inner, outline=bcolor, width=2)
    elif bstyle == "stained_glass_lead":
        # Heavy cathedral lead came border with stained jewel inner rule & diamond corner clasps
        draw.polygon(poly, outline=bcolor, width=max(6, bwidth + 2))
        inner = expand_polygon(poly, -5)
        draw.polygon(inner, outline=accent, width=2)
        draw.polygon(expand_polygon(poly, -8), outline=bcolor, width=2)
        for px, py in expand_polygon(poly, -3):
            diamond = [(px, py - 6), (px + 6, py), (px, py + 6), (px - 6, py)]
            draw.polygon(diamond, fill=accent, outline=bcolor, width=1)
    elif bstyle == "cyanotype_grid":
        # Technical blueprint drafting frame with crisp corner registration crosshairs
        draw.polygon(poly, outline=bcolor, width=max(2, min(4, bwidth)))
        inner = expand_polygon(poly, -4)
        draw.polygon(inner, outline=accent, width=1)
        for px, py in expand_polygon(poly, 2):
            draw.line([(px - 7, py), (px + 7, py)], fill=accent, width=1)
            draw.line([(px, py - 7), (px, py + 7)], fill=accent, width=1)
    elif bstyle == "woodcut_carved":
        # Raw expressionist hand-carved relief block border with jagged gouge offsets
        draw.polygon(poly, outline=bcolor, width=max(5, bwidth + 2))
        draw.polygon(expand_polygon(poly, -4), outline=accent, width=1)
        draw.polygon([(x + 2, y - 2) for x, y in poly], outline=bcolor, width=2)
        for px, py in expand_polygon(poly, -2):
            draw.polygon([(px - 6, py - 2), (px + 6, py + 2), (px + 2, py + 6), (px - 2, py - 6)], fill=bcolor)
    elif bstyle == "clay_diorama":
        # Sculpted miniature stop-motion diorama stage bevel with warm terracotta highlight trim
        draw.polygon(expand_polygon(poly, 2), outline=bcolor, width=max(4, bwidth + 1))
        draw.polygon(poly, outline=accent, width=2)
        draw.polygon(expand_polygon(poly, -4), outline=bcolor, width=2)
    elif bstyle == "art_deco_gilded":
        # 1920s Metropolis stepped gold-foil Art Deco border with geometric corner fan notches
        draw.polygon(poly, outline=bcolor, width=max(4, bwidth))
        draw.polygon(expand_polygon(poly, -4), outline=accent, width=2)
        draw.polygon(expand_polygon(poly, -8), outline=bcolor, width=1)
        for px, py in expand_polygon(poly, -3):
            draw.rectangle([px - 6, py - 6, px + 6, py + 6], outline=accent, width=2)
            draw.rectangle([px - 2, py - 2, px + 2, py + 2], fill=accent)
    elif bstyle == "charcoal_deckle":
        # Raw hand-drawn sketchbook charcoal rule with soft double-pass deckle offset
        draw.polygon(poly, outline=bcolor, width=max(3, bwidth))
        draw.polygon([(x + 1, y + 1) for x, y in expand_polygon(poly, -3)], outline=bcolor, width=1)
        draw.polygon([(x - 1, y - 1) for x, y in expand_polygon(poly, -5)], outline=accent, width=1)
    elif bstyle == "vaporwave_chrome":
        # Electric magenta/cyan double-prism synthwave chrome bezel (clamped monochrome in bw_manga)
        _acc = accent.lstrip("#")
        _is_gray_acc = (
            len(_acc) == 6
            and _acc[0:2].lower() == _acc[2:4].lower() == _acc[4:6].lower()
        )
        chrome_sec = accent if _is_gray_acc else "#22D3EE"
        draw.polygon(poly, outline=bcolor, width=max(4, bwidth))
        draw.polygon(expand_polygon(poly, -3), outline=accent, width=2)
        draw.polygon(expand_polygon(poly, -6), outline=chrome_sec, width=1)
        for px, py in expand_polygon(poly, -3):
            draw.rectangle([px - 4, py - 4, px + 4, py + 4], fill=chrome_sec, outline=accent, width=1)
    elif bstyle == "codex_filigree":
        # Illuminated manuscript deep forest ink rule with gilt inner frame & diamond clasps
        draw.polygon(poly, outline=bcolor, width=max(4, bwidth))
        draw.polygon(expand_polygon(poly, -4), outline=accent, width=2)
        draw.polygon(expand_polygon(poly, -8), outline=bcolor, width=1)
        for px, py in expand_polygon(poly, -4):
            diamond = [(px, py - 6), (px + 6, py), (px, py + 6), (px - 6, py)]
            draw.polygon(diamond, fill=accent, outline=bcolor, width=1)
    else:
        draw.polygon(poly, outline=bcolor, width=bwidth)


def _fit_panel_for_slot(
    slot: dict[str, Any],
    panel_data: dict[str, Any] | Slot,
    *,
    render_mode: str = "color",
    print_finish: str = "none",
) -> tuple[Image.Image, tuple[float, float, float, float], bool]:
    pdata = normalize_panel_data(panel_data)
    x0, y0, x1, y1 = slot["bbox"]
    bw = x1 - x0
    bh = y1 - y0

    img_path = pdata.get("image_path")
    raw_cc = pdata.get("crop_center") or [0.5, 0.35]
    crop_center = (float(raw_cc[0]), float(raw_cc[1]))
    crop_window = (0.0, 0.0, 1.0, 1.0)
    has_image = bool(img_path and os.path.exists(str(img_path)))

    if has_image:
        with Image.open(str(img_path)) as src_raw:
            raw_img = src_raw.convert("RGB")
        try:
            iw, ih = raw_img.size
            crop_window = compute_fit_crop_window((iw, ih), (bw, bh), crop_center)
            if ih and abs((iw / ih) - (bw / bh)) > 0.015:
                fitted = ImageOps.fit(
                    raw_img,
                    (bw, bh),
                    method=Image.Resampling.LANCZOS,
                    centering=crop_center,
                )
            else:
                fitted = raw_img.resize((bw, bh), Image.Resampling.LANCZOS)
        finally:
            raw_img.close()
    else:
        fitted = Image.new("RGB", (bw, bh), color="#1e272e")

    finish_mode = str(print_finish or "none").strip().lower()
    seed_key = str(pdata.get("panel_id") or slot.get("slot_id") or "")
    if str(render_mode or "color").strip().lower() == "bw_manga":
        eff_bw = "sumie_ink_wash" if finish_mode == "sumie_ink_wash" else "bw_screentone"
        graded = apply_style_print_finish(fitted, eff_bw, seed_key=seed_key)
        fitted.close()
        fitted = graded
    elif has_image and finish_mode not in ("", "none", "auto"):
        graded = apply_style_print_finish(fitted, finish_mode, seed_key=seed_key)
        fitted.close()
        fitted = graded

    return fitted, crop_window, has_image


def _paste_fitted_panel_onto_canvas(
    canvas: Image.Image,
    slot: dict[str, Any],
    fitted: Image.Image,
    *,
    chrome: dict[str, Any],
) -> None:
    x0, y0, _, _ = slot["bbox"]
    poly = [tuple(pt) for pt in slot["polygon"]]
    is_inset = bool(slot.get("is_inset", False))
    eff_gutter = str(chrome.get("gutter_color") or GUTTER_COLOR)

    draw = ImageDraw.Draw(canvas)
    if is_inset:
        shadow_poly = [(px + 6, py + 8) for px, py in expand_polygon(poly, 6)]
        draw.polygon(shadow_poly, fill="#090b10")
        matte_poly = expand_polygon(poly, 8)
        draw.polygon(matte_poly, fill=eff_gutter)

    layer = Image.new("RGB", canvas.size, color=eff_gutter)
    mask = Image.new("L", canvas.size, 0)
    try:
        layer.paste(fitted, (x0, y0))
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.polygon(poly, fill=255)
        canvas.paste(layer, (0, 0), mask)
    finally:
        layer.close()
        mask.close()

    _draw_panel_border_chrome(draw, poly, chrome)


def render_koma_panel_onto_canvas(
    canvas: Image.Image,
    slot: dict[str, Any],
    panel_data: dict[str, Any] | Slot,
    *,
    crop_window_out: list[tuple[float, float, float, float]] | None = None,
    render_mode: str = "color",
    page_chrome: PageChromeConfig | dict[str, Any] | None = None,
) -> Image.Image:
    """
    Render a single panel (base polygon or floating inset) onto the 1280x1816 page canvas
    without aspect-ratio distortion, returning the fitted slot RGB image.
    """
    chrome = _normalize_page_chrome(page_chrome, render_mode=render_mode)
    fitted, crop_window, _ = _fit_panel_for_slot(
        slot,
        panel_data,
        render_mode=render_mode,
        print_finish=str(chrome.get("print_finish") or "none"),
    )
    if crop_window_out is not None:
        crop_window_out.append(crop_window)
    _paste_fitted_panel_onto_canvas(canvas, slot, fitted, chrome=chrome)
    return fitted


def page_model_to_koma_spec(
    page: Page,
    project_dir: Path | None = None,
    *,
    cast_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert an M1 `Page` model into the normalized `page_spec` dict for `render_koma_page`."""
    tpl_id = resolve_template_id(page.template_id)
    slot_ids = KOMA_TEMPLATES[tpl_id]["slot_ids"]
    panels: list[dict[str, Any]] = []
    for sid in slot_ids:
        slot_obj = page.slots[sid]
        pdata = normalize_panel_data(slot_obj)
        raw_img = str(pdata.get("image_path") or "")
        if raw_img and project_dir is not None:
            safe_path = resolve_safe_repo_path(raw_img, project_dir)
            pdata["image_path"] = str(safe_path) if (safe_path and safe_path.is_file()) else ""
        raw_bmask = str(pdata.get("breakout_mask_path") or "")
        if raw_bmask and project_dir is not None:
            safe_mask = resolve_safe_repo_path(raw_bmask, project_dir)
            pdata["breakout_mask_path"] = str(safe_mask) if (safe_mask and safe_mask.is_file()) else None
        panels.append(pdata)

    out: dict[str, Any] = {
        "page_number": page.page_number,
        "koma_template": tpl_id,
        "template_id": tpl_id,
        "scene_header": page.scene_header,
        "cover_meta": page.cover_meta.model_dump(mode="python") if page.cover_meta else None,
        "dynamic_gutter_crossing": bool(page.dynamic_gutter_crossing),
        "panels": panels,
    }
    if cast_names is not None:
        out["cast_names"] = dict(cast_names)
    return out


def _wrap_cover_text(
    text: str,
    font: Any,
    max_line_px: int,
    uppercase: bool = False,
) -> list[str]:
    cleaned = sanitize_comic_text(str(text or "")).strip()
    if uppercase:
        cleaned = cleaned.upper()
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in cleaned.splitlines() if p.strip()]
    lines: list[str] = []
    for para in paragraphs:
        words = para.split()
        cur: list[str] = []
        for w in words:
            cand = " ".join(cur + [w])
            if measure_text_width(font, cand) <= max_line_px or not cur:
                cur.append(w)
            else:
                lines.append(" ".join(cur))
                cur = [w]
        if cur:
            lines.append(" ".join(cur))
    return lines


def _ellipsize_to_width(text: str, font: Any, max_px: float) -> str:
    cleaned = sanitize_comic_text(str(text or "")).strip()
    if not cleaned or max_px <= 0:
        return ""
    if measure_text_width(font, cleaned) <= max_px:
        return cleaned
    ellipsis = "..."
    lo, hi = 1, len(cleaned)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = cleaned[:mid].rstrip() + ellipsis
        if measure_text_width(font, cand) <= max_px:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _normalize_dossier_fields(raw_fields: Any) -> list[tuple[str, str]]:
    """Normalize dossier metadata from list[dict], dict, JSON string, or 'Label: Value' text."""
    if isinstance(raw_fields, str):
        stripped = raw_fields.strip()
        if stripped.startswith(("[", "{")):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (list, dict)):
                    raw_fields = parsed
            except Exception:
                pass
    rows: list[tuple[str, str]] = []
    if isinstance(raw_fields, dict):
        for k, v in raw_fields.items():
            ks = sanitize_comic_text(str(k)).strip().upper()
            vs = sanitize_comic_text(str(v)).strip()
            if ks or vs:
                rows.append((ks or "FIELD", vs or "--"))
    elif isinstance(raw_fields, list):
        for item in raw_fields:
            if isinstance(item, dict):
                ks = sanitize_comic_text(str(item.get("label") or item.get("key") or "")).strip().upper()
                vs = sanitize_comic_text(str(item.get("value") or item.get("text") or "")).strip()
                if ks or vs:
                    rows.append((ks or "FIELD", vs or "--"))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                ks = sanitize_comic_text(str(item[0])).strip().upper()
                vs = sanitize_comic_text(str(item[1])).strip()
                if ks or vs:
                    rows.append((ks or "FIELD", vs or "--"))
            elif isinstance(item, str) and item.strip():
                if ":" in item:
                    k, v = item.split(":", 1)
                    rows.append((sanitize_comic_text(k).strip().upper(), sanitize_comic_text(v).strip()))
                else:
                    rows.append(("NOTE", sanitize_comic_text(item).strip()))
    elif isinstance(raw_fields, str) and raw_fields.strip():
        for line in raw_fields.splitlines():
            line = line.strip()
            if not line:
                continue
            if ":" in line:
                k, v = line.split(":", 1)
                rows.append((sanitize_comic_text(k).strip().upper(), sanitize_comic_text(v).strip()))
            else:
                rows.append(("NOTE", sanitize_comic_text(line).strip()))

    if not rows:
        rows = [
            ("EDITION", "B5 TANKOBON PRINT MASTER"),
            ("CONTINUITY", "LOCKED MULTI-SCENE ARC"),
            ("FORMAT", "300 DPI FULL COLOR"),
            ("ARCHIVE ID", "PP-STUDIO-001"),
        ]
    return rows[:6]


def _resolve_cover_meta(
    page_spec: dict[str, Any],
    comic_title: str,
    *,
    default_accent: str = "#E5484D",
    render_mode: str = "color",
) -> dict[str, Any]:
    raw = page_spec.get("cover_meta")
    if isinstance(raw, CoverMeta):
        raw = raw.model_dump(mode="python")
    elif isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            parsed_raw = json.loads(raw.strip())
            if isinstance(parsed_raw, dict):
                raw = parsed_raw
        except Exception:
            pass
    meta = dict(raw) if isinstance(raw, dict) else {}

    def _pick(key: str, default: str = "") -> str:
        val = meta.get(key)
        if val is None or str(val).strip() == "":
            val = page_spec.get(key, default)
        return str(val if val is not None else default).strip()

    fallback_acc = default_accent if (default_accent.startswith("#") and len(default_accent) in (4, 7)) else "#E5484D"
    raw_accent = _pick("accent_color", fallback_acc)
    if raw_accent.upper() == "#E5484D" and fallback_acc.upper() != "#E5484D":
        raw_accent = fallback_acc
    if not (raw_accent.startswith("#") and len(raw_accent) in (4, 7)):
        raw_accent = fallback_acc
    if str(render_mode or "color").strip().lower() == "bw_manga":
        raw_accent = _clamp_hex_grayscale(raw_accent, "#E6E6E6")

    hide_inset_raw = meta.get("hide_inset", page_spec.get("hide_inset", False))
    hide_inset = (
        bool(hide_inset_raw)
        if not isinstance(hide_inset_raw, str)
        else hide_inset_raw.strip().lower() in ("1", "true", "yes")
    )

    scene_hdr = str(page_spec.get("scene_header", "") or "").strip()
    hdr_upper = scene_hdr.upper()
    title_upper = str(comic_title or "").strip().upper()
    is_internal_cover_hdr = (
        not scene_hdr
        or hdr_upper.startswith("PAGE ")
        or hdr_upper.startswith("COVER ")
        or hdr_upper.startswith("COVER:")
        or hdr_upper.startswith("COVER—")
        or hdr_upper.startswith("COVER-")
        or hdr_upper.startswith("FRONT COVER")
        or hdr_upper.startswith("BACK COVER")
        or hdr_upper == "COVER"
        or (bool(title_upper) and title_upper in hdr_upper)
    )
    default_sub = "" if is_internal_cover_hdr else scene_hdr

    return {
        "cover_title": _pick("cover_title", comic_title or "UNTITLED ISSUE") or comic_title or "UNTITLED ISSUE",
        "cover_subtitle": _pick("cover_subtitle", _pick("subtitle", default_sub)),
        "issue_badge": _pick("issue_badge", "ISSUE #01") or "ISSUE #01",
        "tagline": _pick("tagline", ""),
        "credits": _pick("credits", "PANELPRESS STUDIO  •  B5 TANKOBON EDITION"),
        "synopsis": _pick(
            "synopsis",
            "An atmospheric graphic-novel mystery unfolds across shifting allegiances, high-stakes tension, and precision visual storytelling.",
        ),
        "dossier_subject": _pick("dossier_subject", "ARCHIVE DOSSIER // PRODUCTION FILE"),
        "dossier_fields": _normalize_dossier_fields(
            meta.get("dossier_fields") if "dossier_fields" in meta else page_spec.get("dossier_fields")
        ),
        "colophon": _pick("colophon", "PANELPRESS TANKOBON PRESS  •  300 DPI PRINT EDITION"),
        "barcode_code": _pick("barcode_code", "978-4-08-882026-1") or "978-4-08-882026-1",
        "accent_color": raw_accent,
        "hide_inset": hide_inset,
    }


def _hex_to_rgb(
    hex_color: str,
    fallback: tuple[int, int, int] = (229, 72, 77),
) -> tuple[int, int, int]:
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


def render_front_cover_overlay(
    canvas: Image.Image,
    page_spec: dict[str, Any],
    comic_title: str,
    *,
    dialogue_font: str | None = None,
    title_font: str | None = None,
    render_mode: str | None = None,
    default_accent: str = "#E5484D",
) -> None:
    """
    Render Tankobon Front Cover masthead typography, issue badge, optional tagline, and credits
    with smooth alpha-gradient canopies while preserving the central hero zone.
    """
    is_bw = str(render_mode or "color").strip().lower() == "bw_manga"
    meta = _resolve_cover_meta(
        page_spec,
        comic_title,
        default_accent=default_accent,
        render_mode=str(render_mode or "color"),
    )
    accent_rgb = _hex_to_rgb(meta["accent_color"])
    top_canopy_rgb = (14, 14, 14) if is_bw else (12, 15, 24)
    bot_canopy_rgb = (12, 12, 12) if is_bw else (10, 13, 21)
    badge_fill = (18, 18, 18, 238) if is_bw else (16, 19, 29, 238)
    pill_fill = (18, 18, 18, 224) if is_bw else (16, 20, 32, 224)
    tag_fill = (14, 14, 14, 246) if is_bw else (12, 16, 26, 246)
    tag_outline = (82, 82, 82, 230) if is_bw else (68, 78, 104, 230)
    shadow_fill = (10, 10, 10, 235) if is_bw else (8, 10, 16, 235)
    eyebrow_fill = (228, 228, 228, 240) if is_bw else (223, 230, 233, 240)
    body_text_fill = (246, 246, 246, 255) if is_bw else (245, 246, 250, 255)
    cred_text_fill = (228, 228, 228, 245) if is_bw else (223, 230, 233, 245)

    overlay = Image.new("RGBA", (PAGE_W, PAGE_H), (0, 0, 0, 0))
    canvas_rgba: Image.Image | None = None
    composited: Image.Image | None = None
    composited_rgb: Image.Image | None = None
    try:
        odraw = ImageDraw.Draw(overlay)

        odraw.rectangle([24, 24, PAGE_W - 24, 86], fill=(*top_canopy_rgb, 248))
        top_y0, top_y1 = 86, 344
        for y in range(top_y0, top_y1):
            t = (y - top_y0) / max(1.0, float(top_y1 - top_y0))
            alpha = int(round(228 * ((1.0 - t) ** 1.45)))
            if alpha > 0:
                odraw.line([(24, y), (PAGE_W - 24, y)], fill=(*top_canopy_rgb, alpha))

        bot_y0, bot_y1 = 1520, 1718
        for y in range(bot_y0, bot_y1):
            t = (y - bot_y0) / max(1.0, float(bot_y1 - bot_y0))
            alpha = int(round(236 * (t ** 1.35)))
            if alpha > 0:
                odraw.line([(24, y), (PAGE_W - 24, y)], fill=(*bot_canopy_rgb, alpha))
        odraw.rectangle([24, 1718, PAGE_W - 24, 1792], fill=(*bot_canopy_rgb, 248))

        odraw.rectangle([48, 44, 420, 50], fill=(*accent_rgb, 255))
        eyebrow_font = get_comic_font(15, bold=True, font_id=dialogue_font)
        odraw.text(
            (48, 58),
            "PANELPRESS  //  TANKOBON EDITION",
            font=eyebrow_font,
            fill=eyebrow_fill,
        )

        badge_text = sanitize_comic_text(meta["issue_badge"]).upper()
        badge_font = get_comic_font(18, bold=True, font_id=dialogue_font)
        bw = int(measure_text_width(badge_font, badge_text)) + 36
        bx1 = PAGE_W - 48
        bx0 = bx1 - max(136, bw)
        odraw.rounded_rectangle(
            [bx0, 42, bx1, 84],
            radius=8,
            fill=badge_fill,
            outline=(*accent_rgb, 255),
            width=3,
        )
        tx = bx0 + max(12, ((bx1 - bx0) - int(measure_text_width(badge_font, badge_text))) // 2)
        odraw.text((tx, 52), badge_text, font=badge_font, fill=(255, 255, 255, 255))

        title_upper = sanitize_comic_text(meta["cover_title"]).upper()
        max_title_w = PAGE_W - 96
        chosen_font = get_title_font(88, font_id=title_font)
        chosen_size = 88
        title_lines = [title_upper]
        for candidate_size in (92, 80, 68, 58, 48):
            cand_font = get_title_font(candidate_size, font_id=title_font)
            wrapped = _wrap_cover_text(title_upper, cand_font, max_title_w, uppercase=True)
            if len(wrapped) <= 2 and all(
                measure_text_width(cand_font, ln) <= max_title_w for ln in wrapped
            ):
                chosen_font = cand_font
                chosen_size = candidate_size
                title_lines = wrapped[:2]
                break
        else:
            chosen_font = get_title_font(46, font_id=title_font)
            chosen_size = 46
            title_lines = _wrap_cover_text(title_upper, chosen_font, max_title_w, uppercase=True)[:2]

        cur_y = 92
        line_step = int(chosen_size * 1.04)
        for line in title_lines:
            for dx, dy in ((4, 5), (2, 3)):
                odraw.text((48 + dx, cur_y + dy), line, font=chosen_font, fill=shadow_fill)
            odraw.text(
                (48, cur_y),
                line,
                font=chosen_font,
                fill=(255, 255, 255, 255),
                stroke_width=2,
                stroke_fill=(*accent_rgb, 240),
            )
            cur_y += line_step

        if meta["cover_subtitle"]:
            sub_font = get_comic_font(22, bold=True, font_id=dialogue_font)
            sub_lines = _wrap_cover_text(
                meta["cover_subtitle"], sub_font, max_title_w - 36, uppercase=True
            )[:2]
            if sub_lines:
                pill_w = min(
                    max_title_w,
                    max(int(measure_text_width(sub_font, ln)) for ln in sub_lines) + 34,
                )
                pill_h = 14 + len(sub_lines) * 26
                odraw.rounded_rectangle(
                    [48, cur_y + 8, 48 + pill_w, cur_y + 8 + pill_h],
                    radius=6,
                    fill=pill_fill,
                    outline=(*accent_rgb, 220),
                    width=2,
                )
                odraw.rectangle([48, cur_y + 8, 56, cur_y + 8 + pill_h], fill=(*accent_rgb, 255))
                for idx, sline in enumerate(sub_lines):
                    odraw.text(
                        (66, cur_y + 15 + idx * 26),
                        sline,
                        font=sub_font,
                        fill=body_text_fill,
                    )

        if meta["tagline"]:
            tag_max_w = (PAGE_W - 112) if meta["hide_inset"] else 772
            tag_font = get_comic_font(21, bold=True, font_id=dialogue_font)
            tag_lines = _wrap_cover_text(meta["tagline"], tag_font, tag_max_w - 32, uppercase=False)[:3]
            if tag_lines:
                card_h = 18 + len(tag_lines) * 26
                card_y1 = 1712
                card_y0 = card_y1 - card_h
                odraw.rounded_rectangle(
                    [48, card_y0, 48 + tag_max_w, card_y1],
                    radius=8,
                    fill=tag_fill,
                    outline=tag_outline,
                    width=2,
                )
                odraw.rectangle([48, card_y0, 56, card_y1], fill=(*accent_rgb, 255))
                for idx, tline in enumerate(tag_lines):
                    odraw.text(
                        (68, card_y0 + 9 + idx * 26),
                        tline,
                        font=tag_font,
                        fill=body_text_fill,
                    )

        odraw.line([(48, 1726), (PAGE_W - 48, 1726)], fill=(*accent_rgb, 235), width=3)
        cred_font = get_comic_font(15, bold=True, font_id=dialogue_font)
        ed_mark = "B&W MANGA B5" if is_bw else "FULL-COLOR B5"
        em_w = int(measure_text_width(cred_font, ed_mark))
        credits_text = _ellipsize_to_width(
            meta["credits"].upper(), cred_font, max(200, PAGE_W - 120 - em_w)
        )
        odraw.text((48, 1742), credits_text, font=cred_font, fill=cred_text_fill)
        ed_fill = cred_text_fill if is_bw else (0, 206, 201, 245)
        odraw.text((PAGE_W - 48 - em_w, 1742), ed_mark, font=cred_font, fill=ed_fill)

        canvas_rgba = canvas.convert("RGBA")
        composited = Image.alpha_composite(canvas_rgba, overlay)
        composited_rgb = composited.convert("RGB")
        canvas.paste(composited_rgb, (0, 0))
    finally:
        overlay.close()
        if canvas_rgba is not None:
            canvas_rgba.close()
        if composited is not None:
            composited.close()
        if composited_rgb is not None:
            composited_rgb.close()


def _compute_back_cover_layout(num_rows: int) -> tuple[int, int, int, int]:
    """Compute `(syn_y0, syn_y1, dos_y0, dos_y1)` for the Back Cover synopsis & dossier cards."""
    dos_y1 = 1674
    header_h = 48
    top_pad = 16
    cell_h = 68
    row_pitch = 82
    bottom_pad = 16
    dos_h = (
        header_h
        + top_pad
        + num_rows * cell_h
        + max(0, num_rows - 1) * (row_pitch - cell_h)
        + bottom_pad
        if num_rows > 0
        else header_h + 24
    )
    dos_y0 = dos_y1 - dos_h
    syn_y0 = 1042
    syn_y1 = max(syn_y0 + 120, dos_y0 - 18)
    return syn_y0, syn_y1, dos_y0, dos_y1


def render_back_cover_overlay(
    canvas: Image.Image,
    page_spec: dict[str, Any],
    comic_title: str,
    *,
    dialogue_font: str | None = None,
    title_font: str | None = None,
    render_mode: str | None = None,
    default_accent: str = "#E5484D",
    header_bg_color: str = HEADER_BG_COLOR,
) -> None:
    """
    Render Tankobon Back Cover & Dossier layout: top classification header, synopsis card,
    2-column dossier metadata table, and colophon + vector ISBN barcode footer.
    """
    is_bw = str(render_mode or "color").strip().lower() == "bw_manga"
    meta = _resolve_cover_meta(
        page_spec,
        comic_title,
        default_accent=default_accent,
        render_mode=str(render_mode or "color"),
    )
    accent_rgb = _hex_to_rgb(meta["accent_color"])
    eff_hdr_bg = _clamp_hex_grayscale(header_bg_color, "#141414") if is_bw else (header_bg_color or HEADER_BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, PAGE_W, 70], fill=eff_hdr_bg)
    draw.rectangle([0, 67, PAGE_W, 71], fill=meta["accent_color"])
    hdr_meta_font = get_comic_font(15, bold=True, font_id=dialogue_font)
    badge_str = f"BACK COVER DOSSIER  •  {sanitize_comic_text(meta['issue_badge']).upper()}"
    bw = int(measure_text_width(hdr_meta_font, badge_str))
    max_hdr_title_w = max(240, PAGE_W - 72 - bw - 28)
    raw_hdr_title = sanitize_comic_text(meta["cover_title"]).upper()
    hdr_title_font = get_title_font(30, font_id=title_font)
    hdr_title_y = 16
    for cand_sz, cand_y in ((30, 16), (26, 19), (22, 22)):
        cf = get_title_font(cand_sz, font_id=title_font)
        if measure_text_width(cf, raw_hdr_title) <= max_hdr_title_w:
            hdr_title_font = cf
            hdr_title_y = cand_y
            break
    else:
        hdr_title_font = get_title_font(22, font_id=title_font)
        hdr_title_y = 22
    title_str = _ellipsize_to_width(raw_hdr_title, hdr_title_font, max_hdr_title_w)
    draw.text((36, hdr_title_y), title_str, font=hdr_title_font, fill="#ffffff")
    draw.text((PAGE_W - 36 - bw, 25), badge_str, font=hdr_meta_font, fill="#D4D4D4" if is_bw else "#00cec9")

    rows = list(meta["dossier_fields"] or [])[:6]
    num_rows = math.ceil(len(rows) / 2) if rows else 0
    syn_x0 = 36
    syn_x1 = (PAGE_W - 36) if meta["hide_inset"] else 798
    syn_y0, syn_y1, dos_y0, dos_y1 = _compute_back_cover_layout(num_rows)
    card_outline = "#363636" if is_bw else "#2d364d"
    syn_fill = "#161616" if is_bw else "#121622"
    syn_div = "#303030" if is_bw else "#262f45"
    syn_text = "#f2f2f2" if is_bw else "#f1f2f6"
    dos_fill = "#141414" if is_bw else "#10141f"
    dos_hdr_fill = "#1f1f1f" if is_bw else "#181f30"
    cell_fill = "#1a1a1a" if is_bw else "#151b29"
    cell_outline = "#2e2e2e" if is_bw else "#252e44"
    lbl_fill = "#a0a0a0" if is_bw else "#95a5a6"
    val_fill = "#f5f5f5" if is_bw else "#f5f6fa"
    col_fill = "#121212" if is_bw else "#0d1018"
    col_outline = "#2a2a2a" if is_bw else "#232a3d"
    col_text = "#b8b8b8" if is_bw else "#b2bec3"
    bc_bg = "#f5f5f5" if is_bw else "#f5f6fa"
    bc_ink = "#121212" if is_bw else INK_BORDER_COLOR

    draw.rounded_rectangle(
        [syn_x0, syn_y0, syn_x1, syn_y1],
        radius=10,
        fill=syn_fill,
        outline=card_outline,
        width=2,
    )
    draw.rectangle([syn_x0, syn_y0, syn_x0 + 8, syn_y1], fill=meta["accent_color"])

    eyebrow_font = get_comic_font(15, bold=True, font_id=dialogue_font)
    body_font = get_comic_font(20, bold=False, font_id=dialogue_font)
    sub_hdr = sanitize_comic_text(meta["cover_subtitle"] or "STORY SYNOPSIS").upper()
    draw.text((syn_x0 + 24, syn_y0 + 16), sub_hdr, font=eyebrow_font, fill=meta["accent_color"])
    draw.line([(syn_x0 + 24, syn_y0 + 40), (syn_x1 - 24, syn_y0 + 40)], fill=syn_div, width=2)

    max_syn_lines = max(8, (syn_y1 - syn_y0 - 64) // 28)
    syn_lines = _wrap_cover_text(
        meta["synopsis"], body_font, (syn_x1 - syn_x0) - 48, uppercase=False
    )[:max_syn_lines]
    for idx, sline in enumerate(syn_lines):
        draw.text((syn_x0 + 24, syn_y0 + 52 + idx * 28), sline, font=body_font, fill=syn_text)

    dos_x0, dos_x1 = 36, PAGE_W - 36
    draw.rounded_rectangle(
        [dos_x0, dos_y0, dos_x1, dos_y1],
        radius=10,
        fill=dos_fill,
        outline=card_outline,
        width=2,
    )
    draw.rounded_rectangle([dos_x0, dos_y0, dos_x1, dos_y0 + 48], radius=10, fill=dos_hdr_fill)
    draw.rectangle([dos_x0, dos_y0 + 38, dos_x1, dos_y0 + 48], fill=dos_hdr_fill)
    draw.line([(dos_x0, dos_y0 + 48), (dos_x1, dos_y0 + 48)], fill=meta["accent_color"], width=2)

    subj_font = get_comic_font(16, bold=True, font_id=dialogue_font)
    subj_text = _ellipsize_to_width(
        meta["dossier_subject"].upper(), subj_font, (dos_x1 - dos_x0) - 44
    )
    draw.text((dos_x0 + 22, dos_y0 + 14), subj_text, font=subj_font, fill="#E0E0E0" if is_bw else "#00cec9")

    col_w = (dos_x1 - dos_x0 - 56) // 2
    lbl_font = get_comic_font(13, bold=True, font_id=dialogue_font)
    val_font = get_comic_font(17, bold=True, font_id=dialogue_font)
    for idx, (label, value) in enumerate(rows):
        col = idx % 2
        row = idx // 2
        cx0 = dos_x0 + 22 + col * (col_w + 20)
        cy0 = dos_y0 + 64 + row * 82
        draw.rounded_rectangle(
            [cx0, cy0, cx0 + col_w, cy0 + 68],
            radius=6,
            fill=cell_fill,
            outline=cell_outline,
            width=1,
        )
        draw.rectangle(
            [cx0, cy0, cx0 + 4, cy0 + 68],
            fill=f"#{accent_rgb[0]:02x}{accent_rgb[1]:02x}{accent_rgb[2]:02x}",
        )
        draw.text((cx0 + 14, cy0 + 9), label[:34], font=lbl_font, fill=lbl_fill)
        val_lines = _wrap_cover_text(value, val_font, col_w - 26, uppercase=False)
        val_display = val_lines[0] if val_lines else "--"
        draw.text((cx0 + 14, cy0 + 31), val_display, font=val_font, fill=val_fill)

    col_y0, col_y1 = 1690, 1786
    draw.rounded_rectangle(
        [36, col_y0, PAGE_W - 36, col_y1],
        radius=8,
        fill=col_fill,
        outline=col_outline,
        width=2,
    )
    col_font = get_comic_font(14, bold=True, font_id=dialogue_font)
    col_lines = _wrap_cover_text(meta["colophon"], col_font, 880, uppercase=True)[:2]
    for idx, cline in enumerate(col_lines):
        draw.text((56, col_y0 + 22 + idx * 24), cline, font=col_font, fill=col_text)

    bc_x0, bc_y0, bc_x1, bc_y1 = 968, col_y0 + 10, PAGE_W - 52, col_y1 - 10
    draw.rounded_rectangle(
        [bc_x0, bc_y0, bc_x1, bc_y1],
        radius=4,
        fill=bc_bg,
        outline=bc_ink,
        width=2,
    )
    code_str = sanitize_comic_text(meta["barcode_code"])
    bar_x = bc_x0 + 14
    bar_max_x = bc_x1 - 14
    seed_bytes = [ord(ch) for ch in (code_str or "9784088820261")]
    i = 0
    while bar_x < bar_max_x - 3:
        w = 1 + (seed_bytes[i % len(seed_bytes)] + i * 3) % 3
        gap = 1 + (seed_bytes[(i + 2) % len(seed_bytes)] + i) % 3
        if bar_x + w <= bar_max_x:
            draw.rectangle([bar_x, bc_y0 + 8, bar_x + w, bc_y1 - 22], fill=bc_ink)
        bar_x += w + gap
        i += 1
    bc_font = get_comic_font(11, bold=True, font_id=dialogue_font)
    cw = int(measure_text_width(bc_font, code_str))
    draw.text(
        (bc_x0 + max(8, ((bc_x1 - bc_x0) - cw) // 2), bc_y1 - 19),
        code_str,
        font=bc_font,
        fill=bc_ink,
    )


def _normalize_interior_scene_label(
    raw_header: str | None,
    page_title: str | None,
    page_number: int,
) -> str:
    """Normalize interior folio headers, converting mismatched PAGE prefixes and deduplicating SCENE N."""
    scene_label = sanitize_comic_text(
        raw_header or page_title or f"PAGE {page_number}"
    ).upper()
    hdr_match = re.match(r"^(PAGE|SCENE)\s+(\d+)\b(.*)$", scene_label)
    if not hdr_match:
        return scene_label

    prefix_kind = hdr_match.group(1)
    hdr_num = int(hdr_match.group(2))
    rest = hdr_match.group(3)
    if prefix_kind == "PAGE" and hdr_num == page_number:
        return scene_label

    dup_match = re.match(
        rf"^(?:\s*(?:--+|[—–-]|[:•|])\s*|\s+)SCENE\s+{hdr_num}\b(.*)$",
        rest,
    )
    if dup_match:
        tail = dup_match.group(1)
        if tail.startswith(":"):
            return f"SCENE {hdr_num}{tail}"
        cleaned_tail = tail.lstrip(" —–-:•|").strip()
        if not cleaned_tail:
            return f"SCENE {hdr_num}"
        if tail.lstrip().startswith(("-", "—", "–")):
            return f"SCENE {hdr_num} — {cleaned_tail}"
        return f"SCENE {hdr_num}: {cleaned_tail}"

    if prefix_kind == "PAGE":
        return f"SCENE {hdr_num}{rest}"
    return scene_label


def _normalize_cover_tagline(raw: str) -> str:
    s = sanitize_comic_text(str(raw or "")).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip("\"'“”‘’`").strip()
    s = s.rstrip(".,;:!?…—–- ")
    return s.strip()


def _recess_polygon_edges(
    raw_poly: list[tuple[int, int]] | list[list[int]],
    active_ext_by_edge: dict[str, int],
) -> list[tuple[int, int]]:
    """Inset active edge(s) of a polygon inward along each edge's inward unit normal.

    Follows slanted/diagonal polygon edge contours cleanly while keeping inactive edges
    fixed and preserving closed corner intersections.
    """
    n = len(raw_poly)
    if n < 3 or not active_ext_by_edge:
        return [(int(round(p[0])), int(round(p[1]))) for p in raw_poly]

    pts = [(float(p[0]), float(p[1])) for p in raw_poly]
    cx = sum(p[0] for p in pts) / float(n)
    cy = sum(p[1] for p in pts) / float(n)

    offset_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            offset_lines.append((p0, (1.0, 0.0)))
            continue
        ux, uy = dx / seg_len, dy / seg_len
        nx, ny = -uy, ux
        mx, my = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
        if nx * (cx - mx) + ny * (cy - my) < 0.0:
            nx, ny = -nx, -ny
        ox, oy = -nx, -ny
        if abs(oy) >= abs(ox):
            edge_label = "top" if oy < 0.0 else "bottom"
        else:
            edge_label = "left" if ox < 0.0 else "right"
        d = float(active_ext_by_edge.get(edge_label, 0))
        offset_lines.append(((p0[0] + d * nx, p0[1] + d * ny), (ux, uy)))

    recessed: list[tuple[int, int]] = []
    for i in range(n):
        q_prev, u_prev = offset_lines[(i - 1) % n]
        q_cur, u_cur = offset_lines[i]
        det = u_prev[0] * u_cur[1] - u_prev[1] * u_cur[0]
        if abs(det) < 1e-6:
            recessed.append((int(round(q_cur[0])), int(round(q_cur[1]))))
        else:
            t = (
                (q_cur[0] - q_prev[0]) * u_cur[1]
                - (q_cur[1] - q_prev[1]) * u_cur[0]
            ) / det
            recessed.append(
                (
                    int(round(q_prev[0] + t * u_prev[0])),
                    int(round(q_prev[1] + t * u_prev[1])),
                )
            )
    return recessed


def _composite_panel_breakout(
    canvas: Image.Image,
    slot: dict[str, Any],
    fitted_im: Image.Image,
    panel_data: dict[str, Any] | Slot,
    *,
    is_cover: bool = False,
    chrome: dict[str, Any] | None = None,
    other_polygons: list[list[tuple[int, int]] | list[list[int]]] | None = None,
) -> list[dict[str, Any]]:
    """Pass 1C: Recessed-frame genuine-artwork foreground breakouts.

    Skips covers and `is_inset` floating panels. For non-inset panels with valid foreground
    silhouettes along requested `breakout_edges`, insets the active edge(s) inward by `ext` px
    (following slanted/diagonal polygon contours cleanly), exposes clean `gutter_color`, redraws
    the full panel border chrome on `recessed_poly`, and composites ONLY genuine un-mirrored
    foreground pixels from `fitted_im` at their exact native coordinates on top.
    """
    import cv2

    if is_cover or bool(slot.get("is_inset", False)):
        return []
    pdata = normalize_panel_data(panel_data)
    raw_edges = [str(e).strip().lower() for e in (pdata.get("breakout_edges") or []) if str(e).strip()]
    valid_edges = list(dict.fromkeys(e for e in raw_edges if e in {"top", "bottom", "left", "right"}))
    strength = float(pdata.get("breakout_strength") or 0.0)
    mask_path = pdata.get("breakout_mask_path")
    if not valid_edges or (strength <= 0.01 and not mask_path):
        return []
    eff_strength = max(0.25, min(1.0, strength if strength > 0.01 else 0.65))
    eff_chrome = chrome if chrome is not None else _normalize_page_chrome(None)
    eff_gutter = str(eff_chrome.get("gutter_color") or GUTTER_COLOR)

    x0, y0, x1, y1 = [int(v) for v in slot["bbox"]]
    pw = max(1, x1 - x0)
    ph = max(1, y1 - y0)
    cw, ch = canvas.size
    rgb_arr = np.asarray(fitted_im.convert("RGB"), dtype=np.uint8)
    if rgb_arr.shape[0] != ph or rgb_arr.shape[1] != pw:
        rgb_arr = cv2.resize(rgb_arr, (pw, ph), interpolation=cv2.INTER_LANCZOS4)

    # Rasterize the exact slot polygon in local (ph, pw) coordinates
    poly_mask = np.zeros((ph, pw), dtype=np.uint8)
    raw_poly = slot.get("polygon")
    if raw_poly and len(raw_poly) >= 3:
        base_poly = [(int(round(p[0])), int(round(p[1]))) for p in raw_poly]
        pts = np.asarray([[px - x0, py - y0] for px, py in base_poly], dtype=np.int32)
        cv2.fillPoly(poly_mask, [pts], 255)
    else:
        base_poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        poly_mask[:, :] = 255

    # Build foreground alpha mask (0..255) from explicit mask or Lab + saliency component isolation
    explicit_alpha: np.ndarray | None = None
    if mask_path and os.path.isfile(str(mask_path)):
        try:
            with Image.open(str(mask_path)) as mim:
                if mim.mode in ("RGBA", "LA", "PA"):
                    alpha_ch = np.asarray(
                        mim.getchannel("A").resize((pw, ph), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                    if int(alpha_ch.min()) < 250 and int(alpha_ch.max()) > 32:
                        explicit_alpha = alpha_ch
                if explicit_alpha is None:
                    explicit_alpha = np.asarray(
                        mim.convert("L").resize((pw, ph), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
        except Exception:
            explicit_alpha = None

    bwidth = max(1, min(12, int(eff_chrome.get("border_width") or 4)))
    border_cover = max(8, bwidth + 6)
    max_ext = int(round(14 + 26 * eff_strength))  # 20..40px recessed gutter reveal

    prepared_edges: dict[str, dict[str, Any]] = {}

    for edge in valid_edges:
        # Keep pop-outs inside page safe bounds (below header y=55, inside outer trim)
        if edge == "top" and y0 < 60:
            continue
        if edge == "bottom" and y1 > ch - 14:
            continue
        if edge == "left" and x0 < 14:
            continue
        if edge == "right" and x1 > cw - 14:
            continue

        dim_limit = (ph // 3) if edge in {"top", "bottom"} else (pw // 3)
        ext = min(max_ext, max(0, dim_limit - border_cover))
        if ext < 8:
            continue

        band = min(max(ext + 28, 56), dim_limit)
        if band < ext + 6:
            continue

        # Extract border-aligned strip of shape (band, span, 3) where row 0 is ALWAYS
        # the outer polygon edge (exact native fitted_im pixel) and row band-1 is inward.
        if edge == "top":
            valid_span = np.any(poly_mask > 0, axis=0)
            if not np.any(valid_span):
                continue
            edge_pos = np.argmax(poly_mask > 0, axis=0)
            span_idx = np.arange(pw)[None, :]
            rows_in = np.clip(edge_pos[None, :] + np.arange(band)[:, None], 0, ph - 1)
            strip_rgb = rgb_arr[rows_in, span_idx, :]
            strip_mask = explicit_alpha[rows_in, span_idx] if explicit_alpha is not None else None
        elif edge == "bottom":
            valid_span = np.any(poly_mask > 0, axis=0)
            if not np.any(valid_span):
                continue
            edge_pos = (ph - 1) - np.argmax(poly_mask[::-1, :] > 0, axis=0)
            span_idx = np.arange(pw)[None, :]
            rows_in = np.clip(edge_pos[None, :] - np.arange(band)[:, None], 0, ph - 1)
            strip_rgb = rgb_arr[rows_in, span_idx, :]
            strip_mask = explicit_alpha[rows_in, span_idx] if explicit_alpha is not None else None
        elif edge == "left":
            valid_span = np.any(poly_mask > 0, axis=1)
            if not np.any(valid_span):
                continue
            edge_pos = np.argmax(poly_mask > 0, axis=1)
            span_idx = np.arange(ph)[None, :]
            cols_in = np.clip(edge_pos[None, :] + np.arange(band)[:, None], 0, pw - 1)
            strip_rgb = rgb_arr[span_idx, cols_in, :]
            strip_mask = explicit_alpha[span_idx, cols_in] if explicit_alpha is not None else None
        else:  # right
            valid_span = np.any(poly_mask > 0, axis=1)
            if not np.any(valid_span):
                continue
            edge_pos = (pw - 1) - np.argmax(poly_mask[:, ::-1] > 0, axis=1)
            span_idx = np.arange(ph)[None, :]
            cols_in = np.clip(edge_pos[None, :] - np.arange(band)[:, None], 0, pw - 1)
            strip_rgb = rgb_arr[span_idx, cols_in, :]
            strip_mask = explicit_alpha[span_idx, cols_in] if explicit_alpha is not None else None

        sh, sw = strip_rgb.shape[:2]
        if strip_mask is not None:
            fg_alpha = strip_mask.astype(np.float32) / 255.0
        else:
            lab = cv2.cvtColor(strip_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            c_h = max(4, min(14, sh // 3))
            c_w = max(4, min(20, sw // 6))
            # Outer corners along row 0..c_h sample backdrop around the breakout zone
            bg_samples = np.concatenate(
                [lab[:c_h, :c_w].reshape(-1, 3), lab[:c_h, sw - c_w :].reshape(-1, 3)],
                axis=0,
            )
            bg_med = np.median(bg_samples, axis=0)
            dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
            bg_spread = float(
                np.percentile(np.linalg.norm(bg_samples - bg_med[None, :], axis=1), 85)
            )
            thresh = max(18.0, float(np.percentile(dist, 55)), bg_spread * 1.15)
            binary = (dist >= thresh).astype(np.uint8)
            binary[:, ~valid_span] = 0
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

            num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            keep = np.zeros_like(binary, dtype=np.uint8)
            outer_reach = max(6, min(ext - 2, int(round(sh * 0.35))))
            valid_areas: list[int] = []
            all_frag_count = 0
            total_bin_area = int(np.count_nonzero(binary))

            for lbl in range(1, num_lbl):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area >= 35:
                    all_frag_count += 1
                comp_span = float(stats[lbl, cv2.CC_STAT_WIDTH])
                if area < 90 or comp_span < float(sw) * 0.04 or comp_span > float(sw) * 0.72:
                    continue
                comp_mask = labels == lbl
                touches_inner = bool(np.any(comp_mask[-3:, :])) and bool(np.any(comp_mask[ext:, :]))
                reaches_outer = int(np.count_nonzero(comp_mask[:outer_reach, :])) >= 20
                if touches_inner and reaches_outer:
                    keep[comp_mask] = 255
                    valid_areas.append(area)

            # Reject noisy multi-fragment textures (scattered sparks/gears/foliage) without a dominant silhouette
            if not valid_areas:
                continue
            if all_frag_count >= 10 and max(valid_areas) < 0.45 * max(1, total_bin_area):
                continue
            if int(np.count_nonzero(keep)) < 80:
                continue
            # Reject full-width scenery slabs occupying >72% of the outer breakout band
            outer_band_cov = int(np.count_nonzero(keep[:ext, :])) / float(max(1, ext * int(np.count_nonzero(valid_span))))
            if outer_band_cov > 0.72:
                continue

            # Crisp comic-ink cut-out silhouette: keep core opacity 1.0 with 1px edge anti-aliasing only
            eroded = cv2.erode(keep, np.ones((3, 3), dtype=np.uint8), iterations=1)
            blurred = cv2.GaussianBlur(keep.astype(np.float32) / 255.0, (3, 3), 0.7)
            fg_alpha = np.where(eroded > 0, 1.0, blurred)

        fg_alpha[:, ~valid_span] = 0.0

        k_len = min(sh, ext + border_cover)
        # Genuine, un-mirrored RGB and silhouette alpha from row 0 (outer edge) to k_len (past recessed ink border)
        out_rgb = strip_rgb[:k_len, :, :]
        out_alpha = fg_alpha[:k_len, :]
        alpha_u8 = np.clip(np.rint(out_alpha * 255.0), 0, 255).astype(np.uint8)
        if int(np.count_nonzero(alpha_u8[:ext, :] > 32)) < 60:
            continue

        valid_cols = np.where(valid_span)[0]
        if valid_cols.size == 0:
            continue
        k_idx = np.arange(k_len)[:, None]

        if edge == "top":
            min_ep = int(np.min(edge_pos[valid_cols]))
            max_ep = int(np.max(edge_pos[valid_cols]))
            patch_h = (max_ep - min_ep) + k_len
            patch_w = pw
            paste_x, paste_y = x0, y0 + min_ep
            patch_rgba = np.zeros((patch_h, patch_w, 4), dtype=np.uint8)
            dst_r = (edge_pos[valid_cols][None, :] - min_ep) + k_idx
            dst_c = np.broadcast_to(valid_cols[None, :], dst_r.shape)
            patch_rgba[dst_r, dst_c, :3] = out_rgb[:, valid_cols, :]
            patch_rgba[dst_r, dst_c, 3] = alpha_u8[:, valid_cols]
            if paste_y < 60:
                clip_rows = min(patch_h, 60 - paste_y)
                patch_rgba[:clip_rows, :, 3] = 0
        elif edge == "bottom":
            min_ep = int(np.min(edge_pos[valid_cols]))
            max_ep = int(np.max(edge_pos[valid_cols]))
            patch_h = (max_ep - min_ep) + k_len
            patch_w = pw
            paste_x, paste_y = x0, y0 + min_ep - (k_len - 1)
            patch_rgba = np.zeros((patch_h, patch_w, 4), dtype=np.uint8)
            dst_r = (edge_pos[valid_cols][None, :] - min_ep) + (k_len - 1) - k_idx
            dst_c = np.broadcast_to(valid_cols[None, :], dst_r.shape)
            patch_rgba[dst_r, dst_c, :3] = out_rgb[:, valid_cols, :]
            patch_rgba[dst_r, dst_c, 3] = alpha_u8[:, valid_cols]
            if paste_y + patch_h > ch - 14:
                overflow = (paste_y + patch_h) - (ch - 14)
                patch_rgba[max(0, patch_h - overflow) :, :, 3] = 0
        elif edge == "left":
            min_ep = int(np.min(edge_pos[valid_cols]))
            max_ep = int(np.max(edge_pos[valid_cols]))
            patch_h = ph
            patch_w = (max_ep - min_ep) + k_len
            paste_x, paste_y = x0 + min_ep, y0
            patch_rgba = np.zeros((patch_h, patch_w, 4), dtype=np.uint8)
            dst_c = (edge_pos[valid_cols][None, :] - min_ep) + k_idx
            dst_r = np.broadcast_to(valid_cols[None, :], dst_c.shape)
            patch_rgba[dst_r, dst_c, :3] = out_rgb[:, valid_cols, :]
            patch_rgba[dst_r, dst_c, 3] = alpha_u8[:, valid_cols]
            if paste_x < 14:
                clip_cols = min(patch_w, 14 - paste_x)
                patch_rgba[:, :clip_cols, 3] = 0
        else:  # right
            min_ep = int(np.min(edge_pos[valid_cols]))
            max_ep = int(np.max(edge_pos[valid_cols]))
            patch_h = ph
            patch_w = (max_ep - min_ep) + k_len
            paste_x, paste_y = x0 + min_ep - (k_len - 1), y0
            patch_rgba = np.zeros((patch_h, patch_w, 4), dtype=np.uint8)
            dst_c = (edge_pos[valid_cols][None, :] - min_ep) + (k_len - 1) - k_idx
            dst_r = np.broadcast_to(valid_cols[None, :], dst_c.shape)
            patch_rgba[dst_r, dst_c, :3] = out_rgb[:, valid_cols, :]
            patch_rgba[dst_r, dst_c, 3] = alpha_u8[:, valid_cols]
            if paste_x + patch_w > cw - 14:
                overflow = (paste_x + patch_w) - (cw - 14)
                patch_rgba[:, max(0, patch_w - overflow) :, 3] = 0

        final_active = int(np.count_nonzero(patch_rgba[:, :, 3] > 32))
        if final_active < 60:
            continue

        prepared_edges[edge] = {
            "ext": int(ext),
            "paste_x": int(paste_x),
            "paste_y": int(paste_y),
            "patch_w": int(patch_w),
            "patch_h": int(patch_h),
            "patch_rgba": patch_rgba,
            "active_pixels": final_active,
        }

    if not prepared_edges:
        return []

    # Step A: Construct recessed_poly and expose clean gutter_color band along recessed edges
    active_ext_map = {e: int(info["ext"]) for e, info in prepared_edges.items()}
    recessed_poly = _recess_polygon_edges(base_poly, active_ext_map)

    canvas_orig_mask = np.zeros((ch, cw), dtype=np.uint8)
    canvas_recess_mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillPoly(canvas_orig_mask, [np.asarray(base_poly, dtype=np.int32)], 255)
    cv2.fillPoly(canvas_recess_mask, [np.asarray(recessed_poly, dtype=np.int32)], 255)

    # Include outward cleanup along recessed edge segments so Pass 1A multi-rule border strokes disappear cleanly
    outward_pad = max(8, (bwidth // 2) + 5)
    cx_p = sum(p[0] for p in base_poly) / float(len(base_poly))
    cy_p = sum(p[1] for p in base_poly) / float(len(base_poly))
    n_p = len(base_poly)
    for i in range(n_p):
        p0 = base_poly[i]
        p1 = base_poly[(i + 1) % n_p]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            continue
        nx, ny = -dy / seg_len, dx / seg_len
        mx, my = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
        if nx * (cx_p - mx) + ny * (cy_p - my) < 0.0:
            nx, ny = -nx, -ny
        ox, oy = -nx, -ny
        if abs(oy) >= abs(ox):
            elabel = "top" if oy < 0.0 else "bottom"
        else:
            elabel = "left" if ox < 0.0 else "right"
        if elabel in active_ext_map:
            cv2.line(canvas_orig_mask, p0, p1, 255, thickness=outward_pad * 2 + 4)

    # Protect interior header bar and any neighboring base panels
    erase_mask = np.where((canvas_orig_mask > 0) & (canvas_recess_mask == 0), 255, 0).astype(np.uint8)
    erase_mask[:56, :] = 0
    if other_polygons:
        other_mask = np.zeros((ch, cw), dtype=np.uint8)
        for opoly in other_polygons:
            if opoly and len(opoly) >= 3:
                cv2.fillPoly(
                    other_mask,
                    [np.asarray([[int(round(p[0])), int(round(p[1]))] for p in opoly], dtype=np.int32)],
                    255,
                )
        erase_mask[other_mask > 0] = 0

    gutter_layer = Image.new("RGB", canvas.size, color=eff_gutter)
    erase_mask_im = Image.fromarray(erase_mask, mode="L")
    try:
        canvas.paste(gutter_layer, (0, 0), erase_mask_im)
    finally:
        gutter_layer.close()
        erase_mask_im.close()

    # Step B: Redraw full frame chrome on recessed_poly so corners and multi-rule styles stay crisp & closed
    draw = ImageDraw.Draw(canvas)
    _draw_panel_border_chrome(draw, recessed_poly, eff_chrome)

    # Step C: Composite ONLY genuine un-mirrored foreground silhouette pixels on top of exposed gutter & recessed frame
    applied: list[dict[str, Any]] = []
    for edge, info in prepared_edges.items():
        patch_im = Image.fromarray(info["patch_rgba"], mode="RGBA")
        try:
            canvas.paste(patch_im, (info["paste_x"], info["paste_y"]), patch_im)
        finally:
            patch_im.close()
        applied.append(
            {
                "slot_id": str(slot.get("slot_id") or pdata.get("slot_id") or ""),
                "edge": edge,
                "extension_px": info["ext"],
                "active_pixels": info["active_pixels"],
                "recessed": True,
                "bbox": [
                    info["paste_x"],
                    info["paste_y"],
                    info["paste_x"] + info["patch_w"],
                    info["paste_y"] + info["patch_h"],
                ],
            }
        )

    return applied


def render_koma_page(
    page_spec: dict[str, Any] | Page,
    output_path: str | Path,
    comic_title: str = "PANELPRESS",
    *,
    project_root: str | Path | None = None,
    metadata_out: dict[str, Any] | None = None,
    dialogue_font: str | None = None,
    sfx_font: str | None = None,
    title_font: str | None = None,
    render_mode: str = "color",
    reading_direction: str = "ltr",
    page_chrome: PageChromeConfig | dict[str, Any] | None = None,
    harmonize_tones: bool = True,
    cast_names: dict[str, str] | None = None,
) -> str:
    """
    Render a single 1280x1816 B5 portrait tankobon page (interior or Front/Back Cover).
    Pass 1A: Base non-inset panels (with optional page-level tone harmonization)
    Pass 1B: Floating inset panels (+6/+8 shadow + +8 matte)
    Pass 2: Captions, vertical manga speech balloons, SFX with eye/inset/cross-slot avoidance
    Pass 3: Cover masthead / dossier typography overlays + outer 3px trim frame.
    """
    proj_dir = Path(project_root) if project_root is not None else None
    if isinstance(page_spec, Page):
        spec_dict = page_model_to_koma_spec(page_spec, proj_dir, cast_names=cast_names)
    else:
        spec_dict = page_spec
    eff_cast_names = cast_names if cast_names is not None else spec_dict.get("cast_names")

    chrome = _normalize_page_chrome(page_chrome, render_mode=render_mode)
    raw_tpl = spec_dict.get("template_id") or spec_dict.get("koma_template") or "escalation_hero_insets"
    template_name = resolve_template_id(str(raw_tpl))
    template = KOMA_TEMPLATES[template_name]
    is_cover = bool(template.get("is_cover", False))
    cover_role = template.get("cover_role")
    cover_meta = (
        _resolve_cover_meta(
            spec_dict,
            comic_title,
            default_accent=str(chrome["header_accent_color"]),
            render_mode=render_mode,
        )
        if is_cover
        else {}
    )
    hide_inset = bool(cover_meta.get("hide_inset", False)) if is_cover else False

    slots = template["slots"]
    if "panels" in spec_dict and isinstance(spec_dict["panels"], list):
        panels = spec_dict["panels"]
    elif "slots" in spec_dict and isinstance(spec_dict["slots"], dict):
        panels = [spec_dict["slots"][sid] for sid in template["slot_ids"] if sid in spec_dict["slots"]]
    else:
        panels = []

    if len(panels) != len(slots):
        raise ValueError(
            f"Page {spec_dict.get('page_number')} template '{template_name}' expects "
            f"{len(slots)} panels, got {len(panels)}"
        )

    out_str = str(output_path)
    canvas = Image.new("RGB", (PAGE_W, PAGE_H), color=str(chrome["gutter_color"]))
    fitted_by_idx: dict[int, Image.Image] = {}
    crop_windows_by_idx: dict[int, tuple[float, float, float, float]] = {}
    harmonize_indices: list[int] = []
    try:
        draw = ImageDraw.Draw(canvas)

        is_bw_manga = str(render_mode or "color").strip().lower() == "bw_manga"
        if not is_cover:
            draw.rectangle(
                [0, 0, PAGE_W, 54],
                fill=str(chrome["header_bg_color"]),
            )
            draw.rectangle(
                [0, 52, PAGE_W, 55],
                fill=str(chrome["header_accent_color"]),
            )

            meta_font = get_comic_font(14, bold=True, font_id=dialogue_font)
            p_num = int(spec_dict.get("page_number", 1))
            scene_label = _normalize_interior_scene_label(
                spec_dict.get("scene_header"),
                spec_dict.get("page_title"),
                p_num,
            )
            folio_text = f"PAGE {p_num:02d}"
            fw = measure_text_width(meta_font, folio_text)
            folio_x = PAGE_W - 32 - fw

            raw_comic_title = sanitize_comic_text(comic_title).upper()
            max_title_budget = max(240.0, min(620.0, folio_x - 280.0))
            resolved_title_font = get_title_font(28, font_id=title_font)
            title_y = 12
            for cand_sz, cand_y in ((28, 12), (24, 14), (20, 16)):
                cf = get_title_font(cand_sz, font_id=title_font)
                if measure_text_width(cf, raw_comic_title) <= max_title_budget:
                    resolved_title_font = cf
                    title_y = cand_y
                    break
            else:
                resolved_title_font = get_title_font(20, font_id=title_font)
                title_y = 16
            fitted_title = _ellipsize_to_width(
                raw_comic_title, resolved_title_font, max_title_budget
            )
            title_w = measure_text_width(resolved_title_font, fitted_title)

            scene_x = max(220.0, 32.0 + title_w + 18.0)
            max_scene_w = max(80.0, folio_x - scene_x - 20.0)
            fitted_scene = _ellipsize_to_width(f"•  {scene_label}", meta_font, max_scene_w)

            draw.text(
                (32, title_y),
                fitted_title,
                font=resolved_title_font,
                fill="#FFFFFF" if is_bw_manga else str(chrome["header_accent_color"]),
            )
            if fitted_scene:
                draw.text(
                    (scene_x, 19),
                    fitted_scene,
                    font=meta_font,
                    fill="#E0E0E0" if is_bw_manga else "#dfe6e9",
                )
            draw.text(
                (folio_x, 19),
                folio_text,
                font=meta_font,
                fill="#D4D4D4" if is_bw_manga else "#00cec9",
            )

        # Fit raw panels first so page-level tone harmonization runs BEFORE physical print finishing
        eff_print_finish = str(chrome.get("print_finish") or "none")
        has_image_by_idx: dict[int, bool] = {}
        for idx, (slot, p_data) in enumerate(zip(slots, panels, strict=False)):
            if slot.get("is_inset", False) and hide_inset:
                continue
            fitted_im, cw, has_image = _fit_panel_for_slot(
                slot,
                p_data,
                render_mode="color" if not is_bw_manga else render_mode,
                print_finish=eff_print_finish if is_bw_manga else "none",
            )
            fitted_by_idx[idx] = fitted_im
            crop_windows_by_idx[idx] = cw
            has_image_by_idx[idx] = has_image
            if has_image:
                harmonize_indices.append(idx)

        tone_harmonized = False
        is_monochrome_finish = eff_print_finish in ("bw_screentone", "sumie_ink_wash")
        if (
            harmonize_tones
            and not is_bw_manga
            and not is_monochrome_finish
            and len(harmonize_indices) >= 2
        ):
            harm_inputs = [fitted_by_idx[i] for i in harmonize_indices]
            harm_slot_ids = [str(slots[i].get("slot_id") or "") for i in harmonize_indices]
            harmonized_list = harmonize_page_panel_tones(harm_inputs, slot_ids=harm_slot_ids)
            for idx_i, new_im in zip(harmonize_indices, harmonized_list, strict=False):
                old_im = fitted_by_idx[idx_i]
                fitted_by_idx[idx_i] = new_im
                if old_im is not new_im:
                    old_im.close()
            tone_harmonized = True

        # Apply physical print/paper/press finishing AFTER tone harmonization so finishes stay crisp & exact
        if not is_bw_manga and eff_print_finish not in ("", "none", "auto"):
            for idx, (slot, p_data) in enumerate(zip(slots, panels, strict=False)):
                if idx not in fitted_by_idx or not has_image_by_idx.get(idx):
                    continue
                pdata_norm = normalize_panel_data(p_data)
                seed_key = str(pdata_norm.get("panel_id") or slot.get("slot_id") or "")
                old_im = fitted_by_idx[idx]
                finished_im = apply_style_print_finish(
                    old_im, eff_print_finish, seed_key=seed_key
                )
                fitted_by_idx[idx] = finished_im
                if old_im is not finished_im:
                    old_im.close()

        # Pass 1A: Base non-inset panels
        for idx, slot in enumerate(slots):
            if not slot.get("is_inset", False) and idx in fitted_by_idx:
                _paste_fitted_panel_onto_canvas(canvas, slot, fitted_by_idx[idx], chrome=chrome)

        # Pass 1C: Recessed-frame genuine-artwork foreground breakouts (on non-inset base panels,
        # before Pass 1B floating insets so floating insets always sit cleanly on top)
        breakouts_applied: list[dict[str, Any]] = []
        for idx, (slot, p_data) in enumerate(zip(slots, panels, strict=False)):
            if slot.get("is_inset", False):
                continue
            if idx not in fitted_by_idx or not has_image_by_idx.get(idx):
                continue
            other_base_polys = [
                sl["polygon"]
                for j, sl in enumerate(slots)
                if j != idx and not sl.get("is_inset", False) and sl.get("polygon")
            ]
            breakouts_applied.extend(
                _composite_panel_breakout(
                    canvas,
                    slot,
                    fitted_by_idx[idx],
                    p_data,
                    is_cover=is_cover,
                    chrome=chrome,
                    other_polygons=other_base_polys,
                )
            )

        # Pass 1B: Floating inset panels
        inset_matte_boxes: list[tuple[float, float, float, float]] = []
        for idx, slot in enumerate(slots):
            if slot.get("is_inset", False):
                if hide_inset or idx not in fitted_by_idx:
                    continue
                _paste_fitted_panel_onto_canvas(canvas, slot, fitted_by_idx[idx], chrome=chrome)
                ix0, iy0, ix1, iy1 = slot["bbox"]
                inset_matte_boxes.append(
                    (float(ix0 - 10), float(iy0 - 10), float(ix1 + 10), float(iy1 + 10))
                )

        cover_occluders: list[tuple[float, float, float, float]] = []
        if cover_role == "front":
            cover_occluders.extend(
                [
                    (24.0, 24.0, float(PAGE_W - 24), 296.0),
                    (24.0, 1590.0, float(PAGE_W - 24), 1792.0),
                ]
            )
        elif cover_role == "back":
            cover_occluders.extend(
                [
                    (0.0, 0.0, float(PAGE_W), 76.0),
                    (24.0, 1032.0, float(PAGE_W - 24), 1792.0),
                ]
            )

        # Pre-collect face/eye guards across all panels so cross-gutter balloons/SFX never cover a neighbor's face
        page_dynamic_cross = bool(spec_dict.get("dynamic_gutter_crossing", False)) and not is_cover
        eye_guards_by_idx: dict[int, list[tuple[float, float, float, float]]] = {}
        if page_dynamic_cross or any(
            any(
                isinstance(b, dict) and b.get("cross_gutter")
                for b in (normalize_panel_data(p).get("dialogue") or [])
            )
            or any(
                isinstance(sx, dict) and sx.get("cross_gutter")
                for sx in (normalize_panel_data(p).get("sfx") or [])
            )
            for p in panels
        ):
            from panelpress.compositor.lettering import detect_face_and_eye_regions

            for idx_e, (sl_e, pd_e) in enumerate(zip(slots, panels, strict=False)):
                if idx_e not in fitted_by_idx:
                    continue
                cw_e = crop_windows_by_idx.get(idx_e, (0.0, 0.0, 1.0, 1.0))
                lp_e = remap_panel_faces_for_crop(pd_e, cw_e) if cw_e != (0.0, 0.0, 1.0, 1.0) else pd_e
                fi_e = detect_face_and_eye_regions(fitted_by_idx[idx_e], normalize_panel_data(lp_e))
                ex0, ey0, ex1, ey1 = sl_e["bbox"]
                epw, eph = ex1 - ex0, ey1 - ey0
                guards_e: list[tuple[float, float, float, float]] = []
                for eb in fi_e.get("all_eye_band_bboxes") or (
                    [fi_e["eye_band_bbox"]] if fi_e.get("eye_band_bbox") is not None else []
                ):
                    guards_e.append(
                        (
                            ex0 + eb[0] * epw - 6.0,
                            ey0 + eb[1] * eph - 8.0,
                            ex0 + eb[2] * epw + 6.0,
                            ey0 + eb[3] * eph + 8.0,
                        )
                    )
                eye_guards_by_idx[idx_e] = guards_e

        # Pass 2: Lettering
        page_placed_canvas_boxes: list[tuple[float, float, float, float]] = list(cover_occluders)
        panel_lettering_out: list[dict[str, Any]] = []
        norm_cover_tagline = (
            _normalize_cover_tagline(str(cover_meta.get("tagline") or ""))
            if (is_cover and cover_role == "front")
            else ""
        )
        for idx, (slot, p_data) in enumerate(zip(slots, panels, strict=False)):
            if slot.get("is_inset", False) and hide_inset:
                continue
            occluders = (
                list(cover_occluders)
                if slot.get("is_inset", False)
                else (inset_matte_boxes + cover_occluders)
            )
            neighbor_eyes = [
                g
                for other_idx, glist in eye_guards_by_idx.items()
                if other_idx != idx
                for g in glist
            ]
            cw = crop_windows_by_idx.get(idx, (0.0, 0.0, 1.0, 1.0))
            letter_pdata = (
                remap_panel_faces_for_crop(p_data, cw)
                if cw != (0.0, 0.0, 1.0, 1.0)
                else p_data
            )
            if (
                norm_cover_tagline
                and (idx == 0 or slot.get("slot_id") == "s1")
            ):
                dedup_pdata = dict(normalize_panel_data(letter_pdata))
                filtered_dlg: list[Any] = []
                for entry in dedup_pdata.get("dialogue") or []:
                    if isinstance(entry, dict):
                        spk_low = str(entry.get("speaker") or "").strip().lower()
                        if spk_low in ("caption", "narrator", "system"):
                            norm_cap = _normalize_cover_tagline(str(entry.get("text") or ""))
                            if norm_cap and (
                                norm_cap == norm_cover_tagline
                                or (
                                    len(norm_cap) >= 12
                                    and (
                                        norm_cap in norm_cover_tagline
                                        or norm_cover_tagline in norm_cap
                                    )
                                )
                            ):
                                continue
                    filtered_dlg.append(entry)
                dedup_pdata["dialogue"] = filtered_dlg
                letter_pdata = dedup_pdata
            letter_res = render_panel_lettering(
                canvas,
                slot,
                letter_pdata,
                slot_rgb_override=fitted_by_idx.get(idx),
                occluding_canvas_boxes=occluders,
                page_placed_canvas_boxes=page_placed_canvas_boxes,
                dialogue_font=dialogue_font,
                sfx_font=sfx_font,
                reading_direction=reading_direction,
                render_mode=render_mode,
                accent_color=str(chrome["header_accent_color"]),
                cast_names=eff_cast_names if isinstance(eff_cast_names, dict) else None,
                dynamic_gutter_crossing=page_dynamic_cross,
                neighbor_eye_guards_canvas=neighbor_eyes,
            )
            if isinstance(p_data, dict) and letter_pdata is not p_data:
                p_data.update(letter_res)
            p_norm = normalize_panel_data(p_data)
            panel_lettering_out.append(
                {
                    "panel_id": p_norm.get("panel_id"),
                    "slot_id": slot.get("slot_id") or p_norm.get("slot_id"),
                    **letter_res,
                }
            )

        # Pass 3: Cover Overlays
        if cover_role == "front":
            render_front_cover_overlay(
                canvas,
                spec_dict,
                comic_title,
                dialogue_font=dialogue_font,
                title_font=title_font,
                render_mode=render_mode,
                default_accent=str(chrome["header_accent_color"]),
            )
        elif cover_role == "back":
            render_back_cover_overlay(
                canvas,
                spec_dict,
                comic_title,
                dialogue_font=dialogue_font,
                title_font=title_font,
                render_mode=render_mode,
                default_accent=str(chrome["header_accent_color"]),
                header_bg_color=str(chrome["header_bg_color"]),
            )

        # Outer [6, 6, PAGE_W - 6, PAGE_H - 6] trim border stays canonical INK_BORDER_COLOR
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([6, 6, PAGE_W - 6, PAGE_H - 6], outline=INK_BORDER_COLOR, width=3)

        out_dir = os.path.dirname(out_str)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        canvas.save(out_str, "PNG")

        if metadata_out is not None:
            metadata_out["template_id"] = template_name
            metadata_out["is_cover"] = is_cover
            metadata_out["hide_inset"] = hide_inset
            metadata_out["panel_count"] = len(panel_lettering_out)
            metadata_out["panel_lettering"] = panel_lettering_out
            metadata_out["page_chrome"] = chrome
            metadata_out["tone_harmonized"] = tone_harmonized
            metadata_out["print_finish"] = eff_print_finish
            metadata_out["dynamic_gutter_crossing"] = page_dynamic_cross
            metadata_out["breakouts_applied"] = breakouts_applied

        return out_str
    finally:
        for im in fitted_by_idx.values():
            im.close()
        canvas.close()
