"""Koma-Wari B5 Dynamic Portrait Page Compositor (1280x1816, 3-pass rendering + tankobon covers)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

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
from panelpress.models import CoverMeta, Page, Slot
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


def render_koma_panel_onto_canvas(
    canvas: Image.Image,
    slot: dict[str, Any],
    panel_data: dict[str, Any] | Slot,
    *,
    crop_window_out: list[tuple[float, float, float, float]] | None = None,
    render_mode: str = "color",
) -> Image.Image:
    """
    Render a single panel (base polygon or floating inset) onto the 1280x1816 page canvas
    without aspect-ratio distortion, returning the fitted slot RGB image.
    """
    pdata = normalize_panel_data(panel_data)
    x0, y0, x1, y1 = slot["bbox"]
    bw = x1 - x0
    bh = y1 - y0
    poly = [tuple(pt) for pt in slot["polygon"]]
    is_inset = bool(slot.get("is_inset", False))

    img_path = pdata.get("image_path")
    raw_cc = pdata.get("crop_center") or [0.5, 0.35]
    crop_center = (float(raw_cc[0]), float(raw_cc[1]))
    crop_window = (0.0, 0.0, 1.0, 1.0)

    if img_path and os.path.exists(str(img_path)):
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

    if str(render_mode or "color").strip().lower() == "bw_manga":
        graded = apply_bw_manga_panel_grade(fitted)
        fitted.close()
        fitted = graded

    if crop_window_out is not None:
        crop_window_out.append(crop_window)

    draw = ImageDraw.Draw(canvas)
    if is_inset:
        shadow_poly = [(px + 6, py + 8) for px, py in expand_polygon(poly, 6)]
        draw.polygon(shadow_poly, fill="#090b10")
        matte_poly = expand_polygon(poly, 8)
        draw.polygon(matte_poly, fill=GUTTER_COLOR)

    layer = Image.new("RGB", canvas.size, color=GUTTER_COLOR)
    mask = Image.new("L", canvas.size, 0)
    try:
        layer.paste(fitted, (x0, y0))
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.polygon(poly, fill=255)
        canvas.paste(layer, (0, 0), mask)
    finally:
        layer.close()
        mask.close()

    draw.polygon(poly, outline=INK_BORDER_COLOR, width=4)
    return fitted


def page_model_to_koma_spec(
    page: Page,
    project_dir: Path | None = None,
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
        panels.append(pdata)

    return {
        "page_number": page.page_number,
        "koma_template": tpl_id,
        "template_id": tpl_id,
        "scene_header": page.scene_header,
        "cover_meta": page.cover_meta.model_dump(mode="python") if page.cover_meta else None,
        "panels": panels,
    }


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


def _resolve_cover_meta(page_spec: dict[str, Any], comic_title: str) -> dict[str, Any]:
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

    raw_accent = _pick("accent_color", "#E5484D")
    if not (raw_accent.startswith("#") and len(raw_accent) in (4, 7)):
        raw_accent = "#E5484D"

    hide_inset_raw = meta.get("hide_inset", page_spec.get("hide_inset", False))
    hide_inset = (
        bool(hide_inset_raw)
        if not isinstance(hide_inset_raw, str)
        else hide_inset_raw.strip().lower() in ("1", "true", "yes")
    )

    scene_hdr = str(page_spec.get("scene_header", "") or "").strip()
    default_sub = scene_hdr if scene_hdr and not scene_hdr.upper().startswith("PAGE ") else ""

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
) -> None:
    """
    Render Tankobon Front Cover masthead typography, issue badge, optional tagline, and credits
    with smooth alpha-gradient canopies while preserving the central hero zone.
    """
    meta = _resolve_cover_meta(page_spec, comic_title)
    accent_rgb = _hex_to_rgb(meta["accent_color"])

    overlay = Image.new("RGBA", (PAGE_W, PAGE_H), (0, 0, 0, 0))
    canvas_rgba: Image.Image | None = None
    composited: Image.Image | None = None
    composited_rgb: Image.Image | None = None
    try:
        odraw = ImageDraw.Draw(overlay)

        odraw.rectangle([24, 24, PAGE_W - 24, 86], fill=(12, 15, 24, 248))
        top_y0, top_y1 = 86, 344
        for y in range(top_y0, top_y1):
            t = (y - top_y0) / max(1.0, float(top_y1 - top_y0))
            alpha = int(round(228 * ((1.0 - t) ** 1.45)))
            if alpha > 0:
                odraw.line([(24, y), (PAGE_W - 24, y)], fill=(12, 15, 24, alpha))

        bot_y0, bot_y1 = 1520, 1718
        for y in range(bot_y0, bot_y1):
            t = (y - bot_y0) / max(1.0, float(bot_y1 - bot_y0))
            alpha = int(round(236 * (t ** 1.35)))
            if alpha > 0:
                odraw.line([(24, y), (PAGE_W - 24, y)], fill=(10, 13, 21, alpha))
        odraw.rectangle([24, 1718, PAGE_W - 24, 1792], fill=(10, 13, 21, 248))

        odraw.rectangle([48, 44, 420, 50], fill=(*accent_rgb, 255))
        eyebrow_font = get_comic_font(15, bold=True, font_id=dialogue_font)
        odraw.text(
            (48, 58),
            "PANELPRESS  //  TANKOBON EDITION",
            font=eyebrow_font,
            fill=(223, 230, 233, 240),
        )

        badge_text = sanitize_comic_text(meta["issue_badge"]).upper()
        badge_font = get_comic_font(18, bold=True, font_id=dialogue_font)
        bw = int(measure_text_width(badge_font, badge_text)) + 36
        bx1 = PAGE_W - 48
        bx0 = bx1 - max(136, bw)
        odraw.rounded_rectangle(
            [bx0, 42, bx1, 84],
            radius=8,
            fill=(16, 19, 29, 238),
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
                odraw.text((48 + dx, cur_y + dy), line, font=chosen_font, fill=(8, 10, 16, 235))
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
                    fill=(16, 20, 32, 224),
                    outline=(*accent_rgb, 220),
                    width=2,
                )
                odraw.rectangle([48, cur_y + 8, 56, cur_y + 8 + pill_h], fill=(*accent_rgb, 255))
                for idx, sline in enumerate(sub_lines):
                    odraw.text(
                        (66, cur_y + 15 + idx * 26),
                        sline,
                        font=sub_font,
                        fill=(245, 246, 250, 255),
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
                    fill=(12, 16, 26, 246),
                    outline=(68, 78, 104, 230),
                    width=2,
                )
                odraw.rectangle([48, card_y0, 56, card_y1], fill=(*accent_rgb, 255))
                for idx, tline in enumerate(tag_lines):
                    odraw.text(
                        (68, card_y0 + 9 + idx * 26),
                        tline,
                        font=tag_font,
                        fill=(245, 246, 250, 255),
                    )

        odraw.line([(48, 1726), (PAGE_W - 48, 1726)], fill=(*accent_rgb, 235), width=3)
        cred_font = get_comic_font(15, bold=True, font_id=dialogue_font)
        is_bw = str(render_mode or "color").strip().lower() == "bw_manga"
        ed_mark = "B&W MANGA B5" if is_bw else "FULL-COLOR B5"
        em_w = int(measure_text_width(cred_font, ed_mark))
        credits_text = _ellipsize_to_width(
            meta["credits"].upper(), cred_font, max(200, PAGE_W - 120 - em_w)
        )
        odraw.text((48, 1742), credits_text, font=cred_font, fill=(223, 230, 233, 245))
        ed_fill = (223, 230, 233, 245) if is_bw else (0, 206, 201, 245)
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


def render_back_cover_overlay(
    canvas: Image.Image,
    page_spec: dict[str, Any],
    comic_title: str,
    *,
    dialogue_font: str | None = None,
    title_font: str | None = None,
) -> None:
    """
    Render Tankobon Back Cover & Dossier layout: top classification header, synopsis card,
    2-column dossier metadata table, and colophon + vector ISBN barcode footer.
    """
    meta = _resolve_cover_meta(page_spec, comic_title)
    accent_rgb = _hex_to_rgb(meta["accent_color"])
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, PAGE_W, 70], fill=HEADER_BG_COLOR)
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
    draw.text((PAGE_W - 36 - bw, 25), badge_str, font=hdr_meta_font, fill="#00cec9")

    syn_x0 = 36
    syn_x1 = (PAGE_W - 36) if meta["hide_inset"] else 798
    syn_y0, syn_y1 = 1042, 1334
    draw.rounded_rectangle(
        [syn_x0, syn_y0, syn_x1, syn_y1],
        radius=10,
        fill="#121622",
        outline="#2d364d",
        width=2,
    )
    draw.rectangle([syn_x0, syn_y0, syn_x0 + 8, syn_y1], fill=meta["accent_color"])

    eyebrow_font = get_comic_font(15, bold=True, font_id=dialogue_font)
    body_font = get_comic_font(20, bold=False, font_id=dialogue_font)
    sub_hdr = sanitize_comic_text(meta["cover_subtitle"] or "STORY SYNOPSIS").upper()
    draw.text((syn_x0 + 24, syn_y0 + 16), sub_hdr, font=eyebrow_font, fill=meta["accent_color"])
    draw.line([(syn_x0 + 24, syn_y0 + 40), (syn_x1 - 24, syn_y0 + 40)], fill="#262f45", width=2)

    syn_lines = _wrap_cover_text(
        meta["synopsis"], body_font, (syn_x1 - syn_x0) - 48, uppercase=False
    )[:8]
    for idx, sline in enumerate(syn_lines):
        draw.text((syn_x0 + 24, syn_y0 + 52 + idx * 28), sline, font=body_font, fill="#f1f2f6")

    dos_x0, dos_y0, dos_x1, dos_y1 = 36, 1352, PAGE_W - 36, 1674
    draw.rounded_rectangle(
        [dos_x0, dos_y0, dos_x1, dos_y1],
        radius=10,
        fill="#10141f",
        outline="#2d364d",
        width=2,
    )
    draw.rounded_rectangle([dos_x0, dos_y0, dos_x1, dos_y0 + 48], radius=10, fill="#181f30")
    draw.rectangle([dos_x0, dos_y0 + 38, dos_x1, dos_y0 + 48], fill="#181f30")
    draw.line([(dos_x0, dos_y0 + 48), (dos_x1, dos_y0 + 48)], fill=meta["accent_color"], width=2)

    subj_font = get_comic_font(16, bold=True, font_id=dialogue_font)
    subj_text = _ellipsize_to_width(
        meta["dossier_subject"].upper(), subj_font, (dos_x1 - dos_x0) - 44
    )
    draw.text((dos_x0 + 22, dos_y0 + 14), subj_text, font=subj_font, fill="#00cec9")

    rows = meta["dossier_fields"]
    col_w = (dos_x1 - dos_x0 - 56) // 2
    lbl_font = get_comic_font(13, bold=True, font_id=dialogue_font)
    val_font = get_comic_font(17, bold=True, font_id=dialogue_font)
    for idx, (label, value) in enumerate(rows[:6]):
        col = idx % 2
        row = idx // 2
        cx0 = dos_x0 + 22 + col * (col_w + 20)
        cy0 = dos_y0 + 64 + row * 82
        draw.rounded_rectangle(
            [cx0, cy0, cx0 + col_w, cy0 + 68],
            radius=6,
            fill="#151b29",
            outline="#252e44",
            width=1,
        )
        draw.rectangle(
            [cx0, cy0, cx0 + 4, cy0 + 68],
            fill=f"#{accent_rgb[0]:02x}{accent_rgb[1]:02x}{accent_rgb[2]:02x}",
        )
        draw.text((cx0 + 14, cy0 + 9), label[:34], font=lbl_font, fill="#95a5a6")
        val_lines = _wrap_cover_text(value, val_font, col_w - 26, uppercase=False)
        val_display = val_lines[0] if val_lines else "--"
        draw.text((cx0 + 14, cy0 + 31), val_display, font=val_font, fill="#f5f6fa")

    col_y0, col_y1 = 1690, 1786
    draw.rounded_rectangle(
        [36, col_y0, PAGE_W - 36, col_y1],
        radius=8,
        fill="#0d1018",
        outline="#232a3d",
        width=2,
    )
    col_font = get_comic_font(14, bold=True, font_id=dialogue_font)
    col_lines = _wrap_cover_text(meta["colophon"], col_font, 880, uppercase=True)[:2]
    for idx, cline in enumerate(col_lines):
        draw.text((56, col_y0 + 22 + idx * 24), cline, font=col_font, fill="#b2bec3")

    bc_x0, bc_y0, bc_x1, bc_y1 = 968, col_y0 + 10, PAGE_W - 52, col_y1 - 10
    draw.rounded_rectangle(
        [bc_x0, bc_y0, bc_x1, bc_y1],
        radius=4,
        fill="#f5f6fa",
        outline=INK_BORDER_COLOR,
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
            draw.rectangle([bar_x, bc_y0 + 8, bar_x + w, bc_y1 - 22], fill=INK_BORDER_COLOR)
        bar_x += w + gap
        i += 1
    bc_font = get_comic_font(11, bold=True, font_id=dialogue_font)
    cw = int(measure_text_width(bc_font, code_str))
    draw.text(
        (bc_x0 + max(8, ((bc_x1 - bc_x0) - cw) // 2), bc_y1 - 19),
        code_str,
        font=bc_font,
        fill=INK_BORDER_COLOR,
    )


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
) -> str:
    """
    Render a single 1280x1816 B5 portrait tankobon page (interior or Front/Back Cover).
    Pass 1A: Base non-inset panels
    Pass 1B: Floating inset panels (+6/+8 shadow + +8 matte)
    Pass 2: Captions, vertical manga speech balloons, SFX with eye/inset/cross-slot avoidance
    Pass 3: Cover masthead / dossier typography overlays + outer 3px trim frame.
    """
    proj_dir = Path(project_root) if project_root is not None else None
    if isinstance(page_spec, Page):
        spec_dict = page_model_to_koma_spec(page_spec, proj_dir)
    else:
        spec_dict = page_spec

    raw_tpl = spec_dict.get("template_id") or spec_dict.get("koma_template") or "escalation_hero_insets"
    template_name = resolve_template_id(str(raw_tpl))
    template = KOMA_TEMPLATES[template_name]
    is_cover = bool(template.get("is_cover", False))
    cover_role = template.get("cover_role")
    cover_meta = _resolve_cover_meta(spec_dict, comic_title) if is_cover else {}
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
    canvas = Image.new("RGB", (PAGE_W, PAGE_H), color=GUTTER_COLOR)
    fitted_by_idx: dict[int, Image.Image] = {}
    crop_windows_by_idx: dict[int, tuple[float, float, float, float]] = {}
    try:
        draw = ImageDraw.Draw(canvas)

        is_bw_manga = str(render_mode or "color").strip().lower() == "bw_manga"
        if not is_cover:
            draw.rectangle(
                [0, 0, PAGE_W, 54],
                fill="#141414" if is_bw_manga else HEADER_BG_COLOR,
            )
            draw.rectangle(
                [0, 52, PAGE_W, 55],
                fill="#E6E6E6" if is_bw_manga else "#E5484D",
            )

            meta_font = get_comic_font(14, bold=True, font_id=dialogue_font)
            p_num = int(spec_dict.get("page_number", 1))
            scene_label = sanitize_comic_text(
                spec_dict.get("scene_header")
                or spec_dict.get("page_title")
                or f"PAGE {p_num}"
            ).upper()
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
                fill="#FFFFFF" if is_bw_manga else "#E5484D",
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

        # Pass 1A: Base non-inset panels
        for idx, (slot, p_data) in enumerate(zip(slots, panels, strict=False)):
            if not slot.get("is_inset", False):
                cw_box: list[tuple[float, float, float, float]] = []
                fitted_by_idx[idx] = render_koma_panel_onto_canvas(
                    canvas, slot, p_data, crop_window_out=cw_box, render_mode=render_mode
                )
                if cw_box:
                    crop_windows_by_idx[idx] = cw_box[0]

        # Pass 1B: Floating inset panels
        inset_matte_boxes: list[tuple[float, float, float, float]] = []
        for idx, (slot, p_data) in enumerate(zip(slots, panels, strict=False)):
            if slot.get("is_inset", False):
                if hide_inset:
                    continue
                cw_box = []
                fitted_by_idx[idx] = render_koma_panel_onto_canvas(
                    canvas, slot, p_data, crop_window_out=cw_box, render_mode=render_mode
                )
                if cw_box:
                    crop_windows_by_idx[idx] = cw_box[0]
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

        # Pass 2: Lettering
        page_placed_canvas_boxes: list[tuple[float, float, float, float]] = list(cover_occluders)
        panel_lettering_out: list[dict[str, Any]] = []
        for idx, (slot, p_data) in enumerate(zip(slots, panels, strict=False)):
            if slot.get("is_inset", False) and hide_inset:
                continue
            occluders = (
                list(cover_occluders)
                if slot.get("is_inset", False)
                else (inset_matte_boxes + cover_occluders)
            )
            cw = crop_windows_by_idx.get(idx, (0.0, 0.0, 1.0, 1.0))
            letter_pdata = (
                remap_panel_faces_for_crop(p_data, cw)
                if cw != (0.0, 0.0, 1.0, 1.0)
                else p_data
            )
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
            )
        elif cover_role == "back":
            render_back_cover_overlay(
                canvas,
                spec_dict,
                comic_title,
                dialogue_font=dialogue_font,
                title_font=title_font,
            )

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

        return out_str
    finally:
        for im in fitted_by_idx.values():
            im.close()
        canvas.close()
