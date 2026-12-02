"""Native 512x512 audit crop extraction, 5-column continuity sheets, and 300 DPI Tankobon PDF export."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from panelpress.compositor.fonts import get_comic_font, get_title_font
from panelpress.models import Page, Slot
from panelpress.project_store import resolve_safe_repo_path
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_name


def extract_512_audit_crop(
    panel_path: Path | str,
    crop_center: tuple[float, float] | list[float] | None,
    out_path: Path | str,
) -> Path:
    """
    Extract a 100% native-resolution 512x512 audit crop centered around `crop_center`.
    Explicitly fails fast with ValueError when source dimensions are below 512x512.
    """
    src_path = Path(panel_path)
    dest_path = Path(out_path)
    cc = crop_center if (crop_center is not None and len(crop_center) >= 2) else (0.5, 0.35)
    cx_raw = float(cc[0])
    cy_raw = float(cc[1])
    if not (math.isfinite(cx_raw) and math.isfinite(cy_raw)):
        raise ValueError(f"crop_center coordinates must be finite, got {cc!r}")

    rgb: Image.Image | None = None
    crop: Image.Image | None = None
    try:
        with Image.open(src_path) as img:
            rgb = img.convert("RGB")
        w, h = rgb.size
        if w < 512 or h < 512:
            raise ValueError(
                f"Cannot extract 512x512 native audit crop from {w}x{h} image ({src_path}); "
                "minimum dimensions are 512x512"
            )
        cx_norm = max(0.0, min(1.0, cx_raw))
        cy_norm = max(0.0, min(1.0, cy_raw))
        cx = int(cx_norm * w)
        cy = int(cy_norm * h)
        x0 = max(0, min(w - 512, cx - 256))
        y0 = max(0, min(h - 512, cy - 256))
        crop = rgb.crop((x0, y0, x0 + 512, y0 + 512))
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dest_path, "PNG")
        return dest_path
    finally:
        if crop is not None:
            crop.close()
        if rgb is not None:
            rgb.close()


def _iter_page_slots(page: Page | dict[str, Any]) -> list[tuple[str, Slot | dict[str, Any]]]:
    if isinstance(page, Page):
        tpl_id = page.template_id
        slot_ids = KOMA_TEMPLATES[tpl_id]["slot_ids"]
        return [
            (page.slots[sid].panel_id or f"p{page.page_number}_{sid}", page.slots[sid])
            for sid in slot_ids
            if sid in page.slots
        ]

    p_num = int(page.get("page_number") or 1)
    if isinstance(page.get("panels"), list):
        out: list[tuple[str, Slot | dict[str, Any]]] = []
        for idx, p in enumerate(page["panels"], start=1):
            if isinstance(p, Slot):
                pid = p.panel_id or f"p{p_num}_{p.slot_id}"
            else:
                sid = str(p.get("slot_id") or f"s{idx}")
                pid = str(p.get("panel_id") or f"p{p_num}_{sid}")
            out.append((pid, p))
        return out

    if isinstance(page.get("slots"), dict):
        tpl_id = resolve_template_name(page.get("template_id") or page.get("koma_template"))
        slot_ids = KOMA_TEMPLATES[tpl_id]["slot_ids"]
        out = []
        for sid in slot_ids:
            if sid in page["slots"]:
                s_obj = page["slots"][sid]
                if isinstance(s_obj, Slot):
                    pid = s_obj.panel_id or f"p{p_num}_{sid}"
                else:
                    pid = str(s_obj.get("panel_id") or f"p{p_num}_{sid}")
                out.append((pid, s_obj))
        return out
    return []


def _resolve_panel_image_path(
    pid: str,
    slot_or_dict: Slot | dict[str, Any],
    panels_dir: Path,
    project_dir: Path | None,
) -> Path | None:
    if isinstance(slot_or_dict, Slot):
        active_render = None
        if slot_or_dict.active_render_id:
            active_render = next(
                (r for r in slot_or_dict.renders if r.render_id == slot_or_dict.active_render_id),
                None,
            )
        if active_render is None and slot_or_dict.renders:
            active_render = slot_or_dict.renders[-1]
        if active_render is not None and active_render.image_path:
            if project_dir is not None:
                cand = resolve_safe_repo_path(active_render.image_path, project_dir)
                if cand is not None and cand.is_file():
                    return cand
            raw_p = Path(active_render.image_path)
            if raw_p.is_file():
                return raw_p
            cand_in_dir = panels_dir / raw_p.name
            if cand_in_dir.is_file():
                return cand_in_dir
    else:
        raw_img = str(slot_or_dict.get("image_path") or "").strip()
        if raw_img:
            if project_dir is not None:
                cand = resolve_safe_repo_path(raw_img, project_dir)
                if cand is not None and cand.is_file():
                    return cand
            raw_p = Path(raw_img)
            if raw_p.is_file():
                return raw_p
            cand_in_dir = panels_dir / raw_p.name
            if cand_in_dir.is_file():
                return cand_in_dir

    fallback = panels_dir / f"panel_{pid}.png"
    return fallback if fallback.is_file() else None


def build_continuity_progression_sheet(
    pages: Sequence[Page | dict[str, Any]],
    title: str,
    panels_dir: Path | str,
    out_path: Path | str,
    *,
    project_dir: Path | str | None = None,
    dialogue_font: str | None = None,
    title_font: str | None = None,
) -> Path:
    """
    Build a 5-column Multi-Scene Continuity Progression Sheet showing all rendered panels
    across the project's pages while preserving fixed positional slots for unrendered panels.
    """
    p_dir = Path(panels_dir)
    proj_root = Path(project_dir) if project_dir is not None else None
    dest_path = Path(out_path)

    page_slots = [_iter_page_slots(pg) for pg in pages]
    total_panels = sum(len(items) for items in page_slots)
    cols = 5
    rows = max(1, math.ceil(max(1, total_panels) / cols))
    tw, th = 280, 320
    header_h = 64

    sheet = Image.new("RGB", (cols * tw, header_h + rows * th), color="#0d1017")
    try:
        draw = ImageDraw.Draw(sheet)
        resolved_title_font = get_title_font(28, font_id=title_font)
        label_font = get_comic_font(12, bold=True, font_id=dialogue_font)

        draw.text(
            (20, 16),
            f"{str(title or 'PANELPRESS').upper()} • {total_panels}-PANEL CONTINUITY PROGRESSION SHEET",
            font=resolved_title_font,
            fill="#E5484D",
        )

        idx = 0
        for items in page_slots:
            for pid, slot_obj in items:
                p_path = _resolve_panel_image_path(pid, slot_obj, p_dir, proj_root)
                if p_path is None or not p_path.is_file():
                    idx += 1
                    continue
                r = idx // cols
                c = idx % cols
                x0 = c * tw
                y0 = header_h + r * th

                rgb: Image.Image | None = None
                try:
                    with Image.open(p_path) as im:
                        rgb = im.convert("RGB")
                    rgb.thumbnail((tw - 16, th - 44), Image.Resampling.LANCZOS)
                    px = x0 + (tw - rgb.width) // 2
                    py = y0 + 6 + (th - 44 - rgb.height) // 2
                    sheet.paste(rgb, (px, py))
                finally:
                    if rgb is not None:
                        rgb.close()

                if isinstance(slot_obj, Slot):
                    trans = slot_obj.shot_scale
                    cid = slot_obj.panel_type
                else:
                    trans = str(slot_obj.get("transition_type") or slot_obj.get("shot_scale") or "action")
                    cid = str(slot_obj.get("character_id") or slot_obj.get("panel_type") or "char")
                label = f"{pid.upper()} [{cid} | {trans}]"
                draw.text((x0 + 10, y0 + th - 28), label, font=label_font, fill="#00cec9")
                idx += 1

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(dest_path, "PNG")
        return dest_path
    finally:
        sheet.close()


def export_project_pdf(
    page_paths: Sequence[Path | str],
    out_pdf_path: Path | str,
) -> Path:
    """Compile composited B5 page PNGs into a 300.0 DPI multi-page Tankobon PDF."""
    paths = [Path(p) for p in page_paths]
    if not paths:
        raise ValueError("Cannot compile PDF with 0 pages")

    out_pdf = Path(out_pdf_path)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    pil_pages: list[Image.Image] = []
    try:
        for p in paths:
            with Image.open(p) as src_im:
                pil_pages.append(src_im.convert("RGB"))
        pil_pages[0].save(
            str(out_pdf),
            save_all=True,
            append_images=pil_pages[1:],
            resolution=300.0,
        )
        return out_pdf
    finally:
        for im in pil_pages:
            im.close()
