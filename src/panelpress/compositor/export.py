"""Native 512x512 audit crop extraction, 5-column continuity sheets, 300 DPI Tankobon PDF, CBZ+ComicInfo.xml, and Webtoon vertical-scroll exports."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageOps

from panelpress.compositor.fonts import get_comic_font, get_title_font
from panelpress.compositor.lettering import render_panel_lettering
from panelpress.models import Page, ProjectState, Slot
from panelpress.project_store import resolve_safe_repo_path
from panelpress.templates_meta import (
    KOMA_TEMPLATES,
    is_hidden_cover_inset_slot,
    resolve_template_id,
    resolve_template_name,
)

_HEX_BG_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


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
            if sid in page.slots and not is_hidden_cover_inset_slot(page, sid)
        ]

    p_num = int(page.get("page_number") or 1)
    if isinstance(page.get("panels"), list):
        out: list[tuple[str, Slot | dict[str, Any]]] = []
        for idx, p in enumerate(page["panels"], start=1):
            if isinstance(p, Slot):
                sid_chk = p.slot_id
                pid = p.panel_id or f"p{p_num}_{p.slot_id}"
            else:
                sid_chk = str(p.get("slot_id") or f"s{idx}")
                pid = str(p.get("panel_id") or f"p{p_num}_{sid_chk}")
            if is_hidden_cover_inset_slot(page, sid_chk):
                continue
            out.append((pid, p))
        return out

    if isinstance(page.get("slots"), dict):
        tpl_id = resolve_template_name(page.get("template_id") or page.get("koma_template"))
        slot_ids = KOMA_TEMPLATES[tpl_id]["slot_ids"]
        out = []
        for sid in slot_ids:
            if sid in page["slots"] and not is_hidden_cover_inset_slot(page, sid):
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


def _parse_issue_number(project: ProjectState) -> str:
    if project.series_chapter_number and project.series_chapter_number > 1:
        return str(project.series_chapter_number)
    m = re.search(r"(\d+)", str(project.issue_badge or ""))
    if m:
        return str(int(m.group(1)))
    return str(project.series_chapter_number or 1)


def build_comic_info_xml(
    project: ProjectState,
    pages: Sequence[Page],
    page_dimensions: Sequence[tuple[int, int]],
    *,
    series: str | None = None,
    writer: str | None = None,
    publisher: str | None = None,
) -> str:
    """Build a ComicInfo v2.0 XML document compatible with Komga, Kavita, and iPad CBZ readers."""
    root = ET.Element(
        "ComicInfo",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xmlns:xsd": "http://www.w3.org/2001/XMLSchema",
        },
    )

    def _add_text(tag: str, val: str | None) -> None:
        cleaned = (val or "").strip()
        if cleaned:
            el = ET.SubElement(root, tag)
            el.text = cleaned

    front_cover_summary = ""
    for pg in pages:
        if pg.cover_meta and (pg.cover_meta.synopsis or "").strip():
            front_cover_summary = pg.cover_meta.synopsis.strip()
            break

    _add_text("Title", project.title)
    _add_text("Series", (series or "").strip() or project.title)
    _add_text("Number", _parse_issue_number(project))
    _add_text("Summary", (project.synopsis or "").strip() or front_cover_summary)
    _add_text("Writer", writer)
    _add_text("Publisher", (publisher or "").strip() or "PanelPress Studio")
    _add_text("Genre", project.style_preset)
    _add_text("PageCount", str(len(pages)))
    _add_text("Manga", "YesAndRightToLeft" if project.reading_direction == "rtl" else "No")
    _add_text("BlackAndWhite", "Yes" if project.render_mode == "bw_manga" else "No")
    if project.cast:
        _add_text("Characters", ", ".join(m.name for m in project.cast.values() if m.name))
    if project.locations:
        _add_text("Locations", ", ".join(loc.name for loc in project.locations.values() if loc.name))
    _add_text(
        "Notes",
        f"Exported by PanelPress Studio ({project.reading_direction.upper()}, {project.render_mode}).",
    )

    pages_el = ET.SubElement(root, "Pages")
    for idx, pg in enumerate(pages):
        tpl_meta = KOMA_TEMPLATES.get(resolve_template_id(pg.template_id), {})
        cover_role = tpl_meta.get("cover_role")
        if cover_role == "front":
            page_type = "FrontCover"
        elif cover_role == "back":
            page_type = "BackCover"
        else:
            page_type = "Story"
        attrs: dict[str, str] = {"Image": str(idx), "Type": page_type}
        if idx < len(page_dimensions):
            w, h = page_dimensions[idx]
            attrs["ImageWidth"] = str(int(w))
            attrs["ImageHeight"] = str(int(h))
        ET.SubElement(pages_el, "Page", attrs)

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="utf-8"?>\n{xml_body}\n'


def export_project_cbz(
    page_paths: Sequence[Path | str],
    out_cbz_path: Path | str,
    *,
    comic_info_xml: str,
) -> Path:
    """Package composited PNG pages + ComicInfo.xml into an atomic .cbz archive."""
    paths = [Path(p) for p in page_paths]
    if not paths:
        raise ValueError("Cannot export CBZ with 0 pages")
    for p in paths:
        if not p.is_file():
            raise ValueError(f"Page image not found for CBZ export: {p}")

    out_cbz = Path(out_cbz_path)
    out_cbz.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_cbz.stem}_", suffix=".cbz.tmp", dir=str(out_cbz.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, mode="w") as zf:
            zf.writestr("ComicInfo.xml", comic_info_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            for idx, p in enumerate(paths, start=1):
                zf.write(p, arcname=f"page_{idx:03d}.png", compress_type=zipfile.ZIP_STORED)
        os.replace(tmp_path, out_cbz)
        return out_cbz
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _ordered_page_slots_for_webtoon(
    page: Page,
    reading_direction: Literal["ltr", "rtl"],
) -> list[tuple[dict[str, Any], Slot]]:
    tpl_id = resolve_template_id(page.template_id)
    tpl_meta = KOMA_TEMPLATES.get(tpl_id, {})
    raw_slots = list(tpl_meta.get("slots") or [])
    if reading_direction == "rtl":
        base_slots = [s for s in raw_slots if not s.get("is_inset", False)]
        inset_slots = [s for s in raw_slots if s.get("is_inset", False)]
        bands: list[list[dict[str, Any]]] = []
        for s in sorted(base_slots, key=lambda x: (x["bbox"][1], -x["bbox"][0])):
            y0, y1 = s["bbox"][1], s["bbox"][3]
            placed = False
            for band in bands:
                by0 = min(item["bbox"][1] for item in band)
                by1 = max(item["bbox"][3] for item in band)
                overlap = max(0, min(y1, by1) - max(y0, by0))
                min_h = max(1, min(y1 - y0, by1 - by0))
                if overlap >= min_h * 0.35:
                    band.append(s)
                    placed = True
                    break
            if not placed:
                bands.append([s])
        bands.sort(key=lambda b: min(item["bbox"][1] for item in b))
        ordered_base: list[dict[str, Any]] = []
        for band in bands:
            band.sort(key=lambda item: -((item["bbox"][0] + item["bbox"][2]) * 0.5))
            ordered_base.extend(band)
        if not inset_slots or not ordered_base:
            inset_slots.sort(key=lambda item: (item["bbox"][1], -item["bbox"][0]))
            ordered_meta = ordered_base + inset_slots
        else:
            attached: dict[str, list[dict[str, Any]]] = {str(s["slot_id"]): [] for s in ordered_base}
            for ins in inset_slots:
                ix0, iy0, ix1, iy1 = ins["bbox"]
                icy = (iy0 + iy1) * 0.5
                best_parent = ordered_base[0]
                best_key: tuple[int, int] | None = None
                for base in ordered_base:
                    bx0, by0, bx1, by1 = base["bbox"]
                    inter = max(0, min(ix1, bx1) - max(ix0, bx0)) * max(0, min(iy1, by1) - max(iy0, by0))
                    bcy = (by0 + by1) * 0.5
                    key = (inter, -int(abs(icy - bcy)))
                    if best_key is None or key > best_key:
                        best_key = key
                        best_parent = base
                attached[str(best_parent["slot_id"])].append(ins)
            ordered_meta = []
            for base in ordered_base:
                ordered_meta.append(base)
                children = attached.get(str(base["slot_id"]), [])
                if children:
                    children.sort(key=lambda item: (item["bbox"][1], -item["bbox"][0]))
                    ordered_meta.extend(children)
    else:
        ordered_meta = raw_slots

    result: list[tuple[dict[str, Any], Slot]] = []
    for meta in ordered_meta:
        sid = str(meta.get("slot_id") or "")
        if sid in page.slots:
            result.append((meta, page.slots[sid]))
    return result


def _render_webtoon_panel_block(
    *,
    project: ProjectState,
    slot_meta: dict[str, Any],
    slot: Slot,
    panels_dir: Path,
    project_dir: Path,
    strip_width: int,
    margin_px: int,
    bg_color: str,
    border_color: str,
    border_width: int,
) -> Image.Image:
    inner_w = max(120, strip_width - 2 * margin_px)
    bx0, by0, bx1, by1 = [int(v) for v in slot_meta.get("bbox", (0, 0, 768, 768))]
    aspect = max(0.55, min(1.85, (by1 - by0) / max(1.0, float(bx1 - bx0))))
    inner_h = max(240, min(1160, int(round(inner_w * aspect))))

    pid = slot.panel_id or slot.slot_id
    panel_path = _resolve_panel_image_path(pid, slot, panels_dir, project_dir)
    if panel_path is not None and panel_path.is_file():
        with Image.open(panel_path) as raw_im:
            rgb = raw_im.convert("RGB")
            panel_im = ImageOps.fit(
                rgb,
                (inner_w, inner_h),
                method=Image.Resampling.LANCZOS,
                centering=tuple(slot.crop_center),
            )
            rgb.close()
    else:
        panel_im = Image.new("RGB", (inner_w, inner_h), color="#181B22")
        ph_draw = ImageDraw.Draw(panel_im)
        ph_font = get_comic_font(16, bold=True, font_id=project.dialogue_font)
        ph_draw.text((20, 20), f"PANEL {pid.upper()} (UNRENDERED)", font=ph_font, fill="#8C93A3")

    block_h = inner_h + 2 * border_width
    block = Image.new("RGB", (strip_width, block_h), color=bg_color)
    px0 = margin_px
    py0 = border_width
    block.paste(panel_im, (px0, py0))
    draw = ImageDraw.Draw(block)
    draw.rectangle(
        [px0 - border_width, py0 - border_width, px0 + inner_w + border_width - 1, py0 + inner_h + border_width - 1],
        outline=border_color,
        width=max(1, border_width),
    )

    rect_slot_meta = {
        "slot_id": slot.slot_id,
        "bbox": (px0, py0, px0 + inner_w, py0 + inner_h),
        "polygon": [
            (px0, py0),
            (px0 + inner_w, py0),
            (px0 + inner_w, py0 + inner_h),
            (px0, py0 + inner_h),
        ],
        "is_inset": False,
    }
    try:
        render_panel_lettering(
            block,
            rect_slot_meta,
            slot,
            slot_rgb_override=panel_im,
            dialogue_font=project.dialogue_font,
            sfx_font=project.sfx_font,
            reading_direction=project.reading_direction,
            render_mode=project.render_mode,
            accent_color=project.page_chrome.header_accent_color,
            cast_names={cid: m.name for cid, m in project.cast.items()},
        )
    finally:
        panel_im.close()
    return block


def export_project_webtoon(
    project: ProjectState,
    pages: Sequence[Page],
    composited_page_paths: Sequence[Path | str],
    out_slices_dir: Path | str,
    out_zip_path: Path | str,
    *,
    project_dir: Path | str,
    width: int = 800,
    slice_height: int = 1280,
    gap_px: int = 28,
    margin_px: int = 24,
    background: str = "#FFFFFF",
    mode: Literal["panels", "pages"] = "panels",
    include_covers: bool = True,
) -> dict[str, Any]:
    """
    Export comic as a Webtoon / Tapas vertical-scroll strip sliced to <= `slice_height`
    PNGs plus a bundled `.zip` with `manifest.json`.
    """
    if not pages:
        raise ValueError("Cannot export Webtoon strip with 0 pages")
    if width < 640 or width > 1280:
        raise ValueError(f"Webtoon strip width must be in [640, 1280], got {width}")
    if slice_height < 640 or slice_height > 2560:
        raise ValueError(f"Webtoon slice_height must be in [640, 2560], got {slice_height}")
    if gap_px < 0 or gap_px > 160:
        raise ValueError(f"Webtoon gap_px must be in [0, 160], got {gap_px}")
    max_margin = width // 4
    if margin_px < 0 or margin_px > max_margin:
        raise ValueError(f"Webtoon margin_px must be in [0, {max_margin}], got {margin_px}")
    bg_clean = str(background or "#FFFFFF").strip()
    if not _HEX_BG_RE.fullmatch(bg_clean):
        raise ValueError(f"Webtoon background must be #RRGGBB hex, got {background!r}")

    proj_root = Path(project_dir)
    panels_dir = proj_root / "panels"
    slices_dir = Path(out_slices_dir)
    slices_dir.mkdir(parents=True, exist_ok=True)
    for old_slice in slices_dir.glob("slice_*.png"):
        try:
            old_slice.unlink()
        except OSError:
            pass

    border_color = project.page_chrome.border_color or "#10131A"
    border_width = max(2, min(6, int(project.page_chrome.border_width or 4)))

    blocks: list[Image.Image] = []
    try:
        if mode == "pages":
            for idx, p_path in enumerate(composited_page_paths):
                if not include_covers and idx < len(pages):
                    tpl_meta = KOMA_TEMPLATES.get(resolve_template_id(pages[idx].template_id), {})
                    if tpl_meta.get("cover_role") in ("front", "back"):
                        continue
                with Image.open(p_path) as im:
                    rgb = im.convert("RGB")
                    new_h = max(1, int(round(rgb.height * (width / float(max(1, rgb.width))))))
                    blocks.append(rgb.resize((width, new_h), Image.Resampling.LANCZOS))
                    rgb.close()
        else:
            for idx, page in enumerate(pages):
                tpl_meta = KOMA_TEMPLATES.get(resolve_template_id(page.template_id), {})
                cover_role = tpl_meta.get("cover_role")
                if cover_role in ("front", "back"):
                    if include_covers and idx < len(composited_page_paths) and Path(composited_page_paths[idx]).is_file():
                        with Image.open(composited_page_paths[idx]) as cov_im:
                            rgb = cov_im.convert("RGB")
                            cov_h = max(1, int(round(rgb.height * (width / float(max(1, rgb.width))))))
                            blocks.append(rgb.resize((width, cov_h), Image.Resampling.LANCZOS))
                            rgb.close()
                    continue

                for slot_meta, slot in _ordered_page_slots_for_webtoon(page, project.reading_direction):
                    blocks.append(
                        _render_webtoon_panel_block(
                            project=project,
                            slot_meta=slot_meta,
                            slot=slot,
                            panels_dir=panels_dir,
                            project_dir=proj_root,
                            strip_width=width,
                            margin_px=margin_px,
                            bg_color=bg_clean,
                            border_color=border_color,
                            border_width=border_width,
                        )
                    )

        if not blocks:
            raise ValueError("No panels or pages available to compose Webtoon strip")

        # Panel-aware smart vertical slicing: never exceed slice_height; avoid splitting panels when possible.
        slice_images: list[Image.Image] = []
        current_parts: list[Image.Image] = []
        current_h = 0

        def _flush_current() -> None:
            nonlocal current_parts, current_h
            if not current_parts:
                return
            top_pad = gap_px // 2
            bot_pad = gap_px // 2
            total_h = min(slice_height, top_pad + current_h + bot_pad)
            canvas = Image.new("RGB", (width, max(1, total_h)), color=bg_clean)
            y = top_pad
            for part_idx, part in enumerate(current_parts):
                if part_idx > 0:
                    y += gap_px
                canvas.paste(part, (0, y))
                y += part.height
            slice_images.append(canvas)
            current_parts = []
            current_h = 0

        for blk in blocks:
            if blk.height + gap_px > slice_height:
                _flush_current()
                y_off = 0
                while y_off < blk.height:
                    chunk_h = min(slice_height, blk.height - y_off)
                    slice_images.append(blk.crop((0, y_off, width, y_off + chunk_h)))
                    y_off += chunk_h
                continue

            needed = blk.height if not current_parts else (gap_px + blk.height)
            if current_parts and (current_h + needed + gap_px > slice_height):
                _flush_current()
                needed = blk.height
            current_parts.append(blk)
            current_h += needed
        _flush_current()

        slice_paths: list[Path] = []
        slice_meta_list: list[dict[str, Any]] = []
        total_height = 0
        for s_idx, s_img in enumerate(slice_images, start=1):
            s_path = slices_dir / f"slice_{s_idx:03d}.png"
            s_img.save(s_path, "PNG")
            slice_paths.append(s_path)
            slice_meta_list.append(
                {
                    "index": s_idx,
                    "filename": s_path.name,
                    "width": s_img.width,
                    "height": s_img.height,
                }
            )
            total_height += s_img.height
            s_img.close()

        manifest = {
            "slug": project.slug,
            "title": project.title,
            "mode": mode,
            "reading_direction": project.reading_direction,
            "width": width,
            "slice_height_max": slice_height,
            "total_height": total_height,
            "slice_count": len(slice_paths),
            "slices": slice_meta_list,
        }

        zip_out = Path(out_zip_path)
        zip_out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{zip_out.stem}_", suffix=".zip.tmp", dir=str(zip_out.parent))
        os.close(fd)
        tmp_zip = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_zip, mode="w") as zf:
                zf.writestr(
                    "manifest.json",
                    json.dumps(manifest, indent=2).encode("utf-8"),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
                for s_path in slice_paths:
                    zf.write(s_path, arcname=s_path.name, compress_type=zipfile.ZIP_STORED)
            os.replace(tmp_zip, zip_out)
        finally:
            if tmp_zip.exists():
                try:
                    tmp_zip.unlink()
                except OSError:
                    pass

        return {
            "zip_path": zip_out,
            "slice_paths": slice_paths,
            "slice_count": len(slice_paths),
            "width": width,
            "slice_height": slice_height,
            "total_height": total_height,
            "manifest": manifest,
        }
    finally:
        for blk in blocks:
            blk.close()
