"""Koma-Wari comic lettering engine: 6-tier face/eye detection, collision-free balloon placement, captions & SFX."""

from __future__ import annotations

import math
import os
import re
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from panelpress.compositor.fonts import (
    get_comic_font,
    get_sfx_font,
    measure_text_width,
)
from panelpress.models import Balloon, Caption, SfxItem, Slot
from panelpress.templates_meta import INK_BORDER_COLOR

_SFX_PAREN_QUALIFIER_RE = re.compile(r"\s*\([^)]{1,40}\)")
_STAGE_CUE_KEYWORDS = (
    r"whispering|whispers|softly|quietly|hushed|mutters?|muttering|"
    r"shouting|shouts|yelling|yells|screaming|screams|roars?|"
    r"thinking|inner\s+voice|to\s+(?:self|himself|herself|themselves)|"
    r"panting|breathless|urgently|rushing|gasps?|gasping|laughs?|laughing|"
    r"chuckles?|sighs?|sighing|slowly|sarcastically|dryly|trembling|nervously"
)
_STAGE_CUE_RE = re.compile(
    rf"(?:^|\s)(?:\(({_STAGE_CUE_KEYWORDS})\)|\[({_STAGE_CUE_KEYWORDS})\])\s*",
    re.IGNORECASE,
)


def parse_dialogue_stage_cues(
    text: str,
    explicit_style: str = "speech",
) -> tuple[str, str, float]:
    """
    Extract parenthetical or bracketed stage directions from dialogue so neither comic
    balloons nor TTS render/speak them verbatim, infer expressive delivery style when the
    balloon style is default `speech`, and compute an expressive prosody speed multiplier.
    Returns `(clean_text, effective_style, prosody_speed_mult)`.
    """
    raw = str(text or "").strip()
    norm_style = str(explicit_style or "speech").strip().lower()
    if norm_style not in {"speech", "whisper", "shout", "thought"}:
        norm_style = "speech"
    if not raw:
        return "", norm_style, 1.0

    cues: list[str] = [
        (m.group(1) or m.group(2) or "").strip().lower()
        for m in _STAGE_CUE_RE.finditer(raw)
    ]
    cleaned = _STAGE_CUE_RE.sub(" ", raw)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if not cleaned:
        cleaned = raw

    inferred_style = norm_style
    speed_mult = 1.0
    if cues:
        cue_blob = " ".join(cues)
        if norm_style == "speech":
            if any(k in cue_blob for k in ("whisper", "softly", "quietly", "hushed", "mutter")):
                inferred_style = "whisper"
            elif any(k in cue_blob for k in ("shout", "yell", "scream", "roar")):
                inferred_style = "shout"
            elif any(k in cue_blob for k in ("think", "inner", "to self", "to himself", "to herself")):
                inferred_style = "thought"
        if any(k in cue_blob for k in ("panting", "breathless", "urgently", "rushing", "gasp")):
            speed_mult *= 1.07
        elif any(k in cue_blob for k in ("slowly", "sigh", "trembling")):
            speed_mult *= 0.93

    if "?!" in cleaned or "!?" in cleaned:
        speed_mult *= 1.04
    elif cleaned.endswith("...") and inferred_style != "shout":
        speed_mult *= 0.95

    speed_mult = round(max(0.84, min(1.18, speed_mult)), 3)
    return cleaned, inferred_style, speed_mult
_MD_BOLD_RE = re.compile(r"(?<!\*)\*\*(?!\s)([^\s*](?:[^*\n]*?[^\s*])?)\*\*(?!\*)")
_MD_ITALIC_STAR_RE = re.compile(r"(?<![\w*])\*(?!\s)([^\s*](?:[^*\n]*?[^\s*])?)\*(?![\w*])")
_MD_BOLD_UNDER_RE = re.compile(r"(?<![\w_])__(?!\s)([^\s_](?:[^_\n]*?[^\s_])?)__(?![\w_])")
_MD_ITALIC_UNDER_RE = re.compile(r"(?<![\w_])_(?!\s)([^\s_](?:[^_\n]*?[^\s_])?)_(?![\w_])")


def sanitize_comic_text(text: str) -> str:
    """Sanitize characters not supported by comic fonts and strip markdown emphasis (*italic* / **bold**)."""
    cleaned = (
        str(text or "")
        .replace("♥", "!")
        .replace("♡", "!")
        .replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
    )
    cleaned = _MD_BOLD_RE.sub(r"\1", cleaned)
    cleaned = _MD_ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _MD_BOLD_UNDER_RE.sub(r"\1", cleaned)
    cleaned = _MD_ITALIC_UNDER_RE.sub(r"\1", cleaned)
    return cleaned


def normalize_sfx_text(text: str) -> str:
    """Strip parenthetical descriptors like '(wind)' and stars, returning clean uppercase SFX."""
    cleaned = _SFX_PAREN_QUALIFIER_RE.sub("", sanitize_comic_text(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip("*").strip().upper()
    return cleaned


def wrap_vertical_manga_text(
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_line_px: int,
) -> list[str]:
    """Wrap dialogue into narrow vertical manga balloon columns (short lines stacked tall)."""
    words = sanitize_comic_text(text).strip().upper().split()
    if not words:
        return []
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        cand = " ".join(cur + [w])
        if measure_text_width(font, cand) <= max_line_px:
            cur.append(w)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def draw_editorial_caption(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: tuple[float, float, float, float],
    accent_color: str = "#E5484D",
    dialogue_font: str | None = None,
    use_explicit_box: bool = False,
    is_bw: bool = False,
) -> None:
    """Draw a graphic-novel narrative caption box with a Hanko Vermilion accent bar."""
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    # Subtle outer white matte so border-straddling captions read cleanly
    draw.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], fill="#f4f4f4" if is_bw else "#f4f5f8")
    draw.rectangle(
        [x0, y0, x1, y1],
        fill="#141414" if is_bw else "#12151f",
        outline="#343434" if is_bw else "#2d3446",
        width=2,
    )
    draw.rectangle([x0, y0, x0 + 6, y1], fill=accent_color or ("#E6E6E6" if is_bw else "#E5484D"))

    avail_w = max(40, (x1 - x0) - 28)
    avail_h = max(18, (y1 - y0) - 12)
    ladder = (
        ((20, 25), (17, 22), (14, 18), (12, 15), (10, 13))
        if use_explicit_box
        else ((14, 18),)
    )
    font = get_comic_font(ladder[0][0], bold=True, font_id=dialogue_font)
    line_h = ladder[0][1]
    lines = wrap_vertical_manga_text(text, font, avail_w)
    for cand_sz, cand_lh in ladder:
        cand_font = get_comic_font(cand_sz, bold=True, font_id=dialogue_font)
        cand_lines = wrap_vertical_manga_text(text, cand_font, avail_w)
        font, line_h, lines = cand_font, cand_lh, cand_lines
        if len(cand_lines) * cand_lh <= avail_h and all(
            measure_text_width(cand_font, ln) <= avail_w + 2 for ln in cand_lines
        ):
            break

    total_h = len(lines) * line_h
    start_y = y0 + max(6, ((y1 - y0) - total_h) // 2)
    for i, line in enumerate(lines):
        if use_explicit_box:
            lw = measure_text_width(font, line)
            lx = x0 + 6 + max(8, int(((x1 - (x0 + 6)) - lw) // 2))
        else:
            lx = x0 + 16
        draw.text((lx, start_y + i * line_h), line, font=font, fill="#f5f5f5" if is_bw else "#f5f6fa")


def _rect_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return float((ix1 - ix0) * (iy1 - iy0))


def _rect_area(r: tuple[float, float, float, float]) -> float:
    return max(1.0, float(max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])))


def _point_in_rect(
    pt: tuple[float, float],
    r: tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    return (r[0] - pad) <= pt[0] <= (r[2] + pad) and (r[1] - pad) <= pt[1] <= (r[3] + pad)


def _point_in_polygon(
    pt: tuple[float, float],
    poly: list[tuple[int, int]] | list[tuple[float, float]] | list[list[int]] | list[list[float]],
) -> bool:
    """Ray-casting point-in-polygon check."""
    x, y = pt
    inside = False
    n = len(poly)
    if n < 3:
        return True
    px1, py1 = float(poly[0][0]), float(poly[0][1])
    for i in range(1, n + 1):
        px2, py2 = float(poly[i % n][0]), float(poly[i % n][1])
        if min(py1, py2) < y <= max(py1, py2) and x <= max(px1, px2):
            if py1 != py2:
                xinters = (y - py1) * (px2 - px1) / (py2 - py1) + px1
            else:
                xinters = px1
            if px1 == px2 or x <= xinters:
                inside = not inside
        px1, py1 = px2, py2
    return inside


_POS_ALIASES: dict[str, str] = {
    "bottom": "bottom_center",
    "top": "top_center",
    "left": "mid_left",
    "right": "mid_right",
    "middle": "center",
    "center_center": "center",
}


def _normalize_pos_token(raw: str | None) -> str:
    cleaned = str(raw or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return "auto"
    return _POS_ALIASES.get(cleaned, cleaned)


def _starburst_polygon(
    x0: float, y0: float, x1: float, y1: float, points: int = 20
) -> list[tuple[float, float]]:
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    rx = max(8.0, (x1 - x0) * 0.5)
    ry = max(8.0, (y1 - y0) * 0.5)
    poly: list[tuple[float, float]] = []
    for i in range(points):
        ang = (2.0 * math.pi * i) / points
        spike = 1.03 if i % 2 == 0 else 0.90
        poly.append((cx + rx * spike * math.cos(ang), cy + ry * spike * math.sin(ang)))
    return poly


def _thought_cloud_puffs(
    x0: float, y0: float, x1: float, y1: float
) -> list[tuple[float, float, float, float]]:
    bw = max(20.0, x1 - x0)
    bh = max(20.0, y1 - y0)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    rx = bw * 0.47
    ry = bh * 0.45
    puffs: list[tuple[float, float, float, float]] = []
    puff_r_x = max(12.0, bw * 0.19)
    puff_r_y = max(10.0, bh * 0.21)
    for i in range(12):
        ang = (2.0 * math.pi * i) / 12
        px = cx + rx * math.cos(ang)
        py = cy + ry * math.sin(ang)
        puffs.append((px - puff_r_x, py - puff_r_y, px + puff_r_x, py + puff_r_y))
    return puffs


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    *,
    fill: str,
    width: int = 2,
    dash_len: float = 6.0,
    gap_len: float = 5.0,
) -> None:
    """Draw a dashed polyline along `pts` for whisper balloon bridges."""
    if len(pts) < 2:
        return
    step_cycle = max(2.0, dash_len + gap_len)
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1.0:
            continue
        ux, uy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
        pos = 0.0
        while pos < seg_len:
            end_pos = min(seg_len, pos + dash_len)
            draw.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end_pos, y0 + uy * end_pos)],
                fill=fill,
                width=width,
            )
            pos += step_cycle


def draw_balloon_bridge(
    draw: ImageDraw.ImageDraw,
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
    *,
    style_a: str = "speech",
    style_b: str = "speech",
) -> None:
    """
    Draw a comic-authentic connected bridge neck joining two linked balloons.
    - `thought`: chain of crisp connecting thought bubbles when separated, or seamless
      cloud fusion when overlapping/touching.
    - `whisper`: soft dashed neck connecting the two balloons.
    - `speech` / `shout`: seamless pinched white bridge channel with ink border walls
      (or pure interior fusion when overlapping) without dividing black seams.
    """
    ax = (box_a[0] + box_a[2]) * 0.5
    ay = (box_a[1] + box_a[3]) * 0.5
    bx = (box_b[0] + box_b[2]) * 0.5
    by = (box_b[1] + box_b[3]) * 0.5
    dx = bx - ax
    dy = by - ay
    dist = math.hypot(dx, dy)
    if dist < 8.0:
        return

    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux

    arx = max(8.0, (box_a[2] - box_a[0]) * 0.5)
    ary = max(8.0, (box_a[3] - box_a[1]) * 0.5)
    brx = max(8.0, (box_b[2] - box_b[0]) * 0.5)
    bry = max(8.0, (box_b[3] - box_b[1]) * 0.5)

    # Distance from each ellipse center to its perimeter along unit vector u
    da_rim = 1.0 / max(1e-5, math.hypot(ux / arx, uy / ary))
    db_rim = 1.0 / max(1e-5, math.hypot(ux / brx, uy / bry))
    gap = dist - da_rim - db_rim

    st_a = str(style_a or "speech").strip().lower()
    st_b = str(style_b or "speech").strip().lower()
    neck_end = max(8.0, min(14.0, min(arx, ary, brx, bry) * 0.24))
    neck_waist = max(5.5, neck_end * 0.68)

    if st_a == "thought" or st_b == "thought":
        if gap <= 14.0:
            # Overlapping or touching thought clouds: fuse cleanly with an unoutlined white puff
            d_b_edge = max(0.0, dist - db_rim)
            d_a_edge = min(dist, da_rim)
            d_f0 = max(0.0, min(d_b_edge, d_a_edge) - 8.0)
            d_f1 = min(dist, max(d_b_edge, d_a_edge) + 8.0)
            fuse_w = max(neck_end * 1.15, 12.0)
            draw.polygon(
                [
                    (ax + ux * d_f0 + px * fuse_w, ay + uy * d_f0 + py * fuse_w),
                    (ax + ux * d_f1 + px * fuse_w, ay + uy * d_f1 + py * fuse_w),
                    (ax + ux * d_f1 - px * fuse_w, ay + uy * d_f1 - py * fuse_w),
                    (ax + ux * d_f0 - px * fuse_w, ay + uy * d_f0 - py * fuse_w),
                ],
                fill="#ffffff",
            )
            return
        start_d = da_rim + 6.0
        end_d = dist - db_rim - 6.0
        for frac, rad in ((0.2, 5.5), (0.5, 4.5), (0.8, 5.5)):
            d_pt = start_d + (end_d - start_d) * frac
            cx_d = ax + ux * d_pt
            cy_d = ay + uy * d_pt
            draw.ellipse(
                [cx_d - rad, cy_d - rad, cx_d + rad, cy_d + rad],
                fill="#ffffff",
                outline=INK_BORDER_COLOR,
                width=2,
            )
        return

    # Shout starburst valleys dip to ~0.90*r; penetrate deeper so zero starburst teeth cross the channel
    pen_a = min(da_rim * 0.28, max(13.0, da_rim * 0.16)) if st_a == "shout" else min(da_rim * 0.22, 6.0)
    pen_b = min(db_rim * 0.28, max(13.0, db_rim * 0.16)) if st_b == "shout" else min(db_rim * 0.22, 6.0)

    if gap <= 4.0:
        # Overlapping or touching balloons: erase dividing borders cleanly with pure white fusion (no interior black strokes)
        d_b_edge = max(0.0, dist - db_rim)
        d_a_edge = min(dist, da_rim)
        d_f0 = max(0.0, min(d_b_edge, d_a_edge) - pen_b)
        d_f1 = min(dist, max(d_b_edge, d_a_edge) + pen_a)
        if d_f1 - d_f0 < 8.0:
            mid_f = 0.5 * (d_f0 + d_f1)
            d_f0 = max(0.0, mid_f - 4.0)
            d_f1 = min(dist, mid_f + 4.0)
        fuse_half = max(neck_end * 1.15, 11.0)
        draw.polygon(
            [
                (ax + ux * d_f0 + px * fuse_half, ay + uy * d_f0 + py * fuse_half),
                (ax + ux * d_f1 + px * fuse_half, ay + uy * d_f1 + py * fuse_half),
                (ax + ux * d_f1 - px * fuse_half, ay + uy * d_f1 - py * fuse_half),
                (ax + ux * d_f0 - px * fuse_half, ay + uy * d_f0 - py * fuse_half),
            ],
            fill="#ffffff",
        )
        return

    d_in_a = max(0.0, da_rim - pen_a)
    d_in_b = min(dist, max(d_in_a + 4.0, dist - db_rim + pen_b))
    d_rim_a = max(0.0, da_rim - (pen_a * 0.45 if st_a == "shout" else 1.5))
    d_rim_b = min(dist, max(d_rim_a + 2.0, dist - db_rim + (pen_b * 0.45 if st_b == "shout" else 1.5)))
    d_mid = 0.5 * (d_in_a + d_in_b)

    p_a_pos = (ax + ux * d_in_a + px * neck_end, ay + uy * d_in_a + py * neck_end)
    p_m_pos = (ax + ux * d_mid + px * neck_waist, ay + uy * d_mid + py * neck_waist)
    p_b_pos = (ax + ux * d_in_b + px * neck_end, ay + uy * d_in_b + py * neck_end)
    p_b_neg = (ax + ux * d_in_b - px * neck_end, ay + uy * d_in_b - py * neck_end)
    p_m_neg = (ax + ux * d_mid - px * neck_waist, ay + uy * d_mid - py * neck_waist)
    p_a_neg = (ax + ux * d_in_a - px * neck_end, ay + uy * d_in_a - py * neck_end)

    draw.polygon([p_a_pos, p_m_pos, p_b_pos, p_b_neg, p_m_neg, p_a_neg], fill="#ffffff")

    # Stroke only the exterior walls between the two balloon rims
    r_a_pos = (ax + ux * d_rim_a + px * neck_end, ay + uy * d_rim_a + py * neck_end)
    r_b_pos = (ax + ux * d_rim_b + px * neck_end, ay + uy * d_rim_b + py * neck_end)
    r_a_neg = (ax + ux * d_rim_a - px * neck_end, ay + uy * d_rim_a - py * neck_end)
    r_b_neg = (ax + ux * d_rim_b - px * neck_end, ay + uy * d_rim_b - py * neck_end)

    is_whisper = st_a == "whisper" or st_b == "whisper"
    if is_whisper:
        _draw_dashed_polyline(draw, [r_a_pos, p_m_pos, r_b_pos], fill="#475569", width=2)
        _draw_dashed_polyline(draw, [r_a_neg, p_m_neg, r_b_neg], fill="#475569", width=2)
    else:
        draw.line([r_a_pos, p_m_pos, r_b_pos], fill=INK_BORDER_COLOR, width=3)
        draw.line([r_a_neg, p_m_neg, r_b_neg], fill=INK_BORDER_COLOR, width=3)


def draw_manga_balloon(
    draw: ImageDraw.ImageDraw,
    text: str,
    speaker: str,
    bbox: tuple[float, float, float, float],
    tail_target: tuple[float, float],
    eye_guard_bbox: tuple[float, float, float, float] | None = None,
    extra_eye_guard_bboxes: list[tuple[float, float, float, float]] | None = None,
    accent_color: str = "#E5484D",
    draw_tail: bool = True,
    dialogue_font: str | None = None,
    style: str = "speech",
    reach_exact_tail: bool = False,
    use_explicit_box: bool = False,
    is_bw: bool = False,
    *,
    draw_text: bool = True,
) -> None:
    """
    Draw an expressive comic balloon (`speech`, `shout`, `thought`, `whisper`) with a crisp
    ink border and tail/thought-dots that never cross into protected eye bands.
    """
    if speaker.lower() in ("narrator", "caption", "system"):
        draw_editorial_caption(
            draw,
            text,
            bbox,
            accent_color=accent_color,
            dialogue_font=dialogue_font,
            use_explicit_box=use_explicit_box,
            is_bw=is_bw,
        )
        return

    x0, y0, x1, y1 = [float(v) for v in bbox]
    bw = x1 - x0
    bh = y1 - y0
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    tx, ty = tail_target

    guard_list: list[tuple[float, float, float, float]] = []
    if eye_guard_bbox is not None:
        guard_list.append(eye_guard_bbox)
    if extra_eye_guard_bboxes:
        for eg in extra_eye_guard_bboxes:
            if eg is not None and eg not in guard_list:
                guard_list.append(eg)

    # If tail_target falls inside any eye_guard_bbox, aim below that eye band (chin area)
    for eg in guard_list:
        if _point_in_rect((tx, ty), eg, pad=4.0):
            ty = eg[3] + 18.0

    # Compute tail base on the balloon perimeter facing (tx, ty)
    dx = tx - cx
    dy = ty - cy
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        dx, dy, dist = 0.0, 1.0, 1.0

    angle = math.atan2(dy, dx)
    rx = max(4.0, bw / 2.0 - 4.0)
    ry = max(4.0, bh / 2.0 - 4.0)
    bx = cx + rx * math.cos(angle)
    by = cy + ry * math.sin(angle)

    # Clamp tail protrusion cleanly toward speaker mouth/cheek while avoiding all eye guards
    edge_dist = math.hypot(tx - bx, ty - by)
    desired_protrusion = (
        (max(14.0, edge_dist) if reach_exact_tail else min(36.0, max(14.0, edge_dist * 0.45)))
        if draw_tail
        else 0.0
    )
    max_protrusion = desired_protrusion if draw_tail else 0.0
    if draw_tail and guard_list:
        cand_lens = sorted(
            {
                desired_protrusion,
                edge_dist * 0.75 if reach_exact_tail else desired_protrusion,
                edge_dist * 0.5 if reach_exact_tail else desired_protrusion,
                26.0,
                18.0,
                12.0,
                6.0,
                0.0,
            },
            reverse=True,
        )
        for cand_len in cand_lens:
            if cand_len > desired_protrusion + 0.1:
                continue
            cand_tip = (bx + (dx / dist) * cand_len, by + (dy / dist) * cand_len)
            cand_mid = (bx + (dx / dist) * (cand_len * 0.5), by + (dy / dist) * (cand_len * 0.5))
            if all(
                not _point_in_rect(cand_tip, eg, pad=3.0)
                and not _point_in_rect(cand_mid, eg, pad=3.0)
                for eg in guard_list
            ):
                max_protrusion = cand_len
                break
        else:
            max_protrusion = 0.0

    tip_x = bx + (dx / dist) * max_protrusion
    tip_y = by + (dy / dist) * max_protrusion

    bstyle = str(style or "speech").strip().lower()
    if bstyle not in {"speech", "thought", "shout", "whisper"}:
        bstyle = "speech"

    # 1. Draw body perimeter by style
    radius = int(min(bw, bh) * 0.34)
    if bstyle == "shout":
        burst_poly = _starburst_polygon(x0, y0, x1, y1, points=20)
        draw.polygon(burst_poly, fill="#ffffff", outline=INK_BORDER_COLOR, width=3)
    elif bstyle == "thought":
        puffs = _thought_cloud_puffs(x0, y0, x1, y1)
        for pb in puffs:
            draw.ellipse(pb, fill="#ffffff", outline=INK_BORDER_COLOR, width=3)
        inner_pad_x = max(5.0, bw * 0.06)
        inner_pad_y = max(5.0, bh * 0.06)
        draw.ellipse(
            [x0 + inner_pad_x, y0 + inner_pad_y, x1 - inner_pad_x, y1 - inner_pad_y],
            fill="#ffffff",
        )
    elif bstyle == "whisper":
        draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill="#ffffff")
        segs = 28
        for i in range(0, segs, 2):
            a0 = (2.0 * math.pi * i) / segs
            a1 = (2.0 * math.pi * (i + 1)) / segs
            p_start = (cx + (bw * 0.48) * math.cos(a0), cy + (bh * 0.48) * math.sin(a0))
            p_end = (cx + (bw * 0.48) * math.cos(a1), cy + (bh * 0.48) * math.sin(a1))
            draw.line([p_start, p_end], fill=("#525252" if is_bw else "#475569"), width=2)
    else:
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=radius,
            fill="#ffffff",
            outline=INK_BORDER_COLOR,
            width=3,
        )

    # 2. Draw pointer tail (speech/shout/whisper) or 3 shrinking dots (thought)
    if draw_tail and max_protrusion >= 4.0:
        if bstyle == "thought":
            for frac, rad in ((0.22, 6.5), (0.58, 4.5), (0.94, 3.0)):
                dot_x = bx + (tip_x - bx) * frac
                dot_y = by + (tip_y - by) * frac
                draw.ellipse(
                    [dot_x - rad, dot_y - rad, dot_x + rad, dot_y + rad],
                    fill="#ffffff",
                    outline=INK_BORDER_COLOR,
                    width=2,
                )
        else:
            px = -dy / dist
            py = dx / dist
            half_base = 10.0
            p1 = (
                bx + px * half_base - (dx / dist) * 14.0,
                by + py * half_base - (dy / dist) * 14.0,
            )
            p2 = (
                bx - px * half_base - (dx / dist) * 14.0,
                by - py * half_base - (dy / dist) * 14.0,
            )
            tip = (tip_x, tip_y)
            draw.polygon([p1, p2, tip], fill="#ffffff")
            edge_p1 = (bx + px * (half_base - 1.5), by + py * (half_base - 1.5))
            edge_p2 = (bx - px * (half_base - 1.5), by - py * (half_base - 1.5))
            tail_color = ("#525252" if is_bw else "#475569") if bstyle == "whisper" else INK_BORDER_COLOR
            tail_w = 2 if bstyle == "whisper" else 3
            draw.line([edge_p1, tip], fill=tail_color, width=tail_w)
            draw.line([edge_p2, tip], fill=tail_color, width=tail_w)

    if not draw_text:
        return

    _draw_balloon_text_only(
        draw,
        text,
        bbox,
        dialogue_font=dialogue_font,
        style=bstyle,
        use_explicit_box=use_explicit_box,
        is_bw=is_bw,
    )


def _draw_balloon_text_only(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: tuple[float, float, float, float],
    *,
    dialogue_font: str | None = None,
    style: str = "speech",
    use_explicit_box: bool = False,
    is_bw: bool = False,
) -> None:
    """Render centered dialogue text inside an already-drawn balloon body."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    bw = x1 - x0
    bh = y1 - y0
    bstyle = str(style or "speech").strip().lower()
    if bstyle not in {"speech", "thought", "shout", "whisper"}:
        bstyle = "speech"
    is_scalloped = bstyle in {"shout", "thought"}
    h_pad_large = max(62, int(bw * 0.34)) if is_scalloped else 36
    h_pad_small = max(56, int(bw * 0.32)) if is_scalloped else 30
    v_pad = max(34.0, bh * 0.32) if is_scalloped else 18.0
    init_size = 13 if bstyle == "whisper" else (24 if use_explicit_box else 15)
    font = get_comic_font(init_size, bold=True, font_id=dialogue_font)
    line_h = 16 if bstyle == "whisper" else (30 if use_explicit_box else 19)
    max_text_w = max(44, int(bw - h_pad_large))
    lines = wrap_vertical_manga_text(text, font, max_text_w)
    if bstyle == "whisper":
        size_ladder = (
            ((18, 22), (15, 19), (13, 16), (11, 14), (10, 12), (9, 11), (8, 10))
            if use_explicit_box
            else ((13, 16), (11, 14), (10, 12), (9, 11), (8, 10))
        )
    elif use_explicit_box:
        size_ladder = (
            (24, 30),
            (20, 25),
            (17, 22),
            (15, 19),
            (13, 16),
            (11, 14),
            (10, 12),
            (9, 11),
            (8, 10),
        )
    else:
        size_ladder = ((15, 19), (13, 16), (11, 14), (10, 12), (9, 11), (8, 10))
    for cand_size, cand_lh in size_ladder:
        cand_font = get_comic_font(cand_size, bold=True, font_id=dialogue_font)
        cand_w = max(40, int(bw - (h_pad_large if cand_size >= 15 else h_pad_small)))
        cand_lines = wrap_vertical_manga_text(text, cand_font, cand_w)
        font = cand_font
        line_h = cand_lh
        lines = cand_lines
        if len(lines) * line_h <= max(16.0, bh - v_pad) and all(
            measure_text_width(font, ln) <= cand_w + 2 for ln in lines
        ):
            break

    max_lines = max(1, int(max(16.0, bh - v_pad + 4.0) // line_h))
    if len(lines) > max_lines:
        lines = list(lines[:max_lines])
        if lines and not lines[-1].endswith("..."):
            tail_ln = lines[-1].rstrip(" .,-;:")
            lines[-1] = f"{tail_ln}..." if tail_ln else "..."

    total_h = len(lines) * line_h
    min_y_pad = (v_pad * 0.5) if is_scalloped else 7.0
    start_y = max(y0 + min_y_pad, y0 + ((y1 - y0) - total_h) / 2.0)
    text_fill = ("#333333" if is_bw else "#334155") if bstyle == "whisper" else INK_BORDER_COLOR
    min_x_pad = max(24.0, bw * 0.17) if is_scalloped else 10.0
    for idx, line in enumerate(lines):
        lw = measure_text_width(font, line)
        lx = max(x0 + min_x_pad, min(x1 - lw - min_x_pad, x0 + (bw - lw) / 2.0))
        draw.text((lx, start_y + idx * line_h), line, font=font, fill=text_fill)


def _fit_sfx_font_and_size(
    clean_text: str,
    max_width: float | None = None,
    sfx_font: str | None = None,
) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, int, float]:
    chosen_size = 42
    chosen_font = get_sfx_font(chosen_size, font_id=sfx_font)
    chosen_w = measure_text_width(chosen_font, clean_text)
    if max_width is not None and max_width > 40.0 and chosen_w > max_width:
        for cand_size in (34, 28, 22, 18):
            cand_font = get_sfx_font(cand_size, font_id=sfx_font)
            cand_w = measure_text_width(cand_font, clean_text)
            chosen_size, chosen_font, chosen_w = cand_size, cand_font, cand_w
            if cand_w <= max_width:
                break
    return chosen_font, chosen_size, chosen_w


def _resolve_auto_sfx_style(clean_text: str, *, render_mode: str = "color") -> str:
    if str(render_mode or "color").strip().lower() == "bw_manga":
        return "noir_ink"
    upper = clean_text.upper()
    if any(t in upper for t in ("BOOM", "KABOOM", "CRASH", "SMASH", "POW", "BAM", "WHAM", "SHATTER", "THUNDER")):
        return "impact_burst"
    if any(t in upper for t in ("ZAP", "ZZZT", "KZZZT", "BZZT", "PING", "BLIP", "SHING")):
        return "neon_glow"
    if any(t in upper for t in ("WHISPER", "SHH", "DRIP", "RUSTLE", "TICK", "TOCK", "SIGH")):
        return "whisper_float"
    return "kinetic_slant"


def _resolve_auto_sfx_angle(clean_text: str, eff_style: str) -> float:
    import hashlib

    digest = hashlib.sha256(clean_text.encode("utf-8")).digest()
    sign = -1.0 if (digest[0] % 2 == 0) else 1.0
    if eff_style == "kinetic_slant":
        return -11.0
    if eff_style == "impact_burst":
        return sign * (5.0 + (digest[1] % 6))
    if eff_style == "neon_glow":
        return -6.0
    if eff_style == "whisper_float":
        return sign * 3.0
    return sign * 4.0


def _build_starburst_poly(cx: float, cy: float, rx: float, ry: float, points: int = 14) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(points * 2):
        theta = (math.pi * i) / float(points)
        mult = 1.0 if i % 2 == 0 else 0.70
        jitter = 1.0 + 0.08 * math.sin(i * 2.3)
        pts.append((cx + math.cos(theta) * rx * mult * jitter, cy + math.sin(theta) * ry * mult * jitter))
    return pts


def _draw_styled_text_glyph(
    target_patch: Image.Image,
    text: str,
    x: float,
    y: float,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    *,
    eff_style: str,
    is_bw: bool,
    fill_color: str,
    effective_border: str,
) -> None:
    """Render styled SFX text (glow, echo, drop-shadow, ink outline, core fill) onto an RGBA patch."""
    pdraw = ImageDraw.Draw(target_patch)
    if eff_style == "neon_glow" and not is_bw:
        glow_col = fill_color if fill_color.startswith("#") and len(fill_color) == 7 else "#22D3EE"
        r, g, b = int(glow_col[1:3], 16), int(glow_col[3:5], 16), int(glow_col[5:7], 16)
        for rad, alpha in ((8, 55), (5, 95)):
            for dx in (-rad, 0, rad):
                for dy in (-rad, 0, rad):
                    if dx == 0 and dy == 0:
                        continue
                    pdraw.text((x + dx, y + dy), text, font=font, fill=(r, g, b, alpha))

    if eff_style == "kinetic_slant":
        echo_fill = (180, 180, 180, 130) if is_bw else (255, 255, 255, 110)
        pdraw.text((x + 7, y - 2), text, font=font, fill=echo_fill)

    shadow_offset = 2 if eff_style == "whisper_float" else (5 if eff_style == "noir_ink" else 4)
    shadow_alpha = 150 if eff_style == "whisper_float" else 235
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            pdraw.text(
                (x + dx + shadow_offset, y + dy + shadow_offset),
                text,
                font=font,
                fill=(0, 0, 0, shadow_alpha),
            )

    stroke_w = 2 if eff_style == "whisper_float" else (4 if eff_style == "noir_ink" else 3)
    for dx in range(-stroke_w, stroke_w + 1):
        for dy in range(-stroke_w, stroke_w + 1):
            if dx * dx + dy * dy <= stroke_w * stroke_w:
                pdraw.text((x + dx, y + dy), text, font=font, fill=effective_border)

    pdraw.text((x, y), text, font=font, fill=fill_color)


def draw_sfx(
    draw: ImageDraw.ImageDraw,
    text: str,
    center: tuple[float, float],
    color: str = "#fd79a8",
    border_color: str = INK_BORDER_COLOR,
    outline_color: str | None = None,
    max_width: float | None = None,
    sfx_font: str | None = None,
    *,
    sfx_style: str = "auto",
    angle: float | None = None,
    scale: float = 1.0,
    curve: float = 0.0,
    render_mode: str = "color",
) -> tuple[float, float, float, float] | None:
    """Draw dynamic rotated/curved/styled comic SFX onto the canvas with ink stroke and effects."""
    cx, cy = center
    clean_text = normalize_sfx_text(text)
    if not clean_text:
        return None

    is_bw = str(render_mode or "color").strip().lower() == "bw_manga"
    eff_style = str(sfx_style or "auto").strip().lower()
    if eff_style not in {"auto", "impact_burst", "kinetic_slant", "whisper_float", "neon_glow", "noir_ink"}:
        eff_style = "auto"
    if eff_style == "auto":
        eff_style = _resolve_auto_sfx_style(clean_text, render_mode=render_mode)
    eff_scale = max(0.5, min(2.0, float(scale or 1.0)))
    if eff_style == "whisper_float":
        eff_scale = min(eff_scale, 0.85)
    eff_angle = float(angle) if angle is not None else _resolve_auto_sfx_angle(clean_text, eff_style)
    eff_angle = max(-45.0, min(45.0, eff_angle))
    eff_curve = max(-1.0, min(1.0, float(curve or 0.0)))

    base_font, base_h, base_w = _fit_sfx_font_and_size(clean_text, max_width=max_width, sfx_font=sfx_font)
    scaled_size = max(14, min(72, int(round(base_h * eff_scale))))
    font = get_sfx_font(scaled_size, font_id=sfx_font) if scaled_size != base_h else base_font
    w = measure_text_width(font, clean_text)
    h = float(scaled_size)
    effective_border = outline_color or border_color or INK_BORDER_COLOR
    fill_color = "#FFFFFF" if is_bw else (color or "#fd79a8")

    # Render onto a generously padded RGBA patch so rotated curved glyphs & bursts never clip
    arc_amp = abs(eff_curve) * max(16.0, min(w * 0.24, h * 1.45)) if len(clean_text) >= 2 else 0.0
    g_pad = max(18, int(round(h * 0.45)))
    # Worst-case rotated single glyph half-extent ensures even short scale=2.0 curved SFX fit cleanly
    max_glyph_diag = int(math.ceil(math.hypot(h + g_pad * 2, h + g_pad * 2) * 0.55))
    pad_x = int(max(44, w * 0.42, max_glyph_diag))
    pad_y = int(max(44, h * 0.95 + arc_amp + 16.0, max_glyph_diag + arc_amp + 12.0))
    patch_w = max(64, int(math.ceil(w + pad_x * 2)))
    patch_h = max(64, int(math.ceil(h + pad_y * 2)))
    patch = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(patch)
    pcx, pcy = patch_w * 0.5, patch_h * 0.5
    tx, ty = pcx - w * 0.5, pcy - h * 0.5

    if eff_style == "impact_burst":
        burst_outer = _build_starburst_poly(pcx, pcy + 2, w * 0.62 + 18, h * 0.98 + 14 + arc_amp * 0.4, points=14)
        burst_inner = _build_starburst_poly(pcx, pcy + 2, w * 0.52 + 10, h * 0.80 + 8 + arc_amp * 0.3, points=14)
        pdraw.polygon(burst_outer, fill="#FFFFFF" if is_bw else "#FEF08A", outline=effective_border, width=3)
        pdraw.polygon(burst_inner, fill="#E5E7EB" if is_bw else "#F97316")

    if abs(eff_curve) >= 0.05 and len(clean_text) >= 2:
        # True per-character curved arc lettering with visual ink-center alignment & tangent rotation
        advances = [max(4.0, float(measure_text_width(font, ch))) for ch in clean_text]
        total_adv = max(1.0, sum(advances))
        half_span = total_adv * 0.5
        signed_amp = eff_curve * max(16.0, min(total_adv * 0.24, h * 1.45))
        cursor_x = 0.0
        for ch, adv in zip(clean_text, advances, strict=True):
            char_mid_x = cursor_x + adv * 0.5
            cursor_x += adv
            if ch.isspace():
                continue
            u = (char_mid_x - half_span) / max(1.0, half_span)  # [-1..1]
            # Positive curve -> upward arch (vertex higher at center u=0); negative -> downward swoop
            y_off = -signed_amp * (1.0 - u * u) + signed_amp * 0.35
            slope = (2.0 * signed_amp * u) / max(12.0, half_span)
            glyph_rot = max(-42.0, min(42.0, -math.degrees(math.atan(slope))))

            try:
                gb = font.getbbox(ch)
                ink_w = max(adv, float(gb[2] - gb[0]))
                ink_h = max(h, float(gb[3] - gb[1]))
                ink_ox = (gb[0] + gb[2]) * 0.5
                ink_oy = (gb[1] + gb[3]) * 0.5
            except Exception:
                ink_w, ink_h = adv, h
                ink_ox, ink_oy = adv * 0.5, h * 0.5

            gw = max(24, int(math.ceil(ink_w + g_pad * 2)))
            gh = max(24, int(math.ceil(ink_h + g_pad * 2)))
            g_tile = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
            _draw_styled_text_glyph(
                g_tile,
                ch,
                gw * 0.5 - ink_ox,
                gh * 0.5 - ink_oy,
                font,
                eff_style=eff_style,
                is_bw=is_bw,
                fill_color=fill_color,
                effective_border=effective_border,
            )
            if abs(glyph_rot) >= 0.5:
                g_rot = g_tile.rotate(glyph_rot, resample=Image.Resampling.BICUBIC, expand=True)
                g_tile.close()
            else:
                g_rot = g_tile
            gx = int(round(pcx - half_span + char_mid_x - g_rot.width * 0.5))
            gy = int(round(pcy + y_off - g_rot.height * 0.5))
            patch.alpha_composite(
                g_rot,
                (max(0, min(max(0, patch_w - g_rot.width), gx)), max(0, min(max(0, patch_h - g_rot.height), gy))),
            )
            g_rot.close()
    else:
        _draw_styled_text_glyph(
            patch,
            clean_text,
            tx,
            ty,
            font,
            eff_style=eff_style,
            is_bw=is_bw,
            fill_color=fill_color,
            effective_border=effective_border,
        )

    if abs(eff_angle) >= 0.5:
        rotated = patch.rotate(eff_angle, resample=Image.Resampling.BICUBIC, expand=True)
        patch.close()
    else:
        rotated = patch

    rw, rh = rotated.size
    paste_x = int(round(cx - rw * 0.5))
    paste_y = int(round(cy - rh * 0.5))

    tight = rotated.getbbox()
    target_img = getattr(draw, "_image", None)
    if isinstance(target_img, Image.Image):
        target_img.paste(rotated, (paste_x, paste_y), rotated)
    else:
        # Fallback for mock Draw objects in pure unit tests
        draw.text((cx - w * 0.5, cy - h * 0.5), clean_text, font=font, fill=fill_color)

    rotated.close()
    if tight is not None:
        return (
            float(paste_x + tight[0]),
            float(paste_y + tight[1]),
            float(paste_x + tight[2]),
            float(paste_y + tight[3]),
        )
    return (cx - rw * 0.42, cy - rh * 0.42, cx + rw * 0.42, cy + rh * 0.42)


def _score_corner_collision(
    slot_rgb: Image.Image,
    box: tuple[int, int, int, int],
) -> float:
    """
    Compute a saliency-aware visual collision score penalizing skin tones,
    high-frequency inked detail (Laplacian energy), and high-contrast foreground
    silhouettes relative to the panel's perimeter background so balloons gravitate
    naturally into calm negative space.
    """
    import numpy as np

    sw, sh = slot_rgb.size
    bx0 = max(0, min(sw - 1, int(box[0])))
    by0 = max(0, min(sh - 1, int(box[1])))
    bx1 = max(bx0 + 1, min(sw, int(box[2])))
    by1 = max(by0 + 1, min(sh, int(box[3])))

    arr = np.asarray(slot_rgb.crop((bx0, by0, bx1, by1)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    warm_light = (r > 155) & (g > 105) & (b > 85) & ((r - b) > 8) & (r >= g * 0.92)
    warm_deep = (
        (r >= 88)
        & (g >= 50)
        & (b >= 34)
        & (r > g)
        & (g >= b * 0.82)
        & ((r - b) >= 14)
        & ((r + g + b) >= 180)
    )
    skin_ratio = float(np.mean(warm_light | warm_deep))

    gx = float(np.mean(np.abs(np.diff(arr, axis=1)))) if arr.shape[1] > 1 else 0.0
    gy = float(np.mean(np.abs(np.diff(arr, axis=0)))) if arr.shape[0] > 1 else 0.0
    edge_score = (gx + gy) / 255.0

    # High-frequency visual saliency: 2D Laplacian detail energy on luminance
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    if luma.shape[0] >= 3 and luma.shape[1] >= 3:
        lap = np.abs(
            4.0 * luma[1:-1, 1:-1]
            - luma[:-2, 1:-1]
            - luma[2:, 1:-1]
            - luma[1:-1, :-2]
            - luma[1:-1, 2:]
        )
        lap_score = float(np.mean(lap)) / 255.0
    else:
        lap_score = 0.0

    # Foreground-vs-perimeter color saliency (prefer calm backdrop pockets over bold focal art)
    fg_saliency = 0.0
    if sw >= 16 and sh >= 16:
        full_small = np.asarray(slot_rgb.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        border_px = np.concatenate(
            [full_small[0, :, :], full_small[-1, :, :], full_small[:, 0, :], full_small[:, -1, :]],
            axis=0,
        )
        bg_med = np.median(border_px, axis=0)
        dist = np.sqrt(
            (r - float(bg_med[0])) ** 2
            + (g - float(bg_med[1])) ** 2
            + (b - float(bg_med[2])) ** 2
        )
        fg_saliency = float(np.mean(dist)) / 441.67  # normalized [0..1]

    upper_weight = 2.4 if by0 < sh * 0.45 else 2.0
    return skin_ratio * upper_weight + edge_score * 0.65 + lap_score * 0.55 + fg_saliency * 0.40


def _normalize_bbox_list(
    raw_bbox: list[Any] | tuple[Any, ...] | None,
    sw: int,
    sh: int,
) -> list[float] | None:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        vals = [float(v) for v in raw_bbox]
    except Exception:
        return None
    if max(abs(v) for v in vals) > 1.5:
        vals = [
            vals[0] / max(1.0, float(sw)),
            vals[1] / max(1.0, float(sh)),
            vals[2] / max(1.0, float(sw)),
            vals[3] / max(1.0, float(sh)),
        ]
    fx0 = max(0.0, min(0.96, min(vals[0], vals[2])))
    fy0 = max(0.0, min(0.96, min(vals[1], vals[3])))
    fx1 = max(fx0 + 0.04, min(1.0, max(vals[0], vals[2])))
    fy1 = max(fy0 + 0.04, min(1.0, max(vals[1], vals[3])))
    return [round(fx0, 4), round(fy0, 4), round(fx1, 4), round(fy1, 4)]


def _derive_eye_and_tail_from_face(
    face_bbox: list[float],
    explicit_eye_bbox: list[float] | None = None,
) -> tuple[list[float], list[float]]:
    fx0, fy0, fx1, fy1 = face_bbox
    fw = fx1 - fx0
    fh = fy1 - fy0
    if explicit_eye_bbox is not None:
        eye_bbox = explicit_eye_bbox
    else:
        ex0 = max(0.0, fx0 + 0.05 * fw)
        ex1 = min(1.0, fx1 - 0.05 * fw)
        ey0 = max(0.0, fy0 + 0.20 * fh)
        ey1 = min(1.0, fy0 + 0.58 * fh)
        eye_bbox = [
            round(ex0, 4),
            round(ey0, 4),
            round(max(ex0 + 0.03, ex1), 4),
            round(max(ey0 + 0.03, ey1), 4),
        ]
    tx = round(max(0.12, min(0.88, (fx0 + fx1) / 2.0)), 3)
    ty = round(max(0.18, min(0.92, fy0 + 0.80 * fh)), 3)
    return eye_bbox, [tx, ty]


def _coerce_balloon_dict(item: Balloon | Caption | dict[str, Any] | str, default_speaker: str) -> dict[str, Any]:
    if isinstance(item, str):
        return {"speaker": default_speaker, "text": item, "position": "auto"}
    if isinstance(item, Caption):
        return {
            "id": item.id,
            "speaker": "caption",
            "text": item.text,
            "position": item.position,
            "coords": list(item.coords) if item.coords is not None else None,
            "lock_coords": item.lock_coords,
            "cross_gutter": bool(item.cross_gutter),
        }
    if isinstance(item, Balloon):
        return item.model_dump(mode="python")
    return dict(item)


def _coerce_sfx_list(raw_sfx: Any, pdata: dict[str, Any], used_corners: set[str]) -> list[dict[str, Any]]:
    if not raw_sfx:
        return []
    items = raw_sfx if isinstance(raw_sfx, list) else [raw_sfx]
    out: list[dict[str, Any]] = []
    for entry in items:
        if isinstance(entry, SfxItem):
            out.append(entry.model_dump(mode="python"))
        elif isinstance(entry, dict):
            if str(entry.get("text") or "").strip():
                out.append(dict(entry))
        elif isinstance(entry, str):
            text = entry.strip()
            if not text:
                continue
            sibling_pos = pdata.get("sfx_position")
            default_sfx_pos = "bottom_right" if "bottom_right" not in used_corners else "bottom_left"
            out.append(
                {
                    "text": text,
                    "position": sibling_pos if sibling_pos not in (None, "") else default_sfx_pos,
                    "color": pdata.get("sfx_color") or "#fd79a8",
                    "outline_color": pdata.get("sfx_outline_color") or INK_BORDER_COLOR,
                }
            )
    return out


def normalize_panel_data(panel_or_slot: Slot | dict[str, Any] | None) -> dict[str, Any]:
    """Normalize either an M1 `Slot` model or a legacy/dict panel spec into a uniform dict."""
    if panel_or_slot is None:
        return {}
    if isinstance(panel_or_slot, Slot):
        dialogue: list[dict[str, Any]] = []
        for cap in panel_or_slot.captions:
            dialogue.append(_coerce_balloon_dict(cap, "caption"))
        for bal in panel_or_slot.balloons:
            dialogue.append(_coerce_balloon_dict(bal, "Character"))

        out: dict[str, Any] = {
            "slot_id": panel_or_slot.slot_id,
            "panel_id": panel_or_slot.panel_id,
            "panel_type": panel_or_slot.panel_type,
            "shot_scale": panel_or_slot.shot_scale,
            "character_profile_ids": list(panel_or_slot.character_profile_ids),
            "positive_chunks": list(panel_or_slot.chunks),
            "chunks": list(panel_or_slot.chunks),
            "crop_center": list(panel_or_slot.crop_center),
            "dialogue": dialogue,
            "breakout_edges": list(panel_or_slot.breakout_edges),
            "breakout_strength": float(panel_or_slot.breakout_strength),
            "breakout_mask_path": panel_or_slot.breakout_mask_path,
            "sfx": [s.model_dump(mode="python") for s in panel_or_slot.sfx],
        }
        active_render = None
        if panel_or_slot.active_render_id:
            active_render = next(
                (r for r in panel_or_slot.renders if r.render_id == panel_or_slot.active_render_id),
                None,
            )
        if active_render is None and panel_or_slot.renders:
            active_render = panel_or_slot.renders[-1]
        if active_render is not None:
            out["image_path"] = active_render.image_path
            if active_render.qa_report is not None:
                qa = active_render.qa_report
                if qa.all_face_bboxes:
                    out["face_bboxes"] = [list(b) for b in qa.all_face_bboxes]
                if qa.face_bbox is not None:
                    out["face_bbox"] = list(qa.face_bbox)
                if qa.all_eye_band_bboxes:
                    out["eye_band_bboxes"] = [list(b) for b in qa.all_eye_band_bboxes]
                if qa.eye_band_bbox is not None:
                    out["eye_band_bbox"] = list(qa.eye_band_bbox)
                if qa.speaker_face_bboxes:
                    out["speaker_face_bboxes"] = {
                        str(k): list(v) for k, v in qa.speaker_face_bboxes.items()
                    }
        return out

    # Dict input (could be legacy panel dict or Slot.model_dump())
    pdata = dict(panel_or_slot)
    if "positive_chunks" not in pdata and "chunks" in pdata:
        pdata["positive_chunks"] = list(pdata.get("chunks") or [])
    if "dialogue" not in pdata and ("balloons" in pdata or "captions" in pdata):
        merged_dialogue: list[dict[str, Any]] = []
        for cap in pdata.get("captions") or []:
            if isinstance(cap, dict):
                c_copy = dict(cap)
                c_copy.setdefault("speaker", "caption")
                merged_dialogue.append(c_copy)
            else:
                merged_dialogue.append(_coerce_balloon_dict(cap, "caption"))
        for bal in pdata.get("balloons") or []:
            merged_dialogue.append(_coerce_balloon_dict(bal, "Character"))
        pdata["dialogue"] = merged_dialogue
    return pdata


def detect_face_and_eye_regions(
    slot_rgb: Image.Image,
    panel_data: dict[str, Any] | Slot | None = None,
) -> dict[str, Any]:
    """
    Deterministic multi-tier anime & human face + eye bounding-box detector (`[0..1]` normalized),
    supporting single-character and multi-character (2+ face) panels across diverse skin & sci-fi palettes:
      1. Explicit `face_bboxes` / `face_bbox` in `panel_data`
      2. Pure-environment / `no humans` skip (`face_bbox=None`)
      3. OpenCV Haar Cascade detector when `cv2` is installed
      4. Blueprint synthetic focal reticle detector (`#00cec9` / `#e84393` concentric rings)
      5. Grid-connected human/anime skin-tone (light through deep brown) + cool/stylized head-eye contrast detector
      6. Close-up / `crop_center` fallback prior
    """
    import numpy as np

    pdata = normalize_panel_data(panel_data)
    sw, sh = slot_rgb.size
    if sw < 16 or sh < 16:
        return {
            "face_bbox": None,
            "eye_band_bbox": None,
            "tail_target": [0.5, 0.36],
            "all_face_bboxes": [],
            "all_eye_band_bboxes": [],
            "all_tail_targets": [],
            "method": "tiny_slot",
            "confidence": 0.0,
        }

    def _pack_faces(
        faces_norm: list[list[float]],
        eyes_norm: list[list[float]],
        tails_norm: list[list[float]],
        method_name: str,
        conf_val: float,
    ) -> dict[str, Any]:
        if not faces_norm:
            return {
                "face_bbox": None,
                "eye_band_bbox": None,
                "tail_target": [0.5, 0.36],
                "all_face_bboxes": [],
                "all_eye_band_bboxes": [],
                "all_tail_targets": [],
                "method": method_name,
                "confidence": conf_val,
            }
        return {
            "face_bbox": faces_norm[0],
            "eye_band_bbox": eyes_norm[0],
            "tail_target": tails_norm[0],
            "all_face_bboxes": faces_norm,
            "all_eye_band_bboxes": eyes_norm,
            "all_tail_targets": tails_norm,
            "method": method_name,
            "confidence": conf_val,
        }

    # Tier 1: Explicit `face_bboxes` or `face_bbox`
    explicit_list_raw = pdata.get("face_bboxes")
    explicit_faces: list[list[float]] = []
    if isinstance(explicit_list_raw, list) and explicit_list_raw:
        for item in explicit_list_raw:
            nb = _normalize_bbox_list(item, sw, sh)
            if nb is not None:
                explicit_faces.append(nb)
    single_exp = _normalize_bbox_list(pdata.get("face_bbox"), sw, sh)
    if single_exp is not None and single_exp not in explicit_faces:
        explicit_faces.insert(0, single_exp)

    if explicit_faces:
        explicit_eye_primary = _normalize_bbox_list(pdata.get("eye_band_bbox"), sw, sh)
        explicit_eye_list_raw = pdata.get("eye_band_bboxes")
        explicit_eyes_list: list[list[float] | None] = []
        if isinstance(explicit_eye_list_raw, list):
            explicit_eyes_list = [_normalize_bbox_list(it, sw, sh) for it in explicit_eye_list_raw]

        eyes_out: list[list[float]] = []
        tails_out: list[list[float]] = []
        for idx_f, fb in enumerate(explicit_faces):
            exp_eye = (
                explicit_eyes_list[idx_f]
                if idx_f < len(explicit_eyes_list) and explicit_eyes_list[idx_f] is not None
                else (explicit_eye_primary if idx_f == 0 else None)
            )
            eb, tr = _derive_eye_and_tail_from_face(fb, exp_eye)
            eyes_out.append(eb)
            tails_out.append(tr)
        return _pack_faces(explicit_faces, eyes_out, tails_out, "explicit", 1.0)

    # Tier 2: Environment / Scenery-only panel check
    chunk_tokens = list(pdata.get("positive_chunks") or []) + list(pdata.get("chunks") or [])
    prompt_joined = " ".join(
        [str(c) for c in chunk_tokens]
        + [str(pdata.get("prompt", "")), str(pdata.get("action_prompt", ""))]
    ).lower()
    if pdata.get("panel_type") == "environment" or "no humans" in prompt_joined:
        return _pack_faces([], [], [], "environment_no_humans", 0.95)

    arr = np.asarray(slot_rgb.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Tier 3: OpenCV Haar cascade when available
    try:
        import cv2  # type: ignore

        gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        cascade_dir = getattr(cv2.data, "haarcascades", "")
        face_xml = os.path.join(cascade_dir, "haarcascade_frontalface_default.xml")
        if os.path.exists(face_xml):
            face_clf = cv2.CascadeClassifier(face_xml)
            faces = face_clf.detectMultiScale(
                gray_eq,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(max(28, int(sw * 0.08)), max(28, int(sh * 0.08))),
            )
            valid_faces = sorted(
                [
                    (int(x), int(y), int(w), int(h))
                    for (x, y, w, h) in faces
                    if (y + h * 0.5) < sh * 0.84
                ],
                key=lambda bx: bx[2] * bx[3],
                reverse=True,
            )
            if valid_faces:
                eye_xml = os.path.join(cascade_dir, "haarcascade_eye.xml")
                eye_clf = cv2.CascadeClassifier(eye_xml) if os.path.exists(eye_xml) else None
                cv_faces: list[list[float]] = []
                cv_eyes: list[list[float]] = []
                cv_tails: list[list[float]] = []
                for fx, fy, fw_px, fh_px in valid_faces[:4]:
                    fb = _normalize_bbox_list([fx, fy, fx + fw_px, fy + fh_px], sw, sh)
                    if fb is None:
                        continue
                    if any(
                        _rect_intersection_area(tuple(fb), tuple(prev)) / max(1e-4, _rect_area(tuple(fb))) > 0.45
                        for prev in cv_faces
                    ):
                        continue
                    detected_eye_bbox = None
                    if eye_clf is not None:
                        roi = gray_eq[fy : fy + int(fh_px * 0.68), fx : fx + fw_px]
                        eyes = eye_clf.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=3)
                        if len(eyes) >= 1:
                            ex0 = fx + min(int(ex) for (ex, ey, ew, eh) in eyes)
                            ey0 = fy + min(int(ey) for (ex, ey, ew, eh) in eyes)
                            ex1 = fx + max(int(ex + ew) for (ex, ey, ew, eh) in eyes)
                            ey1 = fy + max(int(ey + eh) for (ex, ey, ew, eh) in eyes)
                            detected_eye_bbox = _normalize_bbox_list([ex0, ey0, ex1, ey1], sw, sh)
                    eb, tr = _derive_eye_and_tail_from_face(fb, detected_eye_bbox)
                    cv_faces.append(fb)
                    cv_eyes.append(eb)
                    cv_tails.append(tr)
                if cv_faces:
                    return _pack_faces(cv_faces, cv_eyes, cv_tails, "opencv_cascade", 0.88)
    except Exception:
        pass

    # Tier 4: Blueprint synthetic test-card reticle (`#00cec9` cyan + `#e84393` magenta concentric rings)
    # Require tight RGB tolerance around exact Blueprint palette colors PLUS concentric enclosure so
    # full-color neon/cyberpunk artwork with separate cyan and magenta lights never false-triggers.
    y_lo = min(sh - 1, max(16, int(sh * 0.10)))
    y_hi = max(y_lo + 1, min(sh, sh - int(sh * 0.12)))
    mid_r = r[y_lo:y_hi, :]
    mid_g = g[y_lo:y_hi, :]
    mid_b = b[y_lo:y_hi, :]
    cyan_ring = (mid_r <= 24) & (mid_g >= 184) & (mid_g <= 228) & (mid_b >= 179) & (mid_b <= 223)
    pink_ring = (mid_r >= 208) & (mid_r <= 252) & (mid_g >= 45) & (mid_g <= 90) & (mid_b >= 124) & (mid_b <= 170)
    if int(np.sum(cyan_ring)) >= 25 and int(np.sum(pink_ring)) >= 15:
        cy_pts, cx_pts = np.where(cyan_ring)
        py_pts, px_pts = np.where(pink_ring)
        cyan_cx = float(np.median(cx_pts))
        cyan_cy = float(np.median(cy_pts))
        pink_cx = float(np.median(px_pts))
        pink_cy = float(np.median(py_pts))
        cyan_span_x = float(np.percentile(cx_pts, 95) - np.percentile(cx_pts, 5))
        cyan_span_y = float(np.percentile(cy_pts, 95) - np.percentile(cy_pts, 5))
        pink_span_x = float(np.percentile(px_pts, 95) - np.percentile(px_pts, 5))
        pink_span_y = float(np.percentile(py_pts, 95) - np.percentile(py_pts, 5))
        is_concentric = (
            abs(cyan_cx - pink_cx) <= max(12.0, 0.06 * float(sw))
            and abs(cyan_cy - pink_cy) <= max(12.0, 0.06 * float(sh))
            and cyan_span_x > max(16.0, pink_span_x * 1.15)
            and cyan_span_y > max(16.0, pink_span_y * 1.15)
        )
        if is_concentric:
            rcx = pink_cx / max(1.0, float(sw))
            rcy = (pink_cy + y_lo) / max(1.0, float(sh))
            rx_rad = min(0.24, 110.0 / max(1.0, float(sw)))
            ry_rad = min(0.24, 110.0 / max(1.0, float(sh)))
            face_bbox = _normalize_bbox_list([rcx - rx_rad, rcy - ry_rad, rcx + rx_rad, rcy + ry_rad], sw, sh)
            if face_bbox is not None:
                eye_bbox, tail_rel = _derive_eye_and_tail_from_face(face_bbox)
                return _pack_faces([face_bbox], [eye_bbox], [tail_rel], "blueprint_reticle", 0.85)

    def _refine_component_face(
        fx0_raw: float,
        fy0_raw: float,
        fx1_raw: float,
        fy1_raw: float,
        mask_2d: np.ndarray | None = None,
    ) -> tuple[list[float], list[float], list[float]] | None:
        fw = fx1_raw - fx0_raw
        fh = fy1_raw - fy0_raw
        is_cu = pdata.get("shot_scale") in ("close_up", "extreme_close_up")
        # If a skin/warm-clothing cluster spans head + shoulders + arms on a non-closeup shot,
        # isolate the upper head peak rather than treating the whole torso/uniform as a face.
        if not is_cu and (fw > 0.46 or fh > 0.56):
            cap_h = min(0.42, max(0.24, fh * 0.42))
            fy1_raw = min(1.0, fy0_raw + cap_h)
            if mask_2d is not None:
                sy0 = max(0, int(fy0_raw * sh))
                sy1 = max(sy0 + 2, min(sh, int(fy1_raw * sh)))
                sx0 = max(0, int(fx0_raw * sw))
                sx1 = max(sx0 + 2, min(sw, int(fx1_raw * sw)))
                sub = mask_2d[sy0:sy1, sx0:sx1]
                ys, xs = np.where(sub)
                if xs.size >= 16:
                    x_lo = (sx0 + float(np.percentile(xs, 12))) / max(1.0, float(sw))
                    x_hi = (sx0 + float(np.percentile(xs, 88))) / max(1.0, float(sw))
                    y_lo = (sy0 + float(np.percentile(ys, 5))) / max(1.0, float(sh))
                    y_hi = (sy0 + float(np.percentile(ys, 95))) / max(1.0, float(sh))
                    if (x_hi - x_lo) > 0.34:
                        cx_m = (sx0 + float(np.median(xs))) / max(1.0, float(sw))
                        x_lo = max(fx0_raw, cx_m - 0.14)
                        x_hi = min(fx1_raw, cx_m + 0.14)
                    fx0_raw, fx1_raw = x_lo, max(x_lo + 0.08, x_hi)
                    fy0_raw, fy1_raw = y_lo, max(y_lo + 0.10, y_hi)
            fw = fx1_raw - fx0_raw
            fh = fy1_raw - fy0_raw
        if fh > fw * 1.32:
            fy1_raw = min(1.0, fy0_raw + min(fh, max(0.18, fw * 1.25)))
            fh = fy1_raw - fy0_raw
        pad_x = min(0.03, max(0.012, fw * 0.15)) if fw < 0.15 else max(0.03, fw * 0.10)
        pad_y_top = min(0.04, max(0.015, fh * 0.16)) if fh < 0.15 else max(0.04, fh * 0.16)
        pad_y_bot = min(0.02, max(0.008, fh * 0.08)) if fh < 0.15 else max(0.02, fh * 0.06)
        fx0 = max(0.0, fx0_raw - pad_x)
        fx1 = min(1.0, fx1_raw + pad_x)
        fy0 = max(0.0, fy0_raw - pad_y_top)
        fy1 = min(1.0, fy1_raw + pad_y_bot)
        fb = _normalize_bbox_list([fx0, fy0, fx1, fy1], sw, sh)
        if fb is None:
            return None
        px0, py0 = int(fb[0] * sw), int(fb[1] * sh)
        px1, py1 = max(px0 + 4, int(fb[2] * sw)), max(py0 + 4, int(fb[3] * sh))
        f_arr = arr[py0:py1, px0:px1]
        fh_px = f_arr.shape[0]
        band_start = int(fh_px * 0.15)
        band_end = max(band_start + 2, int(fh_px * 0.65))
        if f_arr.shape[1] > 2 and band_end > band_start:
            row_grad = np.mean(np.abs(np.diff(f_arr[band_start:band_end], axis=1)), axis=(1, 2))
            peak_rel_y = (band_start + int(np.argmax(row_grad))) / max(1.0, float(fh_px))
        else:
            peak_rel_y = 0.38
        fh_norm = fb[3] - fb[1]
        fw_norm = fb[2] - fb[0]
        eye_cy = fb[1] + peak_rel_y * fh_norm
        eye_half_h = max(0.045, fh_norm * 0.18)
        refined_eye = _normalize_bbox_list(
            [
                fb[0] + 0.04 * fw_norm,
                max(fb[1], eye_cy - eye_half_h),
                fb[2] - 0.04 * fw_norm,
                min(fb[3], eye_cy + eye_half_h),
            ],
            sw,
            sh,
        )
        eb, tr = _derive_eye_and_tail_from_face(fb, refined_eye)
        return fb, eb, tr

    # Tier 5A: Grid-connected Human & Anime Skin Cluster Detector (light ivory through deep brown)
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    sat = (max_rgb - min_rgb) / np.maximum(1.0, max_rgb)
    not_pure_white = ~((r > 246) & (g > 246) & (b > 246))
    warm_light_skin = (
        (r > 155)
        & (g > 105)
        & (b > 85)
        & ((r - b) > 8)
        & (r >= g * 0.92)
        & (r <= g * 1.55)
        & (g >= b * 0.88)
        & ((r + g + b) > 350)
        & (sat <= 0.54)
        & not_pure_white
    )
    warm_deep_skin = (
        (r >= 95)
        & (g >= 60)
        & (b >= 42)
        & (r > g * 1.04)
        & (r <= g * 1.58)
        & ((r - g) <= 75)
        & (g >= b * 0.90)
        & ((r - b) >= 14)
        & ((r + g + b) >= 210)
        & (sat <= 0.54)
        & not_pure_white
    )
    skin_mask = warm_light_skin | warm_deep_skin

    gh, gw = 32, 32
    cell_h = sh / float(gh)
    cell_w = sw / float(gw)
    grid_mass = np.zeros((gh, gw), dtype=np.float32)
    for gy_i in range(gh):
        r0 = int(gy_i * cell_h)
        r1 = max(r0 + 1, int((gy_i + 1) * cell_h))
        for gx_i in range(gw):
            c0 = int(gx_i * cell_w)
            c1 = max(c0 + 1, int((gx_i + 1) * cell_w))
            grid_mass[gy_i, gx_i] = float(np.mean(skin_mask[r0:r1, c0:c1]))

    active = (grid_mass >= 0.14) & (np.arange(gh)[:, None] < 28)
    visited = np.zeros((gh, gw), dtype=bool)
    scored_comps: list[tuple[float, float, float, float, float, float]] = []

    for sr in range(28):
        for sc in range(gw):
            if active[sr, sc] and not visited[sr, sc]:
                stack = [(sr, sc)]
                visited[sr, sc] = True
                cells = []
                total_mass = 0.0
                while stack:
                    cr, cc_i = stack.pop()
                    cells.append((cr, cc_i))
                    total_mass += float(grid_mass[cr, cc_i])
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = cr + dr, cc_i + dc
                            if 0 <= nr < 28 and 0 <= nc < gw and active[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                stack.append((nr, nc))
                if total_mass < 0.45:
                    continue
                min_r = min(c[0] for c in cells)
                max_r = max(c[0] for c in cells) + 1
                min_c = min(c[1] for c in cells)
                max_c = max(c[1] for c in cells) + 1
                cy_norm = ((min_r + max_r) * 0.5) / float(gh)
                comp_w = (max_c - min_c) / float(gw)
                comp_h = (max_r - min_r) / float(gh)
                aspect = comp_w / max(0.03, comp_h)
                upper_bonus = (
                    2.2
                    if cy_norm < 0.42
                    else (1.5 if cy_norm < 0.54 else (0.75 if cy_norm < 0.72 else 0.35))
                )
                shape_bonus = (
                    1.35
                    if (0.45 <= aspect <= 1.75 and comp_w <= 0.45)
                    else (0.45 if aspect > 2.1 else 1.0)
                )
                score = total_mass * upper_bonus * shape_bonus
                scored_comps.append(
                    (score, min_c / float(gw), min_r / float(gh), max_c / float(gw), max_r / float(gh), total_mass)
                )

    if scored_comps:
        scored_comps.sort(key=lambda item: item[0], reverse=True)
        top_score = scored_comps[0][0]
        skin_faces: list[list[float]] = []
        skin_eyes: list[list[float]] = []
        skin_tails: list[list[float]] = []
        best_mass = scored_comps[0][5]
        for sc_val, fx0_c, fy0_c, fx1_c, fy1_c, _mass_c in scored_comps:
            if len(skin_faces) >= 4:
                break
            if len(skin_faces) >= 1 and sc_val < top_score * 0.28:
                continue
            if len(skin_faces) >= 1:
                sy0 = max(0, int(fy0_c * sh))
                sy1 = max(sy0 + 1, min(sh, int(fy1_c * sh)))
                sx0 = max(0, int(fx0_c * sw))
                sx1 = max(sx0 + 1, min(sw, int(fx1_c * sw)))
                fill_density = float(np.mean(skin_mask[sy0:sy1, sx0:sx1]))
                cy_c = 0.5 * (fy0_c + fy1_c)
                if fill_density < 0.25 or cy_c > 0.72:
                    continue
            refined = _refine_component_face(fx0_c, fy0_c, fx1_c, fy1_c, mask_2d=skin_mask)
            if refined is None:
                continue
            fb_c, eb_c, tr_c = refined
            if any(
                _rect_intersection_area(tuple(fb_c), tuple(prev)) / max(1e-4, _rect_area(tuple(fb_c))) > 0.40
                for prev in skin_faces
            ):
                continue
            skin_faces.append(fb_c)
            skin_eyes.append(eb_c)
            skin_tails.append(tr_c)
        if skin_faces:
            conf = round(min(0.92, 0.45 + best_mass * 0.08), 2)
            return _pack_faces(skin_faces, skin_eyes, skin_tails, "skin_focal_cluster", conf)

    # Tier 5B: Cool Cyan / Monochrome / Stylized Sci-Fi Palette Detector
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    border_strip = np.concatenate(
        [
            arr[: max(2, int(sh * 0.06)), :, :].reshape(-1, 3),
            arr[:, : max(2, int(sw * 0.05)), :].reshape(-1, 3),
            arr[:, max(0, sw - max(2, int(sw * 0.05))) :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_strip, axis=0)
    bg_dist = np.sqrt(
        (r - float(bg_med[0])) ** 2 + (g - float(bg_med[1])) ** 2 + (b - float(bg_med[2])) ** 2
    )
    fg_mid_mask = (bg_dist > 52.0) & (luma >= 65.0) & (luma <= 238.0) & not_pure_white
    sclera_mask = (luma > 236.0) & (
        np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) < 35.0
    )

    fg_grid = np.zeros((gh, gw), dtype=np.float32)
    sc_grid = np.zeros((gh, gw), dtype=np.float32)
    for gy_i in range(28):
        r0 = int(gy_i * cell_h)
        r1 = max(r0 + 1, int((gy_i + 1) * cell_h))
        for gx_i in range(gw):
            c0 = int(gx_i * cell_w)
            c1 = max(c0 + 1, int((gx_i + 1) * cell_w))
            fg_grid[gy_i, gx_i] = float(np.mean(fg_mid_mask[r0:r1, c0:c1]))
            sc_grid[gy_i, gx_i] = float(np.mean(sclera_mask[r0:r1, c0:c1]))

    fg_active = fg_grid >= 0.22
    fg_visited = np.zeros((gh, gw), dtype=bool)
    cool_faces: list[list[float]] = []
    cool_eyes: list[list[float]] = []
    cool_tails: list[list[float]] = []
    cool_cands: list[tuple[float, float, float, float, float]] = []

    for sr in range(26):
        for sc in range(gw):
            if fg_active[sr, sc] and not fg_visited[sr, sc]:
                stack = [(sr, sc)]
                fg_visited[sr, sc] = True
                cells = []
                fg_mass = 0.0
                sc_mass = 0.0
                while stack:
                    cr, cc_i = stack.pop()
                    cells.append((cr, cc_i))
                    fg_mass += float(fg_grid[cr, cc_i])
                    sc_mass += float(sc_grid[cr, cc_i])
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = cr + dr, cc_i + dc
                            if 0 <= nr < 28 and 0 <= nc < gw and fg_active[nr, nc] and not fg_visited[nr, nc]:
                                fg_visited[nr, nc] = True
                                stack.append((nr, nc))
                min_r = min(c[0] for c in cells)
                max_r = max(c[0] for c in cells) + 1
                min_c = min(c[1] for c in cells)
                max_c = max(c[1] for c in cells) + 1
                comp_w = (max_c - min_c) / float(gw)
                comp_h = (max_r - min_r) / float(gh)
                if fg_mass >= 0.85 and 0.08 <= comp_w <= 0.72 and 0.10 <= comp_h <= 0.80 and sc_mass >= 0.04:
                    cool_cands.append(
                        (
                            fg_mass + sc_mass * 4.0,
                            min_c / float(gw),
                            min_r / float(gh),
                            max_c / float(gw),
                            max_r / float(gh),
                        )
                    )

    if cool_cands:
        cool_cands.sort(key=lambda item: item[0], reverse=True)
        for _, fx0_c, fy0_c, fx1_c, fy1_c in cool_cands[:4]:
            refined = _refine_component_face(fx0_c, fy0_c, fx1_c, fy1_c, mask_2d=fg_mid_mask)
            if refined is not None:
                fb_c, eb_c, tr_c = refined
                if not any(
                    _rect_intersection_area(tuple(fb_c), tuple(prev)) / max(1e-4, _rect_area(tuple(fb_c))) > 0.40
                    for prev in cool_faces
                ):
                    cool_faces.append(fb_c)
                    cool_eyes.append(eb_c)
                    cool_tails.append(tr_c)
        if cool_faces:
            return _pack_faces(cool_faces, cool_eyes, cool_tails, "stylized_head_eye_cluster", 0.76)

    # Tier 6: Close-up / crop_center fallback prior
    cc = pdata.get("crop_center")
    is_closeup = pdata.get("shot_scale") in ("close_up", "extreme_close_up")
    if is_closeup or (isinstance(cc, (list, tuple)) and len(cc) == 2):
        cx_n = float(cc[0]) if (isinstance(cc, (list, tuple)) and len(cc) == 2) else 0.5
        cy_n = float(cc[1]) if (isinstance(cc, (list, tuple)) and len(cc) == 2) else 0.35
        rx_n = 0.24 if is_closeup else 0.16
        ry_n = 0.22 if is_closeup else 0.16
        face_bbox = _normalize_bbox_list([cx_n - rx_n, cy_n - ry_n, cx_n + rx_n, cy_n + ry_n], sw, sh)
        if face_bbox is not None:
            eye_bbox, tail_rel = _derive_eye_and_tail_from_face(face_bbox)
            return _pack_faces([face_bbox], [eye_bbox], [tail_rel], "crop_center_prior", 0.40)

    return _pack_faces([], [], [], "fallback", 0.0)


def _box_point_distance(
    box: tuple[float, float, float, float],
    pt: tuple[float, float],
) -> float:
    """Euclidean distance from point `pt` to the nearest edge of `box` (0 if inside)."""
    dx = max(0.0, max(box[0] - pt[0], pt[0] - box[2]))
    dy = max(0.0, max(box[1] - pt[1], pt[1] - box[3]))
    return math.hypot(dx, dy)


def resolve_balloon_placement(
    slot_rgb: Image.Image,
    bw: float,
    bh: float,
    is_caption: bool,
    requested_pos: str | None,
    is_closeup: bool,
    face_info: dict[str, Any],
    placed_boxes: list[tuple[float, float, float, float]],
    occluding_boxes: list[tuple[float, float, float, float]] | None = None,
    slot_polygon_local: list[tuple[float, float]] | None = None,
    text: str = "",
    dialogue_font: str | None = None,
    target_face_px: tuple[float, float, float, float] | None = None,
    target_tail_px: tuple[float, float] | None = None,
    reading_direction: str = "ltr",
    prior_speech_boxes: list[tuple[float, float, float, float]] | None = None,
    speech_index: int = 0,
    total_speech_count: int = 1,
    is_scalloped: bool = False,
) -> tuple[str, tuple[float, float, float, float]]:
    """
    Resolve a `(bx0, by0, bx1, by1)` box (slot-local `[0..pw, 0..ph]`) avoiding ALL
    eye bands, floating inset occluders, prior balloons, and slanted-gutter cutoffs
    while keeping speech balloons close to their target speaker's head.
    """
    pw, ph = slot_rgb.size
    pad = 12.0
    bw = min(float(bw), max(96.0, pw - 2 * pad))
    bh = min(float(bh), max(44.0, ph - 2 * pad))
    is_ultrawide_strip = (float(pw) / max(1.0, float(ph))) >= 2.1

    raw_faces = face_info.get("all_face_bboxes") or (
        [face_info["face_bbox"]] if face_info.get("face_bbox") else []
    )
    faces_px: list[tuple[float, float, float, float]] = [
        (fb[0] * pw, fb[1] * ph, fb[2] * pw, fb[3] * ph)
        for fb in raw_faces
        if fb and len(fb) == 4
    ]

    raw_eyes = face_info.get("all_eye_band_bboxes") or (
        [face_info["eye_band_bbox"]] if face_info.get("eye_band_bbox") else []
    )
    eye_guards_px: list[tuple[float, float, float, float]] = [
        (
            max(0.0, eb[0] * pw - 8.0),
            max(0.0, eb[1] * ph - 10.0),
            min(float(pw), eb[2] * pw + 8.0),
            min(float(ph), eb[3] * ph + 10.0),
        )
        for eb in raw_eyes
        if eb and len(eb) == 4
    ]

    occluders_px = list(occluding_boxes or [])

    def _needed_height_for_width(cand_w: float) -> float:
        if not text:
            return bh
        if is_caption:
            c_font = get_comic_font(14, bold=True, font_id=dialogue_font)
            c_lines = wrap_vertical_manga_text(text, c_font, max(60, int(cand_w - 28)))
            return float(max(46, len(c_lines) * 18 + 20))
        b_font = get_comic_font(15, bold=True, font_id=dialogue_font)
        h_pad = max(62, int(cand_w * 0.34)) if is_scalloped else 36
        b_lines = wrap_vertical_manga_text(text, b_font, max(44, int(cand_w - h_pad)))
        min_bh = 60 if len(b_lines) == 1 else 88
        extra_v = 64 if is_scalloped else 36
        return float(max(min_bh, len(b_lines) * 19 + extra_v))

    candidates: dict[str, tuple[float, float, float, float]] = {
        "bottom_left": (pad, ph - bh - pad, pad + bw, ph - pad),
        "bottom_right": (pw - bw - pad, ph - bh - pad, pw - pad, ph - pad),
        "top_left": (pad, pad, pad + bw, pad + bh),
        "top_right": (pw - bw - pad, pad, pw - pad, pad + bh),
        "bottom_center": ((pw - bw) / 2.0, ph - bh - pad, (pw + bw) / 2.0, ph - pad),
        "mid_left": (pad, (ph - bh) / 2.0, pad + bw, (ph + bh) / 2.0),
        "mid_right": (pw - bw - pad, (ph - bh) / 2.0, pw - pad, (ph + bh) / 2.0),
        "top_center": ((pw - bw) / 2.0, pad, (pw + bw) / 2.0, pad + bh),
        "mid_center": ((pw - bw) / 2.0, (ph - bh) / 2.0, (pw + bw) / 2.0, (ph + bh) / 2.0),
    }

    anchor_guard = (
        target_face_px
        if target_face_px is not None
        else (faces_px[0] if faces_px else (eye_guards_px[0] if eye_guards_px else None))
    )
    if anchor_guard is not None:
        gx0, gy0, gx1, gy1 = anchor_guard
        gh = max(24.0, gy1 - gy0)
        head_y0 = max(pad, min(ph - bh - pad, gy0 - 0.12 * gh))

        # Head-adjacent speech balloon candidates (beside & above speaker's head)
        head_gap = max(44.0, min(68.0, 0.05 * float(pw))) if is_ultrawide_strip else 14.0
        if not is_caption:
            if gx0 - head_gap - bw >= pad:
                bx0 = max(pad, gx0 - head_gap - bw)
                candidates["beside_head_left"] = (bx0, head_y0, bx0 + bw, head_y0 + bh)
                candidates["above_head_left"] = (bx0, pad, bx0 + bw, pad + bh)
            if gx1 + head_gap + bw <= pw - pad:
                bx0 = min(pw - pad - bw, gx1 + head_gap)
                candidates["beside_head_right"] = (bx0, head_y0, bx0 + bw, head_y0 + bh)
                candidates["above_head_right"] = (bx0, pad, bx0 + bw, pad + bh)

        below_space = ph - (gy1 + 8.0) - 8.0
        if below_space >= bh:
            candidates["below_face_left"] = (8.0, ph - bh - 8.0, 8.0 + bw, ph - 8.0)
            candidates["below_face_right"] = (pw - bw - 8.0, ph - bh - 8.0, pw - 8.0, ph - 8.0)
        elif below_space >= 54.0 and pw >= bw * 1.35:
            wide_w = min(pw - 16.0, max(bw * 1.45, 260.0))
            req_h = _needed_height_for_width(wide_w)
            if req_h <= below_space:
                candidates["below_face_wide_left"] = (8.0, ph - req_h - 8.0, 8.0 + wide_w, ph - 8.0)
                candidates["below_face_wide_right"] = (pw - wide_w - 8.0, ph - req_h - 8.0, pw - 8.0, ph - 8.0)

        above_space = gy0 - 16.0
        if above_space >= bh:
            candidates["above_face_left"] = (8.0, 8.0, 8.0 + bw, 8.0 + bh)
            candidates["above_face_right"] = (pw - bw - 8.0, 8.0, pw - 8.0, 8.0 + bh)

        min_narrow_w = 160.0 if len(text or "") > 45 else 128.0
        if gx0 - 16.0 >= min_narrow_w:
            avail_w = min(bw, gx0 - 16.0)
            req_h = min(ph - 20.0, max(bh, _needed_height_for_width(avail_w)))
            if req_h <= ph - 20.0 and req_h <= avail_w * 1.45:
                candidates["left_of_face"] = (8.0, ph - req_h - 10.0, 8.0 + avail_w, ph - 10.0)
                side_y0 = max(pad, min(ph - req_h - pad, head_y0))
                candidates["beside_face_narrow_left"] = (
                    max(pad, gx0 - 12.0 - avail_w),
                    side_y0,
                    max(pad, gx0 - 12.0 - avail_w) + avail_w,
                    side_y0 + req_h,
                )
        if pw - (gx1 + 16.0) >= min_narrow_w:
            avail_w = min(bw, pw - gx1 - 16.0)
            req_h = min(ph - 20.0, max(bh, _needed_height_for_width(avail_w)))
            if req_h <= ph - 20.0 and req_h <= avail_w * 1.45:
                candidates["right_of_face"] = (pw - avail_w - 8.0, ph - req_h - 10.0, pw - 8.0, ph - 10.0)
                side_y0 = max(pad, min(ph - req_h - pad, head_y0))
                rx0 = min(pw - pad - avail_w, gx1 + 12.0)
                candidates["beside_face_narrow_right"] = (rx0, side_y0, rx0 + avail_w, side_y0 + req_h)

    for occ_idx, occ in enumerate(occluders_px[:3]):
        ox0, oy0, ox1, _oy1 = occ
        if oy0 - bh - 12.0 >= pad:
            candidates[f"above_inset_left_{occ_idx}"] = (pad, oy0 - bh - 12.0, pad + bw, oy0 - 12.0)
            candidates[f"above_inset_right_{occ_idx}"] = (pw - bw - pad, oy0 - bh - 12.0, pw - pad, oy0 - 12.0)
        if ox0 - bw - 12.0 >= pad:
            candidates[f"left_of_inset_{occ_idx}"] = (ox0 - bw - 12.0, ph - bh - pad, ox0 - 12.0, ph - pad)
        if pw - (ox1 + 12.0) >= bw + pad:
            candidates[f"right_of_inset_{occ_idx}"] = (ox1 + 12.0, ph - bh - pad, ox1 + 12.0 + bw, ph - pad)

    for p_idx, prev in enumerate(placed_boxes[:4]):
        py0 = prev[1]
        py1 = prev[3]
        if py0 - bh - 10.0 >= pad:
            candidates[f"above_placed_left_{p_idx}"] = (pad, py0 - bh - 10.0, pad + bw, py0 - 10.0)
            candidates[f"above_placed_right_{p_idx}"] = (
                pw - bw - pad,
                py0 - bh - 10.0,
                pw - pad,
                py0 - 10.0,
            )
        if py1 + 10.0 + bh <= ph - pad:
            candidates[f"below_placed_left_{p_idx}"] = (pad, py1 + 10.0, pad + bw, py1 + 10.0 + bh)
            candidates[f"below_placed_right_{p_idx}"] = (
                pw - bw - pad,
                py1 + 10.0,
                pw - pad,
                py1 + 10.0 + bh,
            )

    req_norm = _normalize_pos_token(requested_pos)
    diag = max(1.0, math.hypot(float(pw), float(ph)))
    speaker_anchor_pt: tuple[float, float] | None = target_tail_px
    if speaker_anchor_pt is None and anchor_guard is not None:
        speaker_anchor_pt = (
            (anchor_guard[0] + anchor_guard[2]) * 0.5,
            anchor_guard[1] + 0.72 * (anchor_guard[3] - anchor_guard[1]),
        )

    def _candidate_cost(name: str, box: tuple[float, float, float, float]) -> float:
        b_area = _rect_area(box)
        cost = 0.0

        max_eye_ov = 0.0
        for eg in eye_guards_px:
            eye_inter = _rect_intersection_area(box, eg)
            if eye_inter > 0.0:
                e_ov = eye_inter / max(1.0, min(b_area, _rect_area(eg)))
                max_eye_ov = max(max_eye_ov, e_ov)
                cost += 10000.0 * e_ov + 500.0

        max_occ_ov = 0.0
        for occ in occluders_px:
            occ_inter = _rect_intersection_area(box, occ)
            if occ_inter > 0.0:
                o_ov = occ_inter / max(1.0, min(b_area, _rect_area(occ)))
                max_occ_ov = max(max_occ_ov, o_ov)
                cost += 8500.0 * o_ov + 380.0

        max_placed_ov = 0.0
        for prev in placed_boxes:
            padded_prev = (prev[0] - 8.0, prev[1] - 8.0, prev[2] + 8.0, prev[3] + 8.0)
            raw_inter = _rect_intersection_area(box, prev)
            pad_inter = _rect_intersection_area(box, padded_prev)
            if raw_inter > 0.0:
                p_ov = raw_inter / max(1.0, min(b_area, _rect_area(prev)))
                max_placed_ov = max(max_placed_ov, p_ov)
                cost += 14000.0 * p_ov + 700.0
            elif pad_inter > 0.0:
                g_ov = pad_inter / max(1.0, min(b_area, _rect_area(padded_prev)))
                max_placed_ov = max(max_placed_ov, g_ov)
                cost += 1600.0 * g_ov + 100.0

        max_face_ov = 0.0
        for fp in faces_px:
            # Extend head guard upward (and laterally on ultra-wide strips) so balloons
            # never abut hairlines, hats, crowns, ears, or tiaras.
            fh_fp = max(20.0, fp[3] - fp[1])
            fw_fp = max(20.0, fp[2] - fp[0])
            crown_pad = min(0.16 * ph, 0.38 * fh_fp) if not is_caption else 0.0
            side_pad = min(0.04 * float(pw), 0.22 * fw_fp) if (is_ultrawide_strip and not is_caption) else 0.0
            guarded_fp = (
                max(0.0, fp[0] - side_pad),
                max(0.0, fp[1] - crown_pad),
                min(float(pw), fp[2] + side_pad),
                fp[3],
            )
            f_inter = _rect_intersection_area(box, guarded_fp)
            if f_inter > 0.0:
                f_ov = f_inter / max(1.0, min(b_area, _rect_area(guarded_fp)))
                max_face_ov = max(max_face_ov, f_ov)
                cost += 800.0 * f_ov + (40.0 if not is_caption else 15.0)

            if not is_caption and not is_closeup:
                torso_box = (
                    max(0.0, fp[0] - 0.35 * fw_fp),
                    fp[3],
                    min(float(pw), fp[2] + 0.35 * fw_fp),
                    min(float(ph), fp[3] + 1.1 * fh_fp),
                )
                t_inter = _rect_intersection_area(box, torso_box)
                if t_inter > 0.0:
                    t_ov = t_inter / max(1.0, min(b_area, _rect_area(torso_box)))
                    cost += 120.0 * t_ov

        if not is_caption and slot_polygon_local and len(slot_polygon_local) >= 3:
            sample_pts = [
                (box[0] + 8.0, box[1] + 8.0),
                (box[2] - 8.0, box[1] + 8.0),
                (box[0] + 8.0, box[3] - 8.0),
                (box[2] - 8.0, box[3] - 8.0),
            ]
            outside_cnt = sum(1 for pt in sample_pts if not _point_in_polygon(pt, slot_polygon_local))
            if outside_cnt > 0:
                cost += outside_cnt * 65.0

        if (
            not is_caption
            and is_closeup
            and (total_speech_count <= 1 or speech_index == total_speech_count - 1)
            and name in (
                "top_left",
                "top_right",
                "top_center",
                "above_face_left",
                "above_face_right",
                "above_head_left",
                "above_head_right",
            )
        ):
            if not faces_px or ((faces_px[0][1] + faces_px[0][3]) * 0.5) < ph * 0.58:
                cost += 25.0

        cost += _score_corner_collision(slot_rgb, (int(box[0]), int(box[1]), int(box[2]), int(box[3])))

        # Keep speech balloons visually anchored near their speaker's head instead of far corners or knees
        if not is_caption and speaker_anchor_pt is not None:
            norm_dist = _box_point_distance(box, speaker_anchor_pt) / diag
            cost += 24.0 * norm_dist
            if not is_closeup and anchor_guard is not None:
                # Strongly discourage parking a speech balloon far below the speaker's head/torso
                if box[1] > anchor_guard[3] + 0.25 * ph:
                    cost += 45.0
            if not is_closeup and target_face_px is not None and len(faces_px) >= 2:
                box_cx = (box[0] + box[2]) * 0.5
                target_cx = (target_face_px[0] + target_face_px[2]) * 0.5
                target_cy = (target_face_px[1] + target_face_px[3]) * 0.5
                other_cxs = [
                    (fp[0] + fp[2]) * 0.5
                    for fp in faces_px
                    if math.hypot((fp[0] + fp[2]) * 0.5 - target_cx, (fp[1] + fp[3]) * 0.5 - target_cy) > 0.08 * pw
                ]
                if other_cxs:
                    dist_to_target = abs(box_cx - target_cx)
                    min_other_dist = min(abs(box_cx - ocx) for ocx in other_cxs)
                    if dist_to_target > min_other_dist + 40.0:
                        cost += 95.0

        # Preserve chronological comic reading order across multiple speech balloons in the same panel
        if not is_caption:
            is_rtl_order = str(reading_direction or "ltr").strip().lower() == "rtl"
            if total_speech_count >= 2 and speech_index < total_speech_count - 1:
                box_cx = (box[0] + box[2]) * 0.5
                if box[1] > ph * 0.56:
                    cost += 55.0 if speech_index == 0 else 45.0
                    # If forced onto the bottom row, stay on the leading horizontal side (not center/trailing)
                    # so the final balloon can sit cleanly beside it in reading order without overlap.
                    if not is_rtl_order and box_cx > pw * 0.42:
                        cost += 35.0
                    elif is_rtl_order and box_cx < pw * 0.58:
                        cost += 35.0
                elif box[1] < ph * 0.42:
                    cost -= 8.0
                if speech_index == 0:
                    if is_rtl_order and box_cx < pw * 0.45:
                        cost += 28.0
                    elif not is_rtl_order and box_cx > pw * 0.55:
                        cost += 12.0
            for prev_sp in (prior_speech_boxes or []):
                # Later speech balloon must not sit strictly above an earlier speech balloon
                if box[1] < prev_sp[1] - 24.0:
                    cost += 320.0 + 4.0 * (prev_sp[1] - box[1])
                else:
                    box_cy = (box[1] + box[3]) * 0.5
                    prev_cy = (prev_sp[1] + prev_sp[3]) * 0.5
                    if abs(box_cy - prev_cy) < 42.0:
                        if not is_rtl_order and box[0] < prev_sp[0] - 20.0:
                            cost += 180.0
                        elif is_rtl_order and box[2] > prev_sp[2] + 20.0:
                            cost += 180.0

        clean_slot = (
            max_eye_ov == 0.0
            and max_occ_ov == 0.0
            and max_placed_ov == 0.0
            and max_face_ov < 0.08
        )
        if req_norm not in ("", "auto"):
            if name == req_norm and clean_slot:
                cost -= 2.5
            elif clean_slot and not is_caption:
                if req_norm in ("top_center", "top_left", "top_right") and (
                    name.startswith(("top_", "above_", "beside_head_", "beside_face_"))
                ):
                    cost -= 1.2
                elif req_norm in ("bottom_center", "bottom_left", "bottom_right") and (
                    name.startswith(("bottom_", "below_"))
                ):
                    cost -= 1.0
                elif req_norm.endswith("_left") and name.endswith("_left"):
                    cost -= 0.8
                elif req_norm.endswith("_right") and name.endswith("_right"):
                    cost -= 0.8
                else:
                    cost += 0.35
            elif name != req_norm:
                cost += 0.35
        else:
            is_rtl = str(reading_direction or "ltr").strip().lower() == "rtl"
            if is_caption and name == ("top_right" if is_rtl else "top_left") and clean_slot:
                cost -= 1.2
            elif not is_caption and clean_slot:
                if is_closeup and name in ("bottom_left", "bottom_right", "below_face_left", "below_face_right"):
                    cost -= 0.25
                elif not is_closeup and name.startswith(
                    ("above_head_right", "beside_head_right", "top_right", "top_left")
                    if is_rtl
                    else ("beside_head_", "above_head_", "top_left", "top_right")
                ):
                    cost -= 0.55

        return cost

    best_name, best_box = min(candidates.items(), key=lambda kv: _candidate_cost(kv[0], kv[1]))
    return best_name, best_box


def _positive_dim_or(raw_val: Any, default: int) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return default
    try:
        num = float(raw_val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num) or num <= 0:
        return default
    return int(round(num))


def _apply_cross_gutter_nudge(
    canvas_box: tuple[float, float, float, float],
    slot_bbox: tuple[float, float, float, float],
    *,
    canvas_size: tuple[int, int],
    reading_direction: str = "ltr",
    avoid_boxes: list[tuple[float, float, float, float]] | None = None,
    bleed_px: float = 24.0,
    is_caption: bool = False,
) -> tuple[tuple[float, float, float, float], bool]:
    """Allow a balloon/caption/SFX to step naturally across an interior panel border & gutter.

    Real graphic novels bridge panel gutters on >50% of tiered pages to pull the reader's eye
    from panel to panel. Shifts are strictly bounded to page safe trim and rejected if they
    would collide with faces, eyes, covers, or already-placed balloons.
    """
    bx0, by0, bx1, by1 = canvas_box
    x0, y0, x1, y1 = (float(slot_bbox[0]), float(slot_bbox[1]), float(slot_bbox[2]), float(slot_bbox[3]))
    cw, ch = float(canvas_size[0]), float(canvas_size[1])
    pw = max(1.0, x1 - x0)
    ph = max(1.0, y1 - y0)
    bw = bx1 - bx0
    bh = by1 - by0

    # Trim boundaries: stay clear of interior folio header bar (y=0..55) and outer trim border
    safe_l, safe_t, safe_r, safe_b = 18.0, 66.0, cw - 18.0, ch - 18.0
    # Interior gutters exist where the panel border is inset from outer page trim
    can_top = y0 >= 84.0
    can_bottom = y1 <= ch - 52.0
    can_left = x0 >= 44.0
    can_right = x1 <= cw - 44.0

    # Measure proximity of each balloon edge to its panel border
    dist_top = bx_d_t = max(0.0, by0 - y0)
    dist_bottom = max(0.0, y1 - by1)
    dist_left = max(0.0, bx0 - x0)
    dist_right = max(0.0, x1 - bx1)

    # Prefer bridging edges that are close to an interior gutter and reinforce reading flow
    candidates: list[tuple[float, float, float]] = []  # (priority_dist, dx, dy)
    step = max(16.0, min(36.0, float(bleed_px)))
    vert_step = step * (0.85 if is_caption else 1.0)
    horiz_step = step * (0.80 if is_caption else 1.0)

    if can_top and dist_top <= ph * 0.28:
        candidates.append((dist_top, 0.0, -(dist_top + vert_step)))
    if can_bottom and dist_bottom <= ph * 0.28:
        candidates.append((dist_bottom - 4.0, 0.0, dist_bottom + vert_step))
    if can_right and dist_right <= pw * 0.28:
        bias = -6.0 if reading_direction == "ltr" else 4.0
        candidates.append((dist_right + bias, dist_right + horiz_step, 0.0))
    if can_left and dist_left <= pw * 0.28:
        bias = -6.0 if reading_direction == "rtl" else 4.0
        candidates.append((dist_left + bias, -(dist_left + horiz_step), 0.0))

    # Fallback: if explicitly requested cross_gutter but placed mid-panel, step toward nearest interior edge
    if not candidates:
        if can_top and dist_top <= dist_bottom:
            candidates.append((bx_d_t, 0.0, -(dist_top + vert_step)))
        elif can_bottom:
            candidates.append((dist_bottom, 0.0, dist_bottom + vert_step))
        elif can_right:
            candidates.append((dist_right, dist_right + horiz_step, 0.0))
        elif can_left:
            candidates.append((dist_left, -(dist_left + horiz_step), 0.0))

    candidates.sort(key=lambda item: item[0])
    guards = list(avoid_boxes or [])

    for _prio, dx, dy in candidates:
        # Cap outward overhang so at least ~45% of the balloon stays anchored over its home panel
        max_dx = min(bw * 0.45, 42.0)
        max_dy = min(bh * 0.45, 40.0)
        nx0 = bx0 + max(-max_dx, min(max_dx, dx))
        ny0 = by0 + max(-max_dy, min(max_dy, dy))
        nx0 = max(safe_l, min(safe_r - bw, nx0))
        ny0 = max(safe_t, min(safe_b - bh, ny0))
        cand = (nx0, ny0, nx0 + bw, ny0 + bh)

        # Must actually cross at least one border of slot_bbox by >= 6px
        crossed = (
            cand[0] <= x0 - 6.0
            or cand[1] <= y0 - 6.0
            or cand[2] >= x1 + 6.0
            or cand[3] >= y1 + 6.0
        )
        if not crossed:
            continue
        collides = any(
            _rect_intersection_area(
                cand,
                (g[0] - 4.0, g[1] - 4.0, g[2] + 4.0, g[3] + 4.0),
            )
            > 0.0
            for g in guards
        )
        if not collides:
            return cand, True

    return canvas_box, False


def render_panel_lettering(
    canvas: Image.Image,
    slot: dict[str, Any],
    panel_data: dict[str, Any] | Slot,
    slot_rgb_override: Image.Image | None = None,
    occluding_canvas_boxes: list[tuple[float, float, float, float]] | None = None,
    page_placed_canvas_boxes: list[tuple[float, float, float, float]] | None = None,
    dialogue_font: str | None = None,
    sfx_font: str | None = None,
    reading_direction: str = "ltr",
    render_mode: str = "color",
    accent_color: str = "#E5484D",
    cast_names: dict[str, str] | None = None,
    dynamic_gutter_crossing: bool = False,
    neighbor_eye_guards_canvas: list[tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """
    Render dialogue balloons, narrative captions, and SFX for a panel after panels
    and floating insets have been composited.
    """
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = slot["bbox"]
    pw = x1 - x0
    ph = y1 - y0
    font = get_comic_font(15, bold=True, font_id=dialogue_font)
    pdata = normalize_panel_data(panel_data)

    owns_slot_rgb = slot_rgb_override is None
    slot_rgb = slot_rgb_override if slot_rgb_override is not None else canvas.crop((x0, y0, x1, y1))
    try:
        face_info = detect_face_and_eye_regions(slot_rgb, pdata)

        all_eye_guards_canvas: list[tuple[float, float, float, float]] = []
        for eb in face_info.get("all_eye_band_bboxes") or (
            [face_info["eye_band_bbox"]] if face_info["eye_band_bbox"] is not None else []
        ):
            all_eye_guards_canvas.append(
                (
                    x0 + eb[0] * pw - 6.0,
                    y0 + eb[1] * ph - 8.0,
                    x0 + eb[2] * pw + 6.0,
                    y0 + eb[3] * ph + 8.0,
                )
            )
        eye_guard_canvas: tuple[float, float, float, float] | None = (
            all_eye_guards_canvas[0] if all_eye_guards_canvas else None
        )

        local_occluders: list[tuple[float, float, float, float]] = []
        for cbox in list(occluding_canvas_boxes or []) + list(page_placed_canvas_boxes or []):
            if _rect_intersection_area(cbox, (float(x0), float(y0), float(x1), float(y1))) > 0.0:
                local_occluders.append(
                    (
                        max(0.0, cbox[0] - x0),
                        max(0.0, cbox[1] - y0),
                        min(float(pw), cbox[2] - x0),
                        min(float(ph), cbox[3] - y0),
                    )
                )

        slot_poly_local = [(float(px - x0), float(py - y0)) for px, py in (slot.get("polygon") or [])]
        raw_all_faces = face_info.get("all_face_bboxes") or (
            [face_info["face_bbox"]] if face_info.get("face_bbox") else []
        )
        raw_all_tails = face_info.get("all_tail_targets") or [face_info["tail_target"]]
        # Pair faces & tails and sort left-to-right so multi-speaker panels assign distinct speakers cleanly
        paired_faces_tails: list[tuple[list[float] | None, list[float]]] = []
        if raw_all_faces:
            for idx_f, fb in enumerate(raw_all_faces):
                tr = raw_all_tails[idx_f] if idx_f < len(raw_all_tails) else _derive_eye_and_tail_from_face(fb)[1]
                paired_faces_tails.append((fb, tr))
            paired_faces_tails.sort(
                key=lambda item: (
                    (float(item[0][0]) + float(item[0][2])) * 0.5
                    if item[0] is not None
                    else float(item[1][0])
                )
            )
        else:
            for tr in raw_all_tails:
                paired_faces_tails.append((None, tr))

        speaker_to_face_idx: dict[str, int] = {}
        used_face_indices: set[int] = set()
        explicit_speaker_faces: dict[str, list[float]] = {}
        raw_spk_map = pdata.get("speaker_face_bboxes")
        if isinstance(raw_spk_map, dict):
            for sk, sv in raw_spk_map.items():
                nb = _normalize_bbox_list(sv, pw, ph)
                clean_sk = str(sk or "").strip().lower()
                if clean_sk and nb is not None:
                    explicit_speaker_faces[clean_sk] = nb

        _TITLE_STOPWORDS = frozenset(
            {
                "the",
                "sir",
                "mrs",
                "miss",
                "lady",
                "lord",
                "king",
                "queen",
                "prince",
                "princess",
                "captain",
                "capt",
                "doctor",
                "doc",
                "prof",
                "professor",
                "detective",
                "officer",
                "agent",
                "inspector",
                "master",
                "chief",
                "general",
                "major",
                "sergeant",
                "big",
                "bad",
                "old",
                "young",
                "little",
            }
        )

        def _norm_spk_key(raw_s: str) -> str:
            return " ".join(re.findall(r"[a-z0-9]+", raw_s.strip().lower()))

        eff_cast_names: dict[str, str] = {}
        if isinstance(cast_names, dict):
            for ck, cv in cast_names.items():
                if str(ck or "").strip() and str(cv or "").strip():
                    eff_cast_names[str(ck).strip()] = str(cv).strip()
        if isinstance(pdata.get("cast_names"), dict):
            for ck, cv in pdata["cast_names"].items():
                if str(ck or "").strip() and str(cv or "").strip():
                    eff_cast_names.setdefault(str(ck).strip(), str(cv).strip())

        bound_cast_ids: list[str] = [
            str(cid).strip()
            for cid in (pdata.get("character_profile_ids") or [])
            if str(cid or "").strip()
        ]
        prompt_source_parts = [
            *(str(c or "") for c in (pdata.get("chunks") or [])),
            *(str(c or "") for c in (pdata.get("positive_chunks") or [])),
            str(pdata.get("prompt") or ""),
            str(pdata.get("action_prompt") or ""),
        ]
        prompt_clauses = [
            cl.strip().lower()
            for part in prompt_source_parts
            if part.strip()
            for cl in re.split(r"[,;.\n]+", part)
            if cl.strip()
        ]

        def _cast_candidate_labels(cid: str) -> list[str]:
            labels = [cid]
            if cid in eff_cast_names:
                labels.append(eff_cast_names[cid])
            else:
                low_cid = cid.lower()
                for ek, ev in eff_cast_names.items():
                    if ek.lower() == low_cid:
                        labels.append(ev)
                        break
            return labels

        def _distinct_tokens_for_label(raw_lbl: str) -> set[str]:
            toks = {
                tok
                for tok in re.findall(r"[a-z0-9]+", raw_lbl.strip().lower())
                if len(tok) >= 3 and tok not in _TITLE_STOPWORDS
            }
            if not toks:
                toks = {
                    tok
                    for tok in re.findall(r"[a-z0-9]+", raw_lbl.strip().lower())
                    if len(tok) >= 2 and tok not in _TITLE_STOPWORDS
                }
            return toks

        all_cast_tokens_by_idx: list[set[str]] = [
            set().union(*(_distinct_tokens_for_label(lbl) for lbl in _cast_candidate_labels(cid)))
            for cid in bound_cast_ids
        ]

        def _match_speaker_to_cast(spk_name: str) -> tuple[int | None, set[str]]:
            low = spk_name.strip().lower()
            spk_tokens = _distinct_tokens_for_label(low)
            if not bound_cast_ids or not low:
                return None, spk_tokens
            norm_spk = _norm_spk_key(low)
            best_idx: int | None = None
            best_score = 0
            for idx_c, cid in enumerate(bound_cast_ids):
                for lbl in _cast_candidate_labels(cid):
                    norm_lbl = _norm_spk_key(lbl)
                    lbl_tokens = _distinct_tokens_for_label(lbl)
                    score = 0
                    if norm_spk and norm_spk == norm_lbl:
                        score = 100
                    else:
                        overlap = spk_tokens & lbl_tokens
                        if overlap:
                            score = 50 + 20 * len(overlap) - 2 * len(spk_tokens ^ lbl_tokens)
                        elif (
                            len(norm_spk) >= 3
                            and len(norm_lbl) >= 3
                            and norm_spk not in _TITLE_STOPWORDS
                            and norm_lbl not in _TITLE_STOPWORDS
                            and (norm_spk in norm_lbl or norm_lbl in norm_spk)
                        ):
                            score = 25
                    if score > best_score:
                        best_score = score
                        best_idx = idx_c
            if best_idx is not None:
                spk_tokens = spk_tokens | all_cast_tokens_by_idx[best_idx]
            return best_idx, spk_tokens

        def _infer_prompt_positional_cue(
            spk_tokens: set[str],
            matched_cast_idx: int | None,
        ) -> str | None:
            if not spk_tokens or not prompt_clauses:
                return None
            for clause in prompt_clauses:
                has_speaker = any(re.search(rf"\b{re.escape(tok)}\b", clause) for tok in spk_tokens)
                if not has_speaker:
                    continue
                for tok in spk_tokens:
                    m_after = re.search(
                        rf"\b{re.escape(tok)}\b(?:\s+\w+){{0,4}}\s+(?:on\s+the\s+|at\s+the\s+|in\s+the\s+|to\s+the\s+)?(left|right|foreground|seated)\b",
                        clause,
                    )
                    if m_after:
                        return m_after.group(1)
                    m_before = re.search(
                        rf"\b(left|right|foreground|seated)\b(?:\s+\w+){{0,4}}\s+{re.escape(tok)}\b",
                        clause,
                    )
                    if m_before:
                        return m_before.group(1)
                other_cast_in_clause = any(
                    idx_other != matched_cast_idx
                    and any(
                        re.search(rf"\b{re.escape(otok)}\b", clause)
                        for otok in otoks
                        if otok not in spk_tokens
                    )
                    for idx_other, otoks in enumerate(all_cast_tokens_by_idx)
                )
                if not other_cast_in_clause:
                    m_clause = re.search(r"\b(left|right|foreground|seated)\b", clause)
                    if m_clause:
                        return m_clause.group(1)
            return None

        def _match_explicit_speaker_face(spk_name: str) -> list[float] | None:
            if not explicit_speaker_faces:
                return None
            low = spk_name.strip().lower()
            if not low:
                return None
            if low in explicit_speaker_faces:
                return explicit_speaker_faces[low]
            norm_spk = _norm_spk_key(low)
            spk_all_tokens = {tok for tok in re.findall(r"[a-z0-9]+", low) if len(tok) >= 2}
            spk_distinct = {tok for tok in spk_all_tokens if len(tok) >= 3 and tok not in _TITLE_STOPWORDS}

            best_score = 0
            best_rect: list[float] | None = None
            for k, rect in explicit_speaker_faces.items():
                norm_k = _norm_spk_key(k)
                if norm_spk and norm_spk == norm_k:
                    return rect
                k_all_tokens = {tok for tok in re.findall(r"[a-z0-9]+", k) if len(tok) >= 2}
                k_distinct = {tok for tok in k_all_tokens if len(tok) >= 3 and tok not in _TITLE_STOPWORDS}
                distinct_overlap = spk_distinct & k_distinct
                score = 0
                if distinct_overlap:
                    sym_diff = len(spk_distinct ^ k_distinct)
                    score = 50 + 20 * len(distinct_overlap) - 2 * sym_diff
                elif (
                    len(norm_spk) >= 3
                    and len(norm_k) >= 3
                    and (norm_spk not in _TITLE_STOPWORDS)
                    and (norm_k not in _TITLE_STOPWORDS)
                    and (norm_spk in norm_k or norm_k in norm_spk)
                ):
                    score = 25
                elif not spk_distinct and spk_all_tokens and (spk_all_tokens & k_all_tokens):
                    score = 5
                if score > best_score:
                    best_score = score
                    best_rect = rect
            return best_rect

        def _assign_speaker_target(
            spk_name: str,
            req_pos_raw: str,
            explicit_tail_raw: Any,
            cur_speech_idx: int,
        ) -> tuple[tuple[float, float, float, float] | None, list[float], bool]:
            if explicit_tail_raw is not None and len(explicit_tail_raw) == 2:
                et = [float(explicit_tail_raw[0]), float(explicit_tail_raw[1])]
                nearest_fb: tuple[float, float, float, float] | None = None
                if paired_faces_tails and any(p[0] is not None for p in paired_faces_tails):
                    best_p = min(
                        (p for p in paired_faces_tails if p[0] is not None),
                        key=lambda p: math.hypot(p[1][0] - et[0], p[1][1] - et[1]),
                    )
                    if best_p[0] is not None:
                        nearest_fb = (
                            best_p[0][0] * pw,
                            best_p[0][1] * ph,
                            best_p[0][2] * pw,
                            best_p[0][3] * ph,
                        )
                return nearest_fb, et, False

            matched_spk_fb = _match_explicit_speaker_face(spk_name)
            if matched_spk_fb is not None:
                _, tr_matched = _derive_eye_and_tail_from_face(matched_spk_fb)
                if paired_faces_tails:
                    nearest_idx = min(
                        range(len(paired_faces_tails)),
                        key=lambda i: math.hypot(
                            paired_faces_tails[i][1][0] - tr_matched[0],
                            paired_faces_tails[i][1][1] - tr_matched[1],
                        ),
                    )
                    nearest_dist = math.hypot(
                        paired_faces_tails[nearest_idx][1][0] - tr_matched[0],
                        paired_faces_tails[nearest_idx][1][1] - tr_matched[1],
                    )
                    if nearest_dist <= 0.25:
                        used_face_indices.add(nearest_idx)
                        spk_key_m = spk_name.strip().lower() or f"_speech_{cur_speech_idx}"
                        speaker_to_face_idx[spk_key_m] = nearest_idx
                fb_px = (
                    matched_spk_fb[0] * pw,
                    matched_spk_fb[1] * ph,
                    matched_spk_fb[2] * pw,
                    matched_spk_fb[3] * ph,
                )
                return fb_px, tr_matched, True

            if not paired_faces_tails:
                return None, list(face_info["tail_target"]), False
            if len(paired_faces_tails) == 1:
                fb0, tr0 = paired_faces_tails[0]
                fb_px = (fb0[0] * pw, fb0[1] * ph, fb0[2] * pw, fb0[3] * ph) if fb0 else None
                return fb_px, list(tr0), False

            spk_key = spk_name.strip().lower() or f"_speech_{cur_speech_idx}"
            if spk_key in speaker_to_face_idx:
                f_idx = speaker_to_face_idx[spk_key]
            else:
                norm_p = _normalize_pos_token(req_pos_raw)
                avail = [i for i in range(len(paired_faces_tails)) if i not in used_face_indices]
                if not avail:
                    avail = list(range(len(paired_faces_tails)))
                matched_cast_idx, spk_tokens = _match_speaker_to_cast(spk_name)
                pos_cue = _infer_prompt_positional_cue(spk_tokens, matched_cast_idx)
                if pos_cue == "left":
                    f_idx = avail[0]
                elif pos_cue == "right":
                    f_idx = avail[-1]
                elif pos_cue == "foreground":
                    f_idx = max(
                        avail,
                        key=lambda i: (
                            (float(paired_faces_tails[i][0][2]) - float(paired_faces_tails[i][0][0]))
                            * (float(paired_faces_tails[i][0][3]) - float(paired_faces_tails[i][0][1]))
                            if paired_faces_tails[i][0] is not None
                            else 0.0
                        ),
                    )
                elif pos_cue == "seated":
                    f_idx = max(
                        avail,
                        key=lambda i: (
                            (float(paired_faces_tails[i][0][1]) + float(paired_faces_tails[i][0][3])) * 0.5
                            if paired_faces_tails[i][0] is not None
                            else float(paired_faces_tails[i][1][1])
                        ),
                    )
                elif matched_cast_idx is not None:
                    if matched_cast_idx in avail:
                        f_idx = matched_cast_idx
                    elif matched_cast_idx == 0:
                        f_idx = avail[0]
                    elif matched_cast_idx >= len(bound_cast_ids) - 1:
                        f_idx = avail[-1]
                    else:
                        f_idx = avail[min(matched_cast_idx, len(avail) - 1)]
                elif norm_p.endswith("_left") or norm_p == "left":
                    f_idx = avail[0]
                elif norm_p.endswith("_right") or norm_p == "right":
                    f_idx = avail[-1]
                else:
                    f_idx = avail[0]
                speaker_to_face_idx[spk_key] = f_idx
                used_face_indices.add(f_idx)
            fb_sel, tr_sel = paired_faces_tails[f_idx]
            fb_px = (fb_sel[0] * pw, fb_sel[1] * ph, fb_sel[2] * pw, fb_sel[3] * ph) if fb_sel else None
            return fb_px, list(tr_sel), False

        used_corners: set[str] = set()
        placed_local_boxes: list[tuple[float, float, float, float]] = []
        prior_speech_local_boxes: list[tuple[float, float, float, float]] = []
        placed_canvas_boxes: list[tuple[float, float, float, float]] = list(
            occluding_canvas_boxes or []
        )
        resolved_balloons: list[dict[str, Any]] = []
        resolved_sfx: list[dict[str, Any]] = []
        is_env_panel = (
            pdata.get("panel_type") == "environment"
            or face_info.get("method") == "environment_no_humans"
        )
        is_closeup = (
            pdata.get("shot_scale") in ("close_up", "extreme_close_up")
            or slot.get("is_inset", False)
        )
        speech_idx = 0
        bottom_caption_present = False
        default_speaker = str(pdata.get("speaker", "Character"))
        raw_dialogue_list = pdata.get("dialogue", [])
        total_speech_count = sum(
            1
            for rb in raw_dialogue_list
            if str(_coerce_balloon_dict(rb, default_speaker).get("text", "") or "").strip()
            and str(_coerce_balloon_dict(rb, default_speaker).get("speaker", "") or "").lower()
            not in ("narrator", "caption", "system")
        )

        planned_balloons: list[dict[str, Any]] = []
        for raw_bubble in raw_dialogue_list:
            bubble = _coerce_balloon_dict(raw_bubble, default_speaker)
            speaker = str(bubble.get("speaker", "") or "")
            text = str(bubble.get("text", "") or "").strip()
            if not text:
                continue
            is_caption = speaker.lower() in ("narrator", "caption", "system")
            raw_bstyle = str(bubble.get("style") or "speech").strip().lower()
            if not is_caption:
                text, bstyle_est, _ = parse_dialogue_stage_cues(text, explicit_style=raw_bstyle)
            else:
                bstyle_est = raw_bstyle
            pos = str(bubble.get("position", "auto") or "auto")
            explicit_tail = bubble.get("tail_target")

            target_face_px: tuple[float, float, float, float] | None = None
            tail_rel: list[float] = list(face_info["tail_target"])
            matched_explicit_spk = False
            if not is_caption:
                target_face_px, tail_rel, matched_explicit_spk = _assign_speaker_target(
                    speaker, pos, explicit_tail, speech_idx
                )
                # Override stale pre-render left/right side hints when VLM speaker_face_bboxes
                # proves the character actually rendered on the opposite horizontal side!
                if matched_explicit_spk and len(explicit_speaker_faces) >= 2:
                    norm_p = _normalize_pos_token(pos)
                    spk_cx = float(tail_rel[0])
                    if norm_p.endswith("_left") and spk_cx >= 0.56:
                        pos = norm_p[:-5] + "_right"
                    elif norm_p.endswith("_right") and spk_cx <= 0.44:
                        pos = norm_p[:-6] + "_left"
            elif explicit_tail is not None and len(explicit_tail) == 2:
                tail_rel = [float(explicit_tail[0]), float(explicit_tail[1])]
            target_tail_local = (float(tail_rel[0]) * pw, float(tail_rel[1]) * ph)

            is_scalloped_est = bstyle_est in {"shout", "thought"}
            if is_caption:
                cap_max_w = min(300, int(pw * 0.68)) if pw < 520 else min(390, int(pw * 0.78))
                bw = _positive_dim_or(bubble.get("width"), cap_max_w)
                cap_font = get_comic_font(14, bold=True, font_id=dialogue_font)
                lines = wrap_vertical_manga_text(text, cap_font, max(60, int(bw) - 28))
                bh = _positive_dim_or(bubble.get("height"), max(46, len(lines) * 18 + 20))
            elif bool(slot.get("is_inset", False)) or pw < 480:
                is_tall_narrow = (not bool(slot.get("is_inset", False))) and pw >= 260 and (ph / float(max(1, pw))) >= 2.0
                compact_font = get_comic_font(13 if is_tall_narrow else 12, bold=True, font_id=dialogue_font)
                if is_tall_narrow:
                    default_compact_w = min(
                        268 if is_scalloped_est else 248,
                        max(168, int(pw * (0.74 if is_scalloped_est else 0.68))),
                    )
                else:
                    default_compact_w = min(
                        244 if is_scalloped_est else 168,
                        max(136 if is_scalloped_est else 108, int(pw * (0.58 if is_scalloped_est else 0.34))),
                    )
                bw = _positive_dim_or(bubble.get("width"), default_compact_w)
                inner_pad = (max(56, int(bw * 0.32)) if is_scalloped_est else (28 if is_tall_narrow else 24))
                est_lines = wrap_vertical_manga_text(text, compact_font, max(44, int(bw) - inner_pad))
                if bubble.get("width") is None and len(est_lines) == 1:
                    single_w = measure_text_width(compact_font, est_lines[0])
                    bw = min(bw, max(80, int(single_w + (60 if is_scalloped_est else 36))))
                line_step = 16 if is_tall_narrow else 15
                est_bh = _positive_dim_or(
                    bubble.get("height"),
                    max(52 if len(est_lines) == 1 else 68, len(est_lines) * line_step + (50 if is_scalloped_est else 26)),
                )
                if bw > est_bh * 1.15 and len(est_lines) >= 2 and not is_scalloped_est and not is_tall_narrow:
                    bw = max(108, int(bw * 0.88))
                lines = wrap_vertical_manga_text(text, compact_font, max(44, int(bw) - inner_pad))
                min_compact_h = 52 if len(lines) == 1 else 68
                bh = _positive_dim_or(
                    bubble.get("height"),
                    max(min_compact_h, len(lines) * line_step + (50 if is_scalloped_est else 26)),
                )
            else:
                default_std_w = min(
                    264 if is_scalloped_est else 210,
                    max(180 if is_scalloped_est else 152, int(pw * (0.46 if is_scalloped_est else 0.36))),
                )
                bw = _positive_dim_or(bubble.get("width"), default_std_w)
                inner_pad = (max(62, int(bw * 0.34)) if is_scalloped_est else 36)
                est_lines = wrap_vertical_manga_text(text, font, max(48, int(bw) - inner_pad))
                if bubble.get("width") is None and len(est_lines) == 1:
                    single_w = measure_text_width(font, est_lines[0])
                    bw = min(bw, max(94, int(single_w + (68 if is_scalloped_est else 48))))
                est_bh = _positive_dim_or(
                    bubble.get("height"),
                    max(60 if len(est_lines) == 1 else 104, len(est_lines) * 19 + (64 if is_scalloped_est else 38)),
                )
                if bw > est_bh * 1.15 and len(est_lines) >= 2 and not is_scalloped_est:
                    bw = max(144, int(bw * 0.84))
                lines = wrap_vertical_manga_text(text, font, max(48, int(bw) - inner_pad))
                min_std_h = 60 if len(lines) == 1 else 104
                bh = _positive_dim_or(
                    bubble.get("height"),
                    max(min_std_h, len(lines) * 19 + (64 if is_scalloped_est else 40)),
                )

            coords = bubble.get("coords")
            if coords is not None and bubble.get("lock_coords", True) and len(coords) >= 2:
                min_w = 84.0
                min_h = 44.0
                if len(coords) >= 4:
                    local_bx0 = float(coords[0]) * pw
                    local_by0 = float(coords[1]) * ph
                    local_bx1 = float(coords[2]) * pw
                    local_by1 = float(coords[3]) * ph
                    if local_bx1 <= local_bx0 + 16.0:
                        local_bx1 = local_bx0 + float(bw)
                    elif (local_bx1 - local_bx0) < min_w:
                        local_bx1 = local_bx0 + min_w
                    if local_by1 <= local_by0 + 16.0:
                        local_by1 = local_by0 + float(bh)
                    elif (local_by1 - local_by0) < min_h:
                        local_by1 = local_by0 + min_h
                else:
                    local_bx0 = float(coords[0]) * pw
                    local_by0 = float(coords[1]) * ph
                    local_bx1 = local_bx0 + max(float(bw), min_w)
                    local_by1 = local_by0 + max(float(bh), min_h)
                eff_w = min(float(pw), max(min_w, local_bx1 - local_bx0))
                eff_h = min(float(ph), max(min_h, local_by1 - local_by0))
                local_bx0 = max(0.0, min(float(pw) - eff_w, local_bx0))
                local_by0 = max(0.0, min(float(ph) - eff_h, local_by0))
                local_box = (local_bx0, local_by0, local_bx0 + eff_w, local_by0 + eff_h)
                resolved_pos = "coords"
                used_corners.add(resolved_pos)
                placed_local_boxes.append(local_box)
                if not is_caption:
                    prior_speech_local_boxes.append(local_box)
            else:
                resolved_pos, local_box = resolve_balloon_placement(
                    slot_rgb=slot_rgb,
                    bw=bw,
                    bh=bh,
                    is_caption=is_caption,
                    requested_pos=pos,
                    is_closeup=is_closeup,
                    face_info=face_info,
                    placed_boxes=placed_local_boxes,
                    occluding_boxes=local_occluders,
                    slot_polygon_local=slot_poly_local,
                    text=text,
                    dialogue_font=dialogue_font,
                    target_face_px=target_face_px,
                    target_tail_px=target_tail_local if not is_caption else None,
                    reading_direction=reading_direction,
                    prior_speech_boxes=prior_speech_local_boxes if not is_caption else None,
                    speech_index=speech_idx,
                    total_speech_count=total_speech_count,
                    is_scalloped=is_scalloped_est,
                )
                used_corners.add(resolved_pos)
                placed_local_boxes.append(local_box)
                if not is_caption:
                    prior_speech_local_boxes.append(local_box)

            if is_caption and (resolved_pos.startswith("bottom") or local_box[3] >= ph * 0.65):
                bottom_caption_present = True

            canvas_box = (
                x0 + local_box[0],
                y0 + local_box[1],
                x0 + local_box[2],
                y0 + local_box[3],
            )
            is_locked_coords = bool(coords is not None and bubble.get("lock_coords", True))
            want_cross_gutter = (not is_locked_coords) and (
                bool(bubble.get("cross_gutter", False))
                or (
                    bool(dynamic_gutter_crossing)
                    and not bool(slot.get("is_inset", False))
                    and resolved_pos != "coords"
                    and (is_caption or speech_idx == 0)
                )
            )
            crossed_gutter = bool(bubble.get("cross_gutter", False)) and (
                canvas_box[0] < float(x0) - 2.0
                or canvas_box[1] < float(y0) - 2.0
                or canvas_box[2] > float(x1) + 2.0
                or canvas_box[3] > float(y1) + 2.0
            )
            if want_cross_gutter:
                cross_guards = (
                    list(placed_canvas_boxes)
                    + list(page_placed_canvas_boxes or [])
                    + list(all_eye_guards_canvas)
                    + list(neighbor_eye_guards_canvas or [])
                )
                canvas_box, crossed_gutter = _apply_cross_gutter_nudge(
                    canvas_box,
                    (float(x0), float(y0), float(x1), float(y1)),
                    canvas_size=canvas.size,
                    reading_direction=reading_direction,
                    avoid_boxes=cross_guards,
                    bleed_px=26.0 if not is_caption else 20.0,
                    is_caption=is_caption,
                )
                if crossed_gutter:
                    local_box = (
                        canvas_box[0] - x0,
                        canvas_box[1] - y0,
                        canvas_box[2] - x0,
                        canvas_box[3] - y0,
                    )
                    placed_local_boxes[-1] = local_box
                    if not is_caption and prior_speech_local_boxes:
                        prior_speech_local_boxes[-1] = local_box

            placed_canvas_boxes.append(canvas_box)
            if page_placed_canvas_boxes is not None:
                page_placed_canvas_boxes.append(canvas_box)

            if not is_caption:
                speech_idx += 1

            tx = x0 + float(tail_rel[0]) * pw
            ty = y0 + float(tail_rel[1]) * ph

            draw_tail = not is_env_panel or explicit_tail is not None
            bstyle = bstyle_est
            bal_id = str(bubble.get("id") or "").strip() or None
            linked_to = str(bubble.get("linked_to") or "").strip() or None
            planned_balloons.append(
                {
                    "id": bal_id,
                    "linked_to": linked_to,
                    "is_caption": is_caption,
                    "kind": "caption" if is_caption else "balloon",
                    "speaker": speaker,
                    "text": text,
                    "style": bstyle,
                    "requested_position": pos,
                    "resolved_position": resolved_pos,
                    "draw_tail": draw_tail,
                    "has_explicit_tail": explicit_tail is not None,
                    "tail_rel": [float(tail_rel[0]), float(tail_rel[1])],
                    "tail_canvas": (tx, ty),
                    "local_box": local_box,
                    "canvas_box": canvas_box,
                    "crossed_gutter": crossed_gutter,
                }
            )

        # Resolve connected double-balloon bridges (`linked_to` referencing another balloon id in this slot)
        by_id: dict[str, tuple[int, dict[str, Any]]] = {
            pb["id"]: (idx_pb, pb)
            for idx_pb, pb in enumerate(planned_balloons)
            if pb["id"] and not pb["is_caption"]
        }
        bridge_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        seen_bridge_keys: set[tuple[int, int]] = set()
        # Track connected components via union-find so cycles of length >= 3 always keep at least one tail
        uf_parent = list(range(len(planned_balloons)))

        def _uf_find(x: int) -> int:
            while uf_parent[x] != x:
                uf_parent[x] = uf_parent[uf_parent[x]]
                x = uf_parent[x]
            return x

        for idx_pb, pb in enumerate(planned_balloons):
            if pb["is_caption"] or not pb["linked_to"]:
                continue
            target_entry = by_id.get(pb["linked_to"])
            if target_entry is None:
                continue
            target_idx, target_pb = target_entry
            if target_pb is pb:
                continue
            pair_key = (min(idx_pb, target_idx), max(idx_pb, target_idx))
            if pair_key in seen_bridge_keys:
                continue
            seen_bridge_keys.add(pair_key)
            bridge_pairs.append((target_pb, pb))
            ra, rb = _uf_find(idx_pb), _uf_find(target_idx)
            if ra != rb:
                uf_parent[ra] = rb
            # Suppress redundant duplicate tail on the linked secondary balloon when same speaker & no explicit tail
            if (
                not pb["has_explicit_tail"]
                and pb["speaker"].strip().lower() == target_pb["speaker"].strip().lower()
            ):
                pb["draw_tail"] = False

        # Guarantee every linked component retains at least one balloon tail
        comp_nodes: dict[int, list[dict[str, Any]]] = {}
        for idx_pb, pb in enumerate(planned_balloons):
            if pb["is_caption"]:
                continue
            comp_nodes.setdefault(_uf_find(idx_pb), []).append(pb)
        for members in comp_nodes.values():
            if len(members) >= 2 and not any(m.get("draw_tail") for m in members):
                members[0]["draw_tail"] = True

        is_bw_flag = str(render_mode or "color").strip().lower() == "bw_manga"
        has_bridges = bool(bridge_pairs)
        for pb in planned_balloons:
            draw_manga_balloon(
                draw,
                pb["text"],
                pb["speaker"],
                pb["canvas_box"],
                pb["tail_canvas"],
                eye_guard_bbox=eye_guard_canvas,
                extra_eye_guard_bboxes=all_eye_guards_canvas[1:],
                accent_color=accent_color,
                draw_tail=pb["draw_tail"],
                dialogue_font=dialogue_font,
                style=pb["style"],
                reach_exact_tail=pb["has_explicit_tail"],
                use_explicit_box=pb["resolved_position"] == "coords",
                is_bw=is_bw_flag,
                draw_text=(not has_bridges) or pb["is_caption"],
            )

        if has_bridges:
            for pb_a, pb_b in bridge_pairs:
                draw_balloon_bridge(
                    draw,
                    pb_a["canvas_box"],
                    pb_b["canvas_box"],
                    style_a=pb_a["style"],
                    style_b=pb_b["style"],
                )
            for pb in planned_balloons:
                if not pb["is_caption"]:
                    _draw_balloon_text_only(
                        draw,
                        pb["text"],
                        pb["canvas_box"],
                        dialogue_font=dialogue_font,
                        style=pb["style"],
                        use_explicit_box=pb["resolved_position"] == "coords",
                        is_bw=is_bw_flag,
                    )

        for pb in planned_balloons:
            resolved_balloons.append(
                {
                    "id": pb["id"],
                    "kind": pb["kind"],
                    "linked_to": pb["linked_to"],
                    "speaker": pb["speaker"],
                    "style": pb["style"],
                    "requested_position": pb["requested_position"],
                    "resolved_position": pb["resolved_position"],
                    "draw_tail": pb["draw_tail"],
                    "tail_target_norm": [round(pb["tail_rel"][0], 3), round(pb["tail_rel"][1], 3)],
                    "tail_target_canvas": [round(pb["tail_canvas"][0], 1), round(pb["tail_canvas"][1], 1)],
                    "local_bbox": [round(v, 1) for v in pb["local_box"]],
                    "canvas_bbox": [round(v, 1) for v in pb["canvas_box"]],
                    "crossed_gutter": bool(pb.get("crossed_gutter", False)),
                }
            )

        sfx_items = _coerce_sfx_list(pdata.get("sfx"), pdata, used_corners)
        sfx_face_chin_guards: list[tuple[float, float, float, float]] = []
        sfx_torso_guards: list[tuple[float, float, float, float]] = []
        seen_face_keys: set[tuple[int, int, int, int]] = set()
        for raw_fb in list(raw_all_faces or []) + list(explicit_speaker_faces.values()):
            if not raw_fb or len(raw_fb) < 4:
                continue
            fx0, fy0, fx1, fy1 = (
                float(raw_fb[0]),
                float(raw_fb[1]),
                float(raw_fb[2]),
                float(raw_fb[3]),
            )
            fkey = (int(round(fx0 * 1000)), int(round(fy0 * 1000)), int(round(fx1 * 1000)), int(round(fy1 * 1000)))
            if fkey in seen_face_keys:
                continue
            seen_face_keys.add(fkey)
            fw = max(0.05, fx1 - fx0)
            fh = max(0.05, fy1 - fy0)
            sfx_face_chin_guards.append(
                (
                    x0 + max(0.0, fx0 - fw * 0.08) * pw - 8.0,
                    y0 + max(0.0, fy0 - fh * 0.05) * ph - 8.0,
                    x0 + min(1.0, fx1 + fw * 0.08) * pw + 8.0,
                    y0 + min(1.0, fy1 + fh * 0.35) * ph + 8.0,
                )
            )
            sfx_torso_guards.append(
                (
                    x0 + max(0.0, fx0 - fw * 0.25) * pw,
                    y0 + min(1.0, fy1) * ph,
                    x0 + min(1.0, fx1 + fw * 0.25) * pw,
                    y0 + min(1.0, fy1 + fh * 1.45) * ph,
                )
            )

        pos_map = {
            "top_left": (x0 + pw * 0.24, y0 + ph * 0.16),
            "top_center": (x0 + pw * 0.50, y0 + ph * 0.16),
            "top_right": (x0 + pw * 0.76, y0 + ph * 0.16),
            "mid_left": (x0 + pw * 0.24, y0 + ph * 0.48),
            "center": (x0 + pw * 0.50, y0 + ph * 0.48),
            "mid_right": (x0 + pw * 0.76, y0 + ph * 0.48),
            "bottom_left": (x0 + pw * 0.24, y0 + ph * 0.84),
            "bottom_center": (x0 + pw * 0.50, y0 + ph * 0.84),
            "bottom_right": (x0 + pw * 0.76, y0 + ph * 0.84),
        }
        sfx_max_w = max(80.0, pw - 48.0)

        def _sfx_box_for_center(cx_val: float, cy_val: float, sw_px: float, sh_px: float) -> tuple[float, float, float, float]:
            half_w = sw_px * 0.5 + 14.0
            half_h = sh_px * 0.5 + 14.0
            min_cx = x0 + 10.0 + half_w
            max_cx = x1 - 10.0 - half_w
            clamped_cx = (x0 + x1) * 0.5 if min_cx > max_cx else max(min_cx, min(max_cx, cx_val))
            min_cy = y0 + 10.0 + half_h
            max_cy = y1 - 10.0 - half_h
            clamped_cy = (y0 + y1) * 0.5 if min_cy > max_cy else max(min_cy, min(max_cy, cy_val))
            return (clamped_cx - half_w, clamped_cy - half_h, clamped_cx + half_w, clamped_cy + half_h)

        for sfx_item in sfx_items:
            sfx_text = str(sfx_item.get("text") or "").strip()
            if not sfx_text:
                continue
            clean_sfx = normalize_sfx_text(sfx_text)
            if not clean_sfx:
                continue
            _, base_sfx_h, base_sfx_w = _fit_sfx_font_and_size(
                clean_sfx, max_width=sfx_max_w, sfx_font=sfx_font
            )
            eff_sfx_style_raw = str(sfx_item.get("sfx_style") or "auto").strip().lower()
            if eff_sfx_style_raw == "auto":
                eff_sfx_style_raw = _resolve_auto_sfx_style(clean_sfx, render_mode=render_mode)
            sfx_scale = max(0.5, min(2.0, float(sfx_item.get("scale") or 1.0)))
            if eff_sfx_style_raw == "whisper_float":
                sfx_scale = min(sfx_scale, 0.85)
            sfx_curve = max(-1.0, min(1.0, float(sfx_item.get("curve") or 0.0)))
            scaled_sz = max(14, min(72, int(round(base_sfx_h * sfx_scale))))
            scaled_ratio = scaled_sz / max(1.0, float(base_sfx_h))
            eff_w_est = base_sfx_w * scaled_ratio
            eff_h_est = float(scaled_sz)
            arc_est = (
                abs(sfx_curve) * max(16.0, min(eff_w_est * 0.24, eff_h_est * 1.45))
                if len(clean_sfx) >= 2
                else 0.0
            )
            if eff_sfx_style_raw == "impact_burst":
                sfx_w = eff_w_est * 1.28 + 38.0
                sfx_h = eff_h_est * 1.98 + 30.0 + arc_est * 0.8
            else:
                sfx_w = eff_w_est + 12.0
                sfx_h = eff_h_est + arc_est + 12.0

            sfx_coords = sfx_item.get("coords")
            s_pos = _normalize_pos_token(sfx_item.get("position"))

            def _sfx_cost(
                cname: str,
                cbox: tuple[float, float, float, float],
                target_pos: str = s_pos,
                anchor_pt: tuple[float, float] | None = None,
            ) -> float:
                c_area = _rect_area(cbox)
                score = 0.0
                has_hit = False
                for pbox in placed_canvas_boxes:
                    padded_pbox = (
                        pbox[0] - 12.0,
                        pbox[1] - 12.0,
                        pbox[2] + 12.0,
                        pbox[3] + 12.0,
                    )
                    inter = _rect_intersection_area(cbox, padded_pbox)
                    if inter > 0.0:
                        has_hit = True
                        score += 12000.0 * (inter / max(1.0, min(c_area, _rect_area(padded_pbox)))) + 600.0
                for fg in sfx_face_chin_guards:
                    inter = _rect_intersection_area(cbox, fg)
                    if inter > 0.0:
                        has_hit = True
                        score += 10000.0 * (inter / max(1.0, min(c_area, _rect_area(fg)))) + 500.0
                for eg in all_eye_guards_canvas:
                    inter = _rect_intersection_area(cbox, eg)
                    if inter > 0.0:
                        has_hit = True
                        score += 9000.0 * (inter / max(1.0, min(c_area, _rect_area(eg)))) + 450.0
                for tg in sfx_torso_guards:
                    inter = _rect_intersection_area(cbox, tg)
                    if inter > 0.0:
                        has_hit = True
                        score += 3200.0 * (inter / max(1.0, min(c_area, _rect_area(tg)))) + 180.0
                if slot_poly_local and len(slot_poly_local) >= 3:
                    pts = [
                        (cbox[0] - x0 + 6.0, cbox[1] - y0 + 6.0),
                        (cbox[2] - x0 - 6.0, cbox[1] - y0 + 6.0),
                        (cbox[0] - x0 + 6.0, cbox[3] - y0 - 6.0),
                        (cbox[2] - x0 - 6.0, cbox[3] - y0 - 6.0),
                    ]
                    out_cnt = sum(1 for pt in pts if not _point_in_polygon(pt, slot_poly_local))
                    if out_cnt > 0:
                        score += out_cnt * 120.0
                if bottom_caption_present and cname in ("bottom_left", "bottom_center", "bottom_right"):
                    score += 25.0
                if target_pos in ("", "auto") or has_hit:
                    if cname in ("center", "top_center", "mid_left", "mid_right"):
                        score += 1.2
                    elif cname == "bottom_center":
                        score += 0.6
                if target_pos not in ("", "auto"):
                    if cname == target_pos and not has_hit:
                        score -= 4.0
                    elif cname != target_pos:
                        score += 0.5
                elif cname in ("top_right", "top_left", "bottom_right", "bottom_left"):
                    score -= 0.2
                if anchor_pt is not None:
                    cx_b = (cbox[0] + cbox[2]) * 0.5
                    cy_b = (cbox[1] + cbox[3]) * 0.5
                    dist_px = ((cx_b - anchor_pt[0]) ** 2 + (cy_b - anchor_pt[1]) ** 2) ** 0.5
                    score += 0.002 * dist_px
                return score

            if sfx_coords is not None and len(sfx_coords) >= 2:
                raw_cx = x0 + float(sfx_coords[0]) * pw
                raw_cy = y0 + float(sfx_coords[1]) * ph
                req_box = _sfx_box_for_center(raw_cx, raw_cy, sfx_w, float(sfx_h))
                overlaps_placed = any(
                    _rect_intersection_area(
                        req_box,
                        (pbox[0] - 8.0, pbox[1] - 8.0, pbox[2] + 8.0, pbox[3] + 8.0),
                    )
                    > 0.0
                    for pbox in placed_canvas_boxes
                )
                if not overlaps_placed:
                    chosen_box = req_box
                    chosen_pos = "coords"
                else:
                    cand_items = [("coords", req_box)] + [
                        (cname, _sfx_box_for_center(pt[0], pt[1], sfx_w, float(sfx_h)))
                        for cname, pt in pos_map.items()
                    ]
                    chosen_pos, chosen_box = min(
                        cand_items,
                        key=lambda kv: _sfx_cost(kv[0], kv[1], anchor_pt=(raw_cx, raw_cy)),
                    )
            else:
                cand_items = [
                    (cname, _sfx_box_for_center(pt[0], pt[1], sfx_w, float(sfx_h)))
                    for cname, pt in pos_map.items()
                ]
                chosen_pos, chosen_box = min(cand_items, key=lambda kv: _sfx_cost(kv[0], kv[1]))

            want_sfx_cross = bool(sfx_item.get("cross_gutter", False)) or (
                bool(dynamic_gutter_crossing)
                and not bool(slot.get("is_inset", False))
                and chosen_pos != "coords"
            )
            sfx_crossed = False
            if want_sfx_cross:
                sfx_guards = (
                    list(placed_canvas_boxes)
                    + list(page_placed_canvas_boxes or [])
                    + list(all_eye_guards_canvas)
                    + list(sfx_face_chin_guards)
                    + list(neighbor_eye_guards_canvas or [])
                )
                chosen_box, sfx_crossed = _apply_cross_gutter_nudge(
                    chosen_box,
                    (float(x0), float(y0), float(x1), float(y1)),
                    canvas_size=canvas.size,
                    reading_direction=reading_direction,
                    avoid_boxes=sfx_guards,
                    bleed_px=28.0,
                    is_caption=False,
                )

            sc = ((chosen_box[0] + chosen_box[2]) * 0.5, (chosen_box[1] + chosen_box[3]) * 0.5)
            placed_canvas_boxes.append(chosen_box)
            if page_placed_canvas_boxes is not None:
                page_placed_canvas_boxes.append(chosen_box)
            is_bw_manga = str(render_mode or "color").strip().lower() == "bw_manga"
            sfx_fill = "#FFFFFF" if is_bw_manga else str(sfx_item.get("color") or "#fd79a8")
            sfx_stroke = (
                INK_BORDER_COLOR
                if is_bw_manga
                else str(
                    sfx_item.get("outline_color")
                    or sfx_item.get("border_color")
                    or INK_BORDER_COLOR
                )
            )
            rendered_sfx_box = draw_sfx(
                draw,
                clean_sfx,
                sc,
                color=sfx_fill,
                border_color=sfx_stroke,
                max_width=sfx_max_w,
                sfx_font=sfx_font,
                sfx_style=str(sfx_item.get("sfx_style") or "auto"),
                angle=sfx_item.get("angle"),
                scale=sfx_scale,
                curve=sfx_curve,
                render_mode=render_mode,
            )
            final_sfx_box = rendered_sfx_box or chosen_box
            resolved_sfx.append(
                {
                    "id": sfx_item.get("id"),
                    "text": clean_sfx,
                    "requested_position": s_pos,
                    "resolved_position": chosen_pos,
                    "curve": round(sfx_curve, 2),
                    "canvas_bbox": [round(v, 1) for v in final_sfx_box],
                    "crossed_gutter": sfx_crossed,
                }
            )

        summary = {
            "detected_face_bbox": face_info["face_bbox"],
            "detected_eye_band_bbox": face_info["eye_band_bbox"],
            "detected_face_bboxes": face_info.get("all_face_bboxes", []),
            "detected_eye_band_bboxes": face_info.get("all_eye_band_bboxes", []),
            "detected_all_face_bboxes": face_info.get("all_face_bboxes", []),
            "detected_all_eye_band_bboxes": face_info.get("all_eye_band_bboxes", []),
            "face_detection_method": face_info["method"],
            "panel_size_px": [int(pw), int(ph)],
            "panel_origin_px": [int(x0), int(y0)],
            "resolved_balloons": resolved_balloons,
            "resolved_sfx": resolved_sfx,
        }
        if isinstance(panel_data, dict):
            panel_data.update(summary)
        return summary
    finally:
        if owns_slot_rgb:
            slot_rgb.close()
