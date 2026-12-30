"""Motion Comic MP4 Video Exporter synced sample-accurately to Spatial Stereo Audio Drama."""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from panelpress.compositor.fonts import get_comic_font, measure_text_width
from panelpress.compositor.koma import render_koma_page
from panelpress.compositor.lettering import parse_dialogue_stage_cues, sanitize_comic_text
from panelpress.project_store import ProjectStore, resolve_safe_repo_path
from panelpress.templates_meta import PAGE_H, PAGE_W

MotionAspectPreset = Literal["landscape", "portrait", "square"]

_ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "landscape": (1280, 720),
    "portrait": (720, 1280),
    "square": (1080, 1080),
}

_THEATER_BG_RGB = (11, 13, 20)
_STAGE_PAD_X = 0
_STAGE_PAD_Y = 0
_VERIFIED_FFMPEG_CACHE: dict[str, bool] = {}


class MotionComicExportError(RuntimeError):
    """Raised when Motion Comic video encoding cannot run or fails."""


def _is_runnable_ffmpeg(binary: str | None) -> bool:
    if not binary:
        return False
    if binary in _VERIFIED_FFMPEG_CACHE:
        return _VERIFIED_FFMPEG_CACHE[binary]
    try:
        res = subprocess.run(
            [binary, "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        ok = res.returncode == 0
    except Exception:
        ok = False
    _VERIFIED_FFMPEG_CACHE[binary] = ok
    return ok


def resolve_ffmpeg_binary() -> str | None:
    """Resolve a working ffmpeg executable (env override -> system PATH -> imageio-ffmpeg fallback)."""
    env_bin = str(os.environ.get("PANELPRESS_FFMPEG_BIN") or "").strip()
    if env_bin and _is_runnable_ffmpeg(env_bin):
        return env_bin
    sys_bin = shutil.which("ffmpeg")
    if sys_bin and _is_runnable_ffmpeg(sys_bin):
        return sys_bin
    try:
        import imageio_ffmpeg

        bundled = str(imageio_ffmpeg.get_ffmpeg_exe() or "").strip()
        if bundled and _is_runnable_ffmpeg(bundled):
            return bundled
    except Exception:
        pass
    return None


def ease_in_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    if x < 0.5:
        return 4.0 * x * x * x
    return 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def format_srt_timestamp(seconds: float) -> str:
    """Format a non-negative timestamp in seconds to SubRip `HH:MM:SS,mmm`."""
    raw = float(seconds)
    if not math.isfinite(raw):
        raw = 0.0
    total_ms = max(0, int(round(raw * 1000.0)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Format a non-negative timestamp in seconds to WebVTT `HH:MM:SS.mmm`."""
    raw = float(seconds)
    if not math.isfinite(raw):
        raw = 0.0
    total_ms = max(0, int(round(raw * 1000.0)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def build_subtitle_sidecars(
    timings: list[dict[str, Any]],
    *,
    time_offset_sec: float = 0.0,
) -> tuple[str, str, int]:
    """
    Build synchronized SubRip (.srt) and WebVTT (.vtt) subtitle files from mastered
    audio beat timings, shifting cues by `time_offset_sec` (e.g., animated title-card lead)
    and stripping inline stage cues like `(whispering)` / `[shouting]`.
    """
    offset = max(0.0, float(time_offset_sec or 0.0))
    cues: list[tuple[float, float, str]] = []
    for beat in timings or []:
        kind = str(beat.get("kind") or "balloon").strip().lower()
        if kind in ("silent_panel", "sfx"):
            continue
        raw_txt = sanitize_comic_text(str(beat.get("text") or "")).strip()
        if kind == "balloon":
            clean_txt, _, _ = parse_dialogue_stage_cues(raw_txt, explicit_style="speech")
        else:
            clean_txt = raw_txt
        clean_txt = " ".join(clean_txt.replace("-->", "->").splitlines()).strip()
        if not clean_txt:
            continue
        speaker = " ".join(str(beat.get("speaker") or "").replace("-->", "->").splitlines()).strip()
        prefix = (
            f"{speaker.upper()}: "
            if speaker and speaker.lower() not in ("narrator", "visual beat", "caption", "system")
            else ""
        )
        base_start = max(0.0, float(beat.get("start_sec") or 0.0))
        start_s = base_start + offset
        raw_end_val = beat.get("speech_end_sec")
        if not raw_end_val:
            raw_end_val = beat.get("end_sec")
        end_raw = (float(raw_end_val) if raw_end_val else (base_start + 1.0)) + offset
        end_s = max(start_s + 0.15, end_raw)
        if cues and start_s < cues[-1][1]:
            prev_st, _, prev_line = cues[-1]
            clamped_prev_end = max(prev_st + 0.05, start_s - 0.01)
            cues[-1] = (prev_st, clamped_prev_end, prev_line)
            if start_s < clamped_prev_end:
                start_s = clamped_prev_end
                end_s = max(start_s + 0.15, end_s)
        cues.append((start_s, end_s, f"{prefix}{clean_txt}"))

    srt_blocks: list[str] = []
    vtt_blocks: list[str] = ["WEBVTT", ""]
    for idx, (st, en, line) in enumerate(cues, start=1):
        srt_blocks.append(f"{idx}\n{format_srt_timestamp(st)} --> {format_srt_timestamp(en)}\n{line}\n")
        vtt_blocks.append(f"{idx}\n{format_vtt_timestamp(st)} --> {format_vtt_timestamp(en)}\n{line}\n")
    srt_text = "\n".join(srt_blocks)
    vtt_text = "\n".join(vtt_blocks)
    return srt_text, vtt_text, len(cues)


def compute_stage_viewport(
    panel_bbox: list[float] | tuple[float, ...] | None,
    out_size: tuple[int, int],
    *,
    page_w: int = PAGE_W,
    page_h: int = PAGE_H,
    pad_x: int = _STAGE_PAD_X,
    pad_y: int = _STAGE_PAD_Y,
    margin_ratio: float = 0.08,
) -> tuple[float, float, float, float]:
    """
    Compute a distortion-free `(cx, cy, vw, vh)` camera viewport in stage pixel coordinates
    that cleanly encloses `panel_bbox` with the exact output aspect ratio `out_size`.
    Because `_sample_camera_frame` samples via subpixel AFFINE transform with `_THEATER_BG_RGB`
    fill, tall/full-page panels in 16:9 and wide panels in 9:16 are never clipped.
    """
    out_w, out_h = max(64, int(out_size[0])), max(64, int(out_size[1]))
    target_ar = out_w / float(out_h)

    if isinstance(panel_bbox, (list, tuple)) and len(panel_bbox) >= 4:
        bx0 = max(0.0, min(1.0, float(panel_bbox[0])))
        by0 = max(0.0, min(1.0, float(panel_bbox[1])))
        bx1 = max(bx0 + 0.05, min(1.0, float(panel_bbox[2])))
        by1 = max(by0 + 0.05, min(1.0, float(panel_bbox[3])))
    else:
        bx0, by0, bx1, by1 = 0.0, 0.0, 1.0, 1.0

    px0 = bx0 * page_w + pad_x
    py0 = by0 * page_h + pad_y
    px1 = bx1 * page_w + pad_x
    py1 = by1 * page_h + pad_y

    pw = max(64.0, px1 - px0)
    ph = max(64.0, py1 - py0)
    cx = 0.5 * (px0 + px1)
    cy = 0.5 * (py0 + py1)

    req_w = pw * (1.0 + 2.0 * margin_ratio)
    req_h = ph * (1.0 + 2.0 * margin_ratio)

    if (req_w / req_h) >= target_ar:
        vw = req_w
        vh = vw / target_ar
    else:
        vh = req_h
        vw = vh * target_ar

    return (cx, cy, vw, vh)


def _mount_page_on_stage(page_rgb: Image.Image) -> Image.Image:
    if page_rgb.size != (PAGE_W, PAGE_H):
        return page_rgb.resize((PAGE_W, PAGE_H), Image.Resampling.LANCZOS)
    return page_rgb.copy()


def _build_spotlight_stage(
    base_stage: Image.Image,
    dim_stage: Image.Image,
    panel_bbox: list[float] | tuple[float, ...] | None,
) -> Image.Image:
    """Return a stage image where the active panel stays crisp and neighboring panels softly dim."""
    if not isinstance(panel_bbox, (list, tuple)) or len(panel_bbox) < 4:
        return base_stage
    bx0, by0, bx1, by1 = (
        max(0.0, min(1.0, float(panel_bbox[0]))),
        max(0.0, min(1.0, float(panel_bbox[1]))),
        max(0.0, min(1.0, float(panel_bbox[2]))),
        max(0.0, min(1.0, float(panel_bbox[3]))),
    )
    if (bx1 - bx0) >= 0.96 and (by1 - by0) >= 0.96:
        return base_stage

    mask = Image.new("L", base_stage.size, 0)
    try:
        draw = ImageDraw.Draw(mask)
        rx0 = max(0, int(bx0 * PAGE_W) - 8)
        ry0 = max(0, int(by0 * PAGE_H) - 8)
        rx1 = min(base_stage.width, int(bx1 * PAGE_W) + 8)
        ry1 = min(base_stage.height, int(by1 * PAGE_H) + 8)
        draw.rectangle([rx0, ry0, rx1, ry1], fill=255)
        soft_mask = mask.filter(ImageFilter.GaussianBlur(radius=10))
        try:
            return Image.composite(base_stage, dim_stage, soft_mask)
        finally:
            soft_mask.close()
    finally:
        mask.close()


def _sample_camera_frame(
    stage: Image.Image,
    viewport: tuple[float, float, float, float],
    out_size: tuple[int, int],
    *,
    zoom_factor: float = 1.0,
    shake_xy: tuple[float, float] = (0.0, 0.0),
) -> Image.Image:
    """Subpixel-accurate camera sampler with seamless theater-dark fill outside page bounds."""
    cx, cy, vw, vh = viewport
    out_w, out_h = max(1, int(out_size[0])), max(1, int(out_size[1]))
    eff_zoom = max(0.85, min(1.35, float(zoom_factor)))
    zw = vw / eff_zoom
    zh = vh / eff_zoom
    sx, sy = float(shake_xy[0]), float(shake_xy[1])
    x0 = (cx + sx) - zw * 0.5
    y0 = (cy + sy) - zh * 0.5
    scale_x = zw / float(out_w)
    scale_y = zh / float(out_h)
    return stage.transform(
        (out_w, out_h),
        Image.Transform.AFFINE,
        (scale_x, 0.0, x0, 0.0, scale_y, y0),
        resample=Image.Resampling.BILINEAR,
        fillcolor=_THEATER_BG_RGB,
    )


def _draw_cinema_subtitle(
    frame: Image.Image,
    *,
    speaker: str,
    text: str,
    kind: str,
    font_id: str | None = None,
) -> Image.Image:
    sanitized = sanitize_comic_text(text).strip()
    if kind == "balloon":
        clean_txt, _, _ = parse_dialogue_stage_cues(sanitized, explicit_style="speech")
    else:
        clean_txt = sanitized
    if not clean_txt or kind in ("silent_panel", "sfx"):
        return frame

    out = frame.copy()
    w, h = out.size
    font_size = max(18, int(round(min(w, h) * 0.028)))
    font = get_comic_font(font_size, bold=True, font_id=font_id)
    prefix = f"{speaker.upper()}: " if speaker and speaker.lower() not in ("narrator", "visual beat") else ""
    full_txt = f"{prefix}{clean_txt}"

    max_w = int(w * 0.84)
    words = full_txt.split()
    lines: list[str] = []
    cur: list[str] = []
    for word in words:
        cand = " ".join(cur + [word])
        if measure_text_width(font, cand) <= max_w or not cur:
            cur.append(word)
        else:
            lines.append(" ".join(cur))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))
    lines = lines[:3]

    line_h = int(font_size * 1.32)
    box_w = min(max_w + 36, max(int(measure_text_width(font, ln)) for ln in lines) + 36)
    box_h = len(lines) * line_h + 22
    bx0 = (w - box_w) // 2
    by1 = h - int(h * 0.045)
    by0 = max(12, by1 - box_h)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    try:
        odraw = ImageDraw.Draw(overlay)
        odraw.rounded_rectangle(
            [bx0, by0, bx0 + box_w, by1],
            radius=12,
            fill=(10, 12, 18, 205),
            outline=(245, 197, 66, 170),
            width=2,
        )
        ty = by0 + 11
        for ln in lines:
            tw = measure_text_width(font, ln)
            tx = bx0 + max(14, int((box_w - tw) * 0.5))
            odraw.text((tx, ty), ln, font=font, fill=(248, 250, 252, 255))
            ty += line_h
        composited = Image.alpha_composite(out.convert("RGBA"), overlay).convert("RGB")
        out.close()
        return composited
    finally:
        overlay.close()


def _ensure_page_composite_image(
    project: Any,
    pdir: Path,
    page_number: int,
    *,
    project_lock: threading.Lock | None = None,
) -> Image.Image:
    page = next((p for p in project.pages if p.page_number == page_number), None)
    if page is None:
        return Image.new("RGB", (PAGE_W, PAGE_H), color=_THEATER_BG_RGB)

    if page.composite_path:
        safe = resolve_safe_repo_path(page.composite_path, pdir)
        if safe is not None and safe.is_file():
            with Image.open(safe) as im:
                return im.convert("RGB")

    out_png = pdir / "pages" / f"page_{page.page_number:03d}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cast_names = {cid: m.name for cid, m in (project.cast or {}).items()}
    ctx = project_lock if project_lock is not None else contextlib.nullcontext()
    with ctx:
        fd, tmp_name = tempfile.mkstemp(prefix=".comp_", suffix=".png", dir=str(out_png.parent))
        os.close(fd)
        tmp_png = Path(tmp_name)
        try:
            render_koma_page(
                page,
                tmp_png,
                comic_title=project.title,
                project_root=pdir,
                dialogue_font=project.dialogue_font,
                sfx_font=project.sfx_font,
                title_font=project.title_font,
                render_mode=project.render_mode,
                reading_direction=project.reading_direction,
                page_chrome=project.page_chrome,
                harmonize_tones=project.tone_harmonization,
                cast_names=cast_names,
            )
            os.replace(tmp_png, out_png)
        except Exception:
            tmp_png.unlink(missing_ok=True)
            raise
    with Image.open(out_png) as im:
        return im.convert("RGB")


def _hex_to_rgb(hex_color: str | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


def _build_title_card_backdrop(
    first_page_stage: Image.Image,
    out_size: tuple[int, int],
) -> Image.Image:
    """Build a darkened, softly blurred cinematic hero backdrop from Page 1 for the title card."""
    out_w, out_h = out_size
    pw, ph = first_page_stage.size
    target_ar = out_w / float(out_h)
    src_ar = pw / float(max(1, ph))
    if src_ar > target_ar:
        crop_w = int(round(ph * target_ar))
        cx0 = max(0, (pw - crop_w) // 2)
        cropped = first_page_stage.crop((cx0, 0, cx0 + crop_w, ph))
    else:
        crop_h = int(round(pw / target_ar))
        cy0 = max(0, (ph - crop_h) // 3)
        cropped = first_page_stage.crop((0, cy0, pw, min(ph, cy0 + crop_h)))
    try:
        resized = cropped.resize((out_w, out_h), Image.Resampling.BILINEAR)
    finally:
        cropped.close()
    try:
        blurred = resized.filter(ImageFilter.GaussianBlur(radius=14))
    finally:
        resized.close()
    try:
        arr = np.asarray(blurred, dtype=np.float32) * 0.28 + np.array(_THEATER_BG_RGB, dtype=np.float32) * 0.72
        return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="RGB")
    finally:
        blurred.close()


def _render_title_card_frame(
    backdrop: Image.Image,
    *,
    title: str,
    subtitle: str,
    issue_badge: str,
    accent_hex: str,
    title_font_id: str | None,
    dialogue_font_id: str | None,
    progress: float,
) -> Image.Image:
    """Render one animated frame (`progress` in [0, 1]) of the opening cinema title card."""
    w, h = backdrop.size
    p = max(0.0, min(1.0, float(progress)))
    zoom = 1.0 + 0.055 * ease_in_out_cubic(p)
    frame = _sample_camera_frame(
        backdrop,
        (w * 0.5, h * 0.5, float(w), float(h)),
        (w, h),
        zoom_factor=zoom,
    )
    accent = _hex_to_rgb(accent_hex, (245, 197, 66))
    if p < 0.28:
        alpha_f = ease_in_out_cubic(p / 0.28)
    elif p > 0.78:
        alpha_f = ease_in_out_cubic(max(0.0, (1.0 - p) / 0.22))
    else:
        alpha_f = 1.0
    a_full = int(round(255 * alpha_f))
    a_soft = int(round(210 * alpha_f))
    a_pill = int(round(195 * alpha_f))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    try:
        draw = ImageDraw.Draw(overlay)
        margin = max(24, int(min(w, h) * 0.055))
        draw.rectangle(
            [margin, margin, w - margin, h - margin],
            outline=(accent[0], accent[1], accent[2], int(round(165 * alpha_f))),
            width=3,
        )
        draw.rectangle(
            [margin + 8, margin + 8, w - margin - 8, h - margin - 8],
            outline=(248, 250, 252, int(round(65 * alpha_f))),
            width=1,
        )

        badge_txt = sanitize_comic_text(issue_badge or "ISSUE #01").strip().upper()
        badge_font = get_comic_font(max(16, int(min(w, h) * 0.026)), bold=True, font_id=dialogue_font_id)
        title_size = max(32, int(min(w, h) * 0.075))
        title_font = get_comic_font(title_size, bold=True, font_id=title_font_id)
        sub_size = max(18, int(min(w, h) * 0.032))
        sub_font = get_comic_font(sub_size, bold=False, font_id=dialogue_font_id)

        clean_title = sanitize_comic_text(title or "PANELPRESS ISSUE").strip().upper()
        max_tw = int(w * 0.78)
        words = clean_title.split()
        t_lines: list[str] = []
        cur: list[str] = []
        for wd in words:
            cand = " ".join(cur + [wd])
            if measure_text_width(title_font, cand) <= max_tw or not cur:
                cur.append(wd)
            else:
                t_lines.append(" ".join(cur))
                cur = [wd]
        if cur:
            t_lines.append(" ".join(cur))
        t_lines = t_lines[:2]

        clean_sub = sanitize_comic_text(subtitle or "").strip()
        center_y = int(h * 0.46) - int((1.0 - alpha_f) * 14)

        bw = int(measure_text_width(badge_font, badge_txt)) + 34
        bh = int(max(26, min(w, h) * 0.045))
        bx0 = (w - bw) // 2
        by0 = max(margin + 24, center_y - int(title_size * 1.45) - bh)
        draw.rounded_rectangle(
            [bx0, by0, bx0 + bw, by0 + bh],
            radius=bh // 2,
            fill=(accent[0], accent[1], accent[2], a_pill),
        )
        draw.text(
            (bx0 + 17, by0 + max(3, (bh - int(min(w, h) * 0.026)) // 2 - 2)),
            badge_txt,
            font=badge_font,
            fill=(11, 13, 20, a_full),
        )

        ty = by0 + bh + 22
        for ln in t_lines:
            tw = measure_text_width(title_font, ln)
            tx = max(margin + 18, int((w - tw) * 0.5))
            draw.text((tx + 3, ty + 4), ln, font=title_font, fill=(0, 0, 0, a_soft))
            draw.text((tx, ty), ln, font=title_font, fill=(248, 250, 252, a_full))
            ty += int(title_size * 1.18)

        bar_w = int(min(w * 0.28, 220) * (0.45 + 0.55 * alpha_f))
        bar_y = ty + 8
        draw.rectangle(
            [(w - bar_w) // 2, bar_y, (w + bar_w) // 2, bar_y + 4],
            fill=(accent[0], accent[1], accent[2], a_full),
        )

        if clean_sub:
            sw = measure_text_width(sub_font, clean_sub)
            sx = max(margin + 18, int((w - sw) * 0.5))
            draw.text((sx, bar_y + 20), clean_sub, font=sub_font, fill=(216, 224, 238, a_soft))

        composited = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
        frame.close()
        if p > 0.85:
            fade_bg = max(0.0, (1.0 - p) / 0.15)
            arr_bg = np.asarray(composited, dtype=np.float32) * fade_bg
            composited.close()
            return Image.fromarray(np.clip(np.rint(arr_bg), 0, 255).astype(np.uint8), mode="RGB")
        return composited
    finally:
        overlay.close()


def _prepend_title_card_audio_wav(
    source_wav: Path,
    lead_sec: float,
    out_wav: Path,
) -> Path:
    """Prepend a warm cinema opening swell (`lead_sec`) ahead of `source_wav` preserving channels & rate."""
    with wave.open(str(source_wav), "rb") as wf:
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())
    if sampwidth != 2 or sr <= 0:
        shutil.copy2(source_wav, out_wav)
        return out_wav

    lead_samples = max(1, int(round(lead_sec * sr)))
    t = np.arange(lead_samples, dtype=np.float64) / float(sr)
    env = np.sin(np.pi * np.clip(t / max(1e-4, lead_sec), 0.0, 1.0)) ** 1.4
    chord = (
        0.50 * np.sin(2.0 * math.pi * 146.83 * t)
        + 0.30 * np.sin(2.0 * math.pi * 220.00 * t)
        + 0.20 * np.sin(2.0 * math.pi * 369.99 * t)
    ) * env * 0.14
    lead_i16 = np.clip(np.rint(chord * 32767.0), -32768, 32767).astype("<i2")
    if nch == 2:
        lead_interleaved = np.empty(lead_samples * 2, dtype="<i2")
        lead_interleaved[0::2] = lead_i16
        lead_interleaved[1::2] = lead_i16
        lead_bytes = lead_interleaved.tobytes()
    else:
        lead_bytes = lead_i16.tobytes()

    with wave.open(str(out_wav), "wb") as out_wf:
        out_wf.setnchannels(nch)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sr)
        out_wf.writeframes(lead_bytes)
        out_wf.writeframes(raw_frames)
    return out_wav


_FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def _probe_media_duration_sec(ffmpeg_bin: str, media_path: Path, fallback: float) -> float:
    """Probe actual container duration in seconds via `ffmpeg -i` (works without ffprobe)."""
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-i", str(media_path)],
            capture_output=True,
            timeout=15,
            check=False,
        )
        stderr_txt = proc.stderr.decode("utf-8", errors="replace")
        m = _FFMPEG_DURATION_RE.search(stderr_txt)
        if m:
            hrs, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
            dur = hrs * 3600.0 + mins * 60.0 + secs
            if math.isfinite(dur) and dur > 0.05:
                return round(dur, 4)
    except Exception:
        pass
    return round(max(0.0, float(fallback)), 4)


def export_motion_comic_video(
    *,
    slug: str,
    project_store: ProjectStore,
    config_manager: Any,
    engine_registry: Any,
    aspect_ratio: MotionAspectPreset = "landscape",
    fps: int = 24,
    burn_subtitles: bool = False,
    spotlight_dim: float = 0.34,
    ken_burns_zoom: float = 0.06,
    sfx_shake: bool = True,
    include_title_card: bool = False,
    title_card_sec: float = 2.4,
    voice_mode: Literal["cast", "single"] = "cast",
    include_sfx: bool = True,
    include_ambient: bool = True,
    include_music: bool = False,
    voice_gain: float = 1.0,
    sfx_gain: float = 0.78,
    ambient_gain: float = 0.26,
    music_gain: float = 0.46,
    music_theme: str | None = None,
    dynamic_page_scores: bool = True,
    chapter_music_themes: dict[str, str] | None = None,
    beat_gap_sec: float = 0.34,
    synthesize_missing: bool = True,
    requested_engine_id: str | None = None,
    stereo: bool = True,
    reverb_amount: float = 0.18,
    page_numbers: list[int] | None = None,
    output_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Render a broadcast-ready H.264/AAC Motion Comic MP4 video synchronized sample-accurately
    to the Spatial Stereo Audio Drama mix, with cubic-eased panel camera pans, Ken Burns
    push-ins, panel spotlight dimming, SFX impact micro-shake, and page cross-dissolves.
    """
    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin:
        raise MotionComicExportError(
            "No working ffmpeg binary found on PATH or via imageio-ffmpeg; install ffmpeg to export Motion Comic MP4 video."
        )

    preset = str(aspect_ratio or "landscape").strip().lower()
    if preset not in _ASPECT_DIMENSIONS:
        raise ValueError(f"Unsupported aspect_ratio {aspect_ratio!r}; expected landscape, portrait, or square.")
    out_w, out_h = _ASPECT_DIMENSIONS[preset]
    eff_fps = max(12, min(30, int(fps or 24)))
    eff_dim = max(0.0, min(0.7, float(spotlight_dim)))
    eff_zoom = max(0.0, min(0.18, float(ken_burns_zoom)))
    raw_title_sec = 2.4 if title_card_sec is None else float(title_card_sec)
    eff_include_title = bool(include_title_card and raw_title_sec > 0.0)
    eff_title_sec = (
        round(max(1.0, min(6.0, raw_title_sec)), 2)
        if eff_include_title
        else 0.0
    )

    def _emit_progress(
        stage: str,
        pct: float,
        detail: str,
        *,
        frames_rendered: int = 0,
        frames_total: int = 0,
    ) -> None:
        if progress_cb is not None:
            try:
                progress_cb(
                    {
                        "stage": stage,
                        "progress_pct": round(max(0.0, min(100.0, pct)), 1),
                        "detail": detail,
                        "frames_rendered": frames_rendered,
                        "total_frames": frames_total,
                    }
                )
            except Exception:
                pass

    def _raise_if_cancelled(reason: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            from panelpress.adapters.cloud_image import RenderCancelledError

            raise RenderCancelledError(reason)

    _raise_if_cancelled("Motion Comic export cancelled before start")

    _emit_progress("audio_mix", 5.0, "Mastering spatial stereo audio drama mix")
    project = project_store.get_project(slug)
    pdir = project_store.project_dir(slug)
    exports_dir = Path(output_dir) if output_dir is not None else (pdir / "exports")
    exports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master the Spatial Stereo Audio Drama WAV + exact beat timing ledger
    from panelpress.audio_service import build_page_range_suffix, export_audio_drama_mix

    staged_wav_path: Path | None = None
    owns_staged_wav = False
    if output_dir is not None:
        staged_wav_path = exports_dir / f"{project.slug}_audio_drama_staged.wav"
    else:
        sw_fd, sw_name = tempfile.mkstemp(prefix=".mux_audio_", suffix=".wav", dir=str(exports_dir))
        os.close(sw_fd)
        staged_wav_path = Path(sw_name)
        owns_staged_wav = True
    audio_meta = export_audio_drama_mix(
        slug=slug,
        project_store=project_store,
        config_manager=config_manager,
        engine_registry=engine_registry,
        voice_mode=voice_mode,
        include_sfx=include_sfx,
        include_ambient=include_ambient,
        include_music=include_music,
        voice_gain=voice_gain,
        sfx_gain=sfx_gain,
        ambient_gain=ambient_gain,
        music_gain=music_gain,
        music_theme=music_theme,
        dynamic_page_scores=dynamic_page_scores,
        beat_gap_sec=beat_gap_sec,
        synthesize_missing=synthesize_missing,
        requested_engine_id=requested_engine_id,
        stereo=stereo,
        reverb_amount=reverb_amount,
        page_numbers=page_numbers,
        output_path=staged_wav_path,
    )
    _raise_if_cancelled("Motion Comic export cancelled after audio mix")
    wav_path = staged_wav_path if staged_wav_path is not None else (pdir / str(audio_meta["audio_path"]))
    if not wav_path.is_file():
        raise MotionComicExportError(f"Mastered audio track missing at {wav_path}")

    audio_dur = max(0.5, float(audio_meta.get("duration_sec") or 0.5))
    title_frames = int(round(eff_title_sec * eff_fps)) if eff_title_sec > 0.0 else 0
    exact_title_sec = (title_frames / float(eff_fps)) if title_frames > 0 else 0.0
    total_dur = audio_dur + exact_title_sec
    selected_pages = audio_meta.get("page_numbers")
    timings: list[dict[str, Any]] = list(audio_meta.get("beat_timings") or [])
    if not timings:
        # Fallback: hold the first requested page (or page 1) for the audio duration
        if isinstance(selected_pages, list) and selected_pages:
            first_pn = int(selected_pages[0])
        else:
            first_pn = project.pages[0].page_number if project.pages else 1
        timings = [
            {
                "beat_id": "b_0001",
                "kind": "silent_panel",
                "page_number": first_pn,
                "slot_id": "s1",
                "panel_id": f"p{first_pn}_s1",
                "speaker": "",
                "text": "",
                "style": "speech",
                "panel_bbox": [0.0, 0.0, 1.0, 1.0],
                "pan": 0.0,
                "ambient_mood": "noir_interior",
                "start_sec": 0.0,
                "end_sec": audio_dur,
                "speech_end_sec": audio_dur,
                "duration_sec": audio_dur,
            }
        ]

    # Extend last beat cleanly to exact total audio duration (covers reverb tail)
    if float(timings[-1]["end_sec"]) < audio_dur:
        timings[-1] = dict(timings[-1])
        timings[-1]["end_sec"] = audio_dur

    page_suffix = build_page_range_suffix(selected_pages)
    if owns_staged_wav and staged_wav_path is not None and staged_wav_path.is_file():
        pub_wav_rel = f"exports/{project.slug}_audio_drama{page_suffix}.wav"
        pub_wav_path = pdir / pub_wav_rel
        pub_wav_path.parent.mkdir(parents=True, exist_ok=True)
        pw_fd, pw_tmp = tempfile.mkstemp(prefix=".pub_audio_", suffix=".wav", dir=str(pub_wav_path.parent))
        os.close(pw_fd)
        try:
            shutil.copy2(staged_wav_path, pw_tmp)
            os.replace(pw_tmp, pub_wav_path)
            audio_meta["audio_path"] = pub_wav_rel
            audio_meta["audio_url"] = f"/api/projects/{project.slug}/files/{pub_wav_rel}"
        except Exception:
            Path(pw_tmp).unlink(missing_ok=True)
    comic_frames = max(1, int(math.ceil(audio_dur * eff_fps)))
    total_frames = title_frames + comic_frames
    if output_dir is not None:
        out_path = exports_dir / f"{project.slug}_motion_comic_{preset}{page_suffix}.mp4"
        poster_path = exports_dir / f"{project.slug}_motion_comic_{preset}{page_suffix}_poster.jpg"
        srt_path = exports_dir / f"{project.slug}_motion_comic_{preset}{page_suffix}.srt"
        vtt_path = exports_dir / f"{project.slug}_motion_comic_{preset}{page_suffix}.vtt"
        try:
            out_rel = str(out_path.relative_to(pdir)).replace("\\", "/")
            poster_rel = str(poster_path.relative_to(pdir)).replace("\\", "/")
            srt_rel = str(srt_path.relative_to(pdir)).replace("\\", "/")
            vtt_rel = str(vtt_path.relative_to(pdir)).replace("\\", "/")
        except ValueError:
            out_rel = str(out_path)
            poster_rel = str(poster_path)
            srt_rel = str(srt_path)
            vtt_rel = str(vtt_path)
    else:
        out_rel = f"exports/{project.slug}_motion_comic_{preset}{page_suffix}.mp4"
        out_path = pdir / out_rel
        poster_rel = f"exports/{project.slug}_motion_comic_{preset}{page_suffix}_poster.jpg"
        poster_path = pdir / poster_rel
        srt_rel = f"exports/{project.slug}_motion_comic_{preset}{page_suffix}.srt"
        srt_path = pdir / srt_rel
        vtt_rel = f"exports/{project.slug}_motion_comic_{preset}{page_suffix}.vtt"
        vtt_path = pdir / vtt_rel

    # Cache at most 2 page stage pairs (current + previous) to keep RAM bounded
    page_stage_cache: dict[int, tuple[Image.Image, Image.Image]] = {}
    spotlight_cache: dict[tuple[int, tuple[float, ...]], Image.Image] = {}

    def _get_page_stages(pn: int, *, pinned_pn: int | None = None) -> tuple[Image.Image, Image.Image]:
        if pn not in page_stage_cache:
            # Evict stale pages if cache exceeds 2 pages (never evicting `pinned_pn`)
            while len(page_stage_cache) >= 2:
                evict_candidates = [k for k in page_stage_cache if k != pinned_pn]
                if not evict_candidates:
                    break
                old_pn = evict_candidates[0]
                old_base, old_dim = page_stage_cache.pop(old_pn)
                for sk in [k for k in spotlight_cache if k[0] == old_pn]:
                    sp_im = spotlight_cache.pop(sk)
                    if sp_im is not old_base and sp_im is not old_dim:
                        sp_im.close()
                old_base.close()
                old_dim.close()
            page_im = _ensure_page_composite_image(project, pdir, pn)
            try:
                base_st = _mount_page_on_stage(page_im)
            finally:
                page_im.close()
            dim_arr = np.asarray(base_st, dtype=np.float32) * (1.0 - eff_dim)
            dim_st = Image.fromarray(np.clip(np.rint(dim_arr), 0, 255).astype(np.uint8), mode="RGB")
            page_stage_cache[pn] = (base_st, dim_st)
        return page_stage_cache[pn]

    def _get_spotlight_for_beat(
        pn: int,
        bbox: list[float],
        *,
        pinned_pn: int | None = None,
        pinned_key: tuple[int, tuple[float, ...]] | None = None,
    ) -> tuple[Image.Image, tuple[int, tuple[float, ...]]]:
        base_st, dim_st = _get_page_stages(pn, pinned_pn=pinned_pn)
        key = (pn, tuple(round(float(v), 3) for v in bbox[:4]))
        if eff_dim <= 0.01:
            return base_st, key
        if key not in spotlight_cache:
            if len(spotlight_cache) >= 6:
                evict_key = next((k for k in spotlight_cache if k != pinned_key), None)
                if evict_key is not None:
                    old_im = spotlight_cache.pop(evict_key)
                    owned_base_ids = {id(b) for b, _ in page_stage_cache.values()}
                    owned_dim_ids = {id(d) for _, d in page_stage_cache.values()}
                    if id(old_im) not in owned_base_ids and id(old_im) not in owned_dim_ids:
                        old_im.close()
            spotlight_cache[key] = _build_spotlight_stage(base_st, dim_st, bbox)
        return spotlight_cache[key], key

    # Precompute viewports for each beat
    beat_viewports = [
        compute_stage_viewport(b.get("panel_bbox"), (out_w, out_h))
        for b in timings
    ]

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".motion_", suffix=".mp4", dir=str(exports_dir))
    os.close(tmp_fd)
    tmp_mp4 = Path(tmp_name)
    tmp_mux_wav: Path | None = None
    mux_wav_path = wav_path
    if title_frames > 0 and exact_title_sec > 0.0:
        wfd, wname = tempfile.mkstemp(prefix=".motion_intro_", suffix=".wav", dir=str(exports_dir))
        os.close(wfd)
        tmp_mux_wav = Path(wname)
        mux_wav_path = _prepend_title_card_audio_wav(wav_path, exact_title_sec, tmp_mux_wav)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(eff_fps),
        "-i",
        "pipe:0",
        "-i",
        str(mux_wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-af",
        "aresample=48000,alimiter=limit=0.82:attack=3:release=50:level=disabled",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(tmp_mp4),
    ]

    fade_in_dur = min(0.35, audio_dur * 0.20)
    fade_out_dur = min(0.45, audio_dur * 0.25)
    poster_saved = False
    beat_idx = 0
    proc: subprocess.Popen[bytes] | None = None
    stderr_file = tempfile.TemporaryFile()
    stderr_out = b""
    title_backdrop: Image.Image | None = None
    last_progress_frame = -999
    progress_step = max(6, total_frames // 25)
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        if proc.stdin is None:
            raise MotionComicExportError("ffmpeg stdin pipe unavailable")

        pipe_broken = False
        if title_frames > 0:
            _emit_progress(
                "title_card",
                14.0,
                f"Rendering animated title card ({eff_title_sec:.1f}s)",
                frames_rendered=0,
                frames_total=total_frames,
            )
            first_page_num = int(timings[0]["page_number"]) if timings else 1
            first_base, _ = _get_page_stages(first_page_num)
            title_backdrop = _build_title_card_backdrop(first_base, (out_w, out_h))
            accent_hex = (
                getattr(project.page_chrome, "header_accent_color", None)
                or "#F5C542"
            )
            for tf_i in range(title_frames):
                _raise_if_cancelled("Motion Comic export cancelled during title card")
                tc_im = _render_title_card_frame(
                    title_backdrop,
                    title=project.title,
                    subtitle=project.subtitle or "",
                    issue_badge=project.issue_badge or "ISSUE #01",
                    accent_hex=str(accent_hex),
                    title_font_id=project.title_font,
                    dialogue_font_id=project.dialogue_font,
                    progress=tf_i / float(max(1, title_frames - 1)),
                )
                try:
                    proc.stdin.write(tc_im.tobytes())
                except BrokenPipeError:
                    pipe_broken = True
                    break
                finally:
                    tc_im.close()
                if tf_i - last_progress_frame >= progress_step:
                    last_progress_frame = tf_i
                    pct = 14.0 + 78.0 * (tf_i / float(max(1, total_frames)))
                    _emit_progress(
                        "title_card",
                        pct,
                        f"Title card frame {tf_i + 1}/{title_frames}",
                        frames_rendered=tf_i + 1,
                        frames_total=total_frames,
                    )

        for frame_i in (range(comic_frames) if not pipe_broken else range(0)):
            _raise_if_cancelled("Motion Comic export cancelled during frame encoding")
            t_sec = frame_i / float(eff_fps)
            while beat_idx + 1 < len(timings) and t_sec >= float(timings[beat_idx]["end_sec"]):
                beat_idx += 1

            cur_beat = timings[beat_idx]
            cur_start = float(cur_beat["start_sec"])
            cur_end = max(cur_start + 0.05, float(cur_beat["end_sec"]))
            cur_dur = cur_end - cur_start
            local_t = max(0.0, t_sec - cur_start)

            cur_pn = int(cur_beat["page_number"])
            cur_bbox = list(cur_beat.get("panel_bbox") or [0.0, 0.0, 1.0, 1.0])
            cur_vp = beat_viewports[beat_idx]
            cur_kind = str(cur_beat.get("kind") or "balloon")

            prev_beat = timings[beat_idx - 1] if beat_idx > 0 else None
            prev_pn = int(prev_beat["page_number"]) if prev_beat is not None else cur_pn
            prev_vp = beat_viewports[beat_idx - 1] if beat_idx > 0 else cur_vp

            trans_dur = min(0.42, cur_dur * 0.35)
            is_same_page_glide = prev_beat is not None and prev_pn == cur_pn and local_t < trans_dur
            if is_same_page_glide:
                u = ease_in_out_cubic(local_t / max(1e-4, trans_dur))
                zoom_now = (1.0 + eff_zoom) * (1.0 - u) + 1.0 * u
            else:
                hold_start = trans_dur if (prev_beat is not None and prev_pn == cur_pn) else 0.0
                hold_prog = max(0.0, min(1.0, (local_t - hold_start) / max(1e-4, cur_dur - hold_start)))
                zoom_now = 1.0 + eff_zoom * ease_in_out_cubic(hold_prog)

            shake_xy = (0.0, 0.0)
            if sfx_shake and cur_kind == "sfx" and local_t <= 0.36:
                decay = math.exp(-7.5 * local_t)
                amp = 9.0 * decay
                shake_xy = (
                    amp * math.sin(local_t * 78.0),
                    amp * 0.65 * math.cos(local_t * 64.0),
                )

            if prev_beat is not None and prev_pn != cur_pn and local_t < trans_dur:
                alpha = ease_in_out_cubic(local_t / max(1e-4, trans_dur))
                prev_stage, prev_sp_key = _get_spotlight_for_beat(
                    prev_pn, list(prev_beat.get("panel_bbox") or [0.0, 0.0, 1.0, 1.0])
                )
                cur_stage, _ = _get_spotlight_for_beat(
                    cur_pn, cur_bbox, pinned_pn=prev_pn, pinned_key=prev_sp_key
                )
                f_prev = _sample_camera_frame(prev_stage, prev_vp, (out_w, out_h), zoom_factor=1.0 + eff_zoom)
                f_cur = _sample_camera_frame(cur_stage, cur_vp, (out_w, out_h), zoom_factor=zoom_now, shake_xy=shake_xy)
                try:
                    frame_im = Image.blend(f_prev, f_cur, alpha)
                finally:
                    f_prev.close()
                    f_cur.close()
            else:
                if is_same_page_glide:
                    u = ease_in_out_cubic(local_t / max(1e-4, trans_dur))
                    interp_vp = (
                        prev_vp[0] + (cur_vp[0] - prev_vp[0]) * u,
                        prev_vp[1] + (cur_vp[1] - prev_vp[1]) * u,
                        prev_vp[2] + (cur_vp[2] - prev_vp[2]) * u,
                        prev_vp[3] + (cur_vp[3] - prev_vp[3]) * u,
                    )
                else:
                    interp_vp = cur_vp
                cur_stage, _ = _get_spotlight_for_beat(cur_pn, cur_bbox)
                frame_im = _sample_camera_frame(
                    cur_stage,
                    interp_vp,
                    (out_w, out_h),
                    zoom_factor=zoom_now,
                    shake_xy=shake_xy,
                )

            try:
                if burn_subtitles:
                    subbed = _draw_cinema_subtitle(
                        frame_im,
                        speaker=str(cur_beat.get("speaker") or ""),
                        text=str(cur_beat.get("text") or ""),
                        kind=cur_kind,
                        font_id=project.dialogue_font,
                    )
                    if subbed is not frame_im:
                        frame_im.close()
                        frame_im = subbed

                fade = 1.0
                if fade_in_dur > 1e-4 and t_sec < fade_in_dur:
                    fade = min(fade, max(0.0, t_sec / fade_in_dur))
                if fade_out_dur > 1e-4 and (audio_dur - t_sec) < fade_out_dur:
                    fade = min(fade, max(0.0, (audio_dur - t_sec) / fade_out_dur))
                if fade < 0.995:
                    arr = np.asarray(frame_im, dtype=np.float32) * fade
                    faded_im = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="RGB")
                    frame_im.close()
                    frame_im = faded_im

                if not poster_saved and t_sec >= min(0.45, audio_dur * 0.25):
                    frame_im.save(poster_path, format="JPEG", quality=86)
                    poster_saved = True

                try:
                    proc.stdin.write(frame_im.tobytes())
                except BrokenPipeError:
                    break
            finally:
                frame_im.close()

            abs_frame = title_frames + frame_i + 1
            if abs_frame - last_progress_frame >= progress_step or abs_frame == total_frames:
                last_progress_frame = abs_frame
                pct = 14.0 + 80.0 * (abs_frame / float(max(1, total_frames)))
                _emit_progress(
                    "encoding_frames",
                    pct,
                    f"Encoding frame {abs_frame}/{total_frames} (Page {cur_pn} {cur_beat.get('slot_id', '')})",
                    frames_rendered=abs_frame,
                    frames_total=total_frames,
                )

        _emit_progress(
            "finalizing",
            96.0,
            "Finalizing H.264/AAC MP4 container",
            frames_rendered=total_frames,
            frames_total=total_frames,
        )
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        encode_deadline = time.monotonic() + 120.0
        while True:
            _raise_if_cancelled("Motion Comic export cancelled during finalize")
            try:
                rc = proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= encode_deadline:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise MotionComicExportError(
                        "ffmpeg Motion Comic encode timed out after 120s"
                    ) from None
        stderr_file.seek(0)
        stderr_out = stderr_file.read()
        if rc != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 1024:
            detail = stderr_out.decode("utf-8", errors="replace").strip()
            raise MotionComicExportError(
                f"ffmpeg Motion Comic encode failed (exit {rc}): {detail[:400] or 'empty output'}"
            )

        _raise_if_cancelled("Motion Comic export cancelled before commit")
        os.replace(tmp_mp4, out_path)
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        raise
    finally:
        stderr_file.close()
        if title_backdrop is not None:
            title_backdrop.close()
        if tmp_mux_wav is not None and tmp_mux_wav.exists():
            tmp_mux_wav.unlink(missing_ok=True)
        if owns_staged_wav and staged_wav_path is not None and staged_wav_path.exists():
            staged_wav_path.unlink(missing_ok=True)
        owned_ids: set[int] = set()
        for base_st, dim_st in page_stage_cache.values():
            owned_ids.add(id(base_st))
            owned_ids.add(id(dim_st))
        for sp_im in spotlight_cache.values():
            if id(sp_im) not in owned_ids:
                try:
                    sp_im.close()
                except Exception:
                    pass
        for base_st, dim_st in page_stage_cache.values():
            base_st.close()
            dim_st.close()

    srt_text, vtt_text, cue_count = build_subtitle_sidecars(
        timings,
        time_offset_sec=exact_title_sec,
    )
    srt_path.write_text(srt_text, encoding="utf-8")
    vtt_path.write_text(vtt_text, encoding="utf-8")

    size_bytes = out_path.stat().st_size
    from panelpress.audio_service import measure_ffmpeg_ebur128

    video_mix_analysis: dict[str, Any] | None = (
        dict(audio_meta["mix_analysis"])
        if isinstance(audio_meta.get("mix_analysis"), dict)
        else None
    )
    mp4_ebur128 = measure_ffmpeg_ebur128(out_path, ffmpeg_bin=ffmpeg_bin)
    if mp4_ebur128 is not None:
        if video_mix_analysis is None:
            video_mix_analysis = {}
        video_mix_analysis.update(mp4_ebur128)
        tp_dbtp = mp4_ebur128.get("ebur128_true_peak_dbtp")
        if isinstance(tp_dbtp, (int, float)) and tp_dbtp > -0.3:
            diags = list(video_mix_analysis.get("diagnostics") or [])
            diags.append(f"Encoded MP4 true peak exceeded -0.3 dBTP ({tp_dbtp:.2f} dBTP)")
            video_mix_analysis["diagnostics"] = diags
            if video_mix_analysis.get("quality_grade") == "pass":
                video_mix_analysis["quality_grade"] = "warn"

    _emit_progress(
        "completed",
        100.0,
        f"Exported Motion Comic MP4 ({size_bytes / (1024 * 1024):.1f} MB)",
        frames_rendered=total_frames,
        frames_total=total_frames,
    )
    return {
        "ok": True,
        "slug": project.slug,
        "video_path": out_rel,
        "video_abs_path": str(out_path),
        "video_url": f"/api/projects/{project.slug}/files/{out_rel}",
        "poster_path": poster_rel if poster_saved and poster_path.is_file() else None,
        "poster_abs_path": str(poster_path) if poster_saved and poster_path.is_file() else None,
        "poster_url": (
            f"/api/projects/{project.slug}/files/{poster_rel}"
            if poster_saved and poster_path.is_file()
            else None
        ),
        "srt_path": srt_rel,
        "srt_url": f"/api/projects/{project.slug}/files/{srt_rel}",
        "vtt_path": vtt_rel,
        "vtt_url": f"/api/projects/{project.slug}/files/{vtt_rel}",
        "subtitle_cue_count": cue_count,
        "page_numbers": selected_pages,
        "audio_path": str(audio_meta["audio_path"]),
        "audio_url": str(audio_meta["audio_url"]),
        "duration_sec": round(total_dur, 3),
        "width": out_w,
        "height": out_h,
        "fps": eff_fps,
        "frame_count": total_frames,
        "size_bytes": size_bytes,
        "aspect_ratio": preset,
        "burn_subtitles": bool(burn_subtitles),
        "include_title_card": bool(eff_include_title),
        "title_card_sec": float(round(exact_title_sec, 3)),
        "beat_count": int(audio_meta.get("beat_count") or len(timings)),
        "spoken_count": int(audio_meta.get("spoken_count") or 0),
        "sfx_count": int(audio_meta.get("sfx_count") or 0),
        "stereo": bool(audio_meta.get("stereo", stereo)),
        "reverb_amount": float(audio_meta.get("reverb_amount", reverb_amount)),
        "include_music": bool(audio_meta.get("include_music", False)),
        "music_gain": float(audio_meta.get("music_gain", 0.0)),
        "mix_analysis": video_mix_analysis,
        "music_theme": audio_meta.get("music_theme"),
        "dynamic_page_scores": bool(audio_meta.get("dynamic_page_scores", dynamic_page_scores)),
        "page_music_themes": dict(audio_meta.get("page_music_themes") or {}),
        "score_transitions": int(audio_meta.get("score_transitions") or 0),
        "beat_timings": timings,
        "warnings": list(audio_meta.get("warnings") or []),
    }


def _render_chapter_bumper_mp4(
    *,
    ffmpeg_bin: str,
    out_mp4: Path,
    backdrop_source: Image.Image,
    out_size: tuple[int, int],
    fps: int,
    chapter_label: str,
    title: str,
    subtitle: str,
    accent_hex: str,
    title_font_id: str | None,
    dialogue_font_id: str | None,
    duration_sec: float,
    stereo: bool = True,
    cancel_event: threading.Event | None = None,
) -> float:
    """Render a short animated chapter divider bumper MP4 with a warm cinema chord swell."""
    out_w, out_h = out_size
    eff_dur = max(0.8, min(5.0, float(duration_sec)))
    frame_count = max(8, int(round(eff_dur * fps)))
    exact_dur = frame_count / float(fps)
    sr = 24000
    n_samp = max(1, int(round(exact_dur * sr)))
    t = np.arange(n_samp, dtype=np.float64) / float(sr)
    env = np.sin(np.pi * np.clip(t / max(1e-4, exact_dur), 0.0, 1.0)) ** 1.3
    chord = (
        0.48 * np.sin(2.0 * math.pi * 130.81 * t)
        + 0.30 * np.sin(2.0 * math.pi * 196.00 * t)
        + 0.22 * np.sin(2.0 * math.pi * 329.63 * t)
    ) * env * 0.14
    pcm = np.clip(np.rint(chord * 32767.0), -32768, 32767).astype("<i2")
    nch = 2 if stereo else 1
    if stereo:
        inter = np.empty(n_samp * 2, dtype="<i2")
        inter[0::2] = pcm
        inter[1::2] = pcm
        audio_bytes = inter.tobytes()
    else:
        audio_bytes = pcm.tobytes()

    wav_fd, wav_name = tempfile.mkstemp(prefix=".bumper_", suffix=".wav", dir=str(out_mp4.parent))
    os.close(wav_fd)
    wav_path = Path(wav_name)
    backdrop = _build_title_card_backdrop(backdrop_source, out_size)
    stderr_file = tempfile.TemporaryFile()
    proc: subprocess.Popen[bytes] | None = None
    try:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(nch)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(audio_bytes)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(wav_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file)
        if proc.stdin is None:
            raise MotionComicExportError("ffmpeg stdin unavailable for chapter bumper")
        for fi in range(frame_count):
            if cancel_event is not None and cancel_event.is_set():
                from panelpress.adapters.cloud_image import RenderCancelledError

                raise RenderCancelledError("Episode reel cancelled during chapter bumper")
            fr = _render_title_card_frame(
                backdrop,
                title=title,
                subtitle=subtitle,
                issue_badge=chapter_label,
                accent_hex=accent_hex,
                title_font_id=title_font_id,
                dialogue_font_id=dialogue_font_id,
                progress=fi / float(max(1, frame_count - 1)),
            )
            try:
                proc.stdin.write(fr.tobytes())
            except BrokenPipeError:
                break
            finally:
                fr.close()
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        bumper_deadline = time.monotonic() + 60.0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                proc.wait(timeout=5)
                from panelpress.adapters.cloud_image import RenderCancelledError

                raise RenderCancelledError("Episode reel cancelled during chapter bumper finalize")
            try:
                rc = proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= bumper_deadline:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise MotionComicExportError("Chapter bumper encode timed out after 60s") from None
        if rc != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 512:
            stderr_file.seek(0)
            detail = stderr_file.read().decode("utf-8", errors="replace").strip()[:300]
            raise MotionComicExportError(f"Chapter bumper encode failed (exit {rc}): {detail}")
    finally:
        stderr_file.close()
        backdrop.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        wav_path.unlink(missing_ok=True)
    return exact_dur


def export_episode_reel_video(
    *,
    primary_slug: str,
    chapter_slugs: list[str] | None,
    project_store: ProjectStore,
    config_manager: Any,
    engine_registry: Any,
    aspect_ratio: MotionAspectPreset = "landscape",
    fps: int = 24,
    burn_subtitles: bool = False,
    spotlight_dim: float = 0.34,
    ken_burns_zoom: float = 0.06,
    sfx_shake: bool = True,
    include_chapter_bumpers: bool = True,
    bumper_sec: float = 2.0,
    voice_mode: Literal["cast", "single"] = "cast",
    include_sfx: bool = True,
    include_ambient: bool = True,
    include_music: bool = True,
    voice_gain: float = 1.0,
    sfx_gain: float = 0.78,
    ambient_gain: float = 0.26,
    music_gain: float = 0.46,
    music_theme: str | None = None,
    dynamic_page_scores: bool = True,
    chapter_music_themes: dict[str, str] | None = None,
    beat_gap_sec: float = 0.34,
    synthesize_missing: bool = True,
    requested_engine_id: str | None = None,
    stereo: bool = True,
    reverb_amount: float = 0.18,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Stitch multiple PanelPress chapters/issues into one unified H.264/AAC Motion Comic
    Episode Reel MP4 with chapter bumpers and time-shifted unified `.srt`/`.vtt` subtitles.
    """
    from panelpress.project_store import validate_slug

    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin:
        raise MotionComicExportError(
            "No working ffmpeg binary found on PATH or via imageio-ffmpeg; install ffmpeg to export Episode Reel MP4."
        )

    preset = str(aspect_ratio or "landscape").strip().lower()
    if preset not in _ASPECT_DIMENSIONS:
        raise ValueError(f"Unsupported aspect_ratio {aspect_ratio!r}; expected landscape, portrait, or square.")
    out_w, out_h = _ASPECT_DIMENSIONS[preset]
    eff_fps = max(12, min(30, int(fps or 24)))
    clean_primary = validate_slug(primary_slug)
    primary_proj = project_store.get_project(clean_primary)

    # Resolve ordered chapter slugs (explicit list -> matching series_id -> primary alone)
    if chapter_slugs is not None and len(chapter_slugs) == 0:
        raise ValueError("chapter_slugs must contain at least one project slug when provided.")
    resolved_slugs: list[str] = []
    if chapter_slugs:
        for raw_s in chapter_slugs[:12]:
            cs = validate_slug(str(raw_s).strip())
            if cs not in resolved_slugs:
                resolved_slugs.append(cs)
    else:
        # Walk parent_project_slug lineage to find root ancestor and all sibling/descendant chapters
        all_projs: dict[str, Any] = {}
        for summary in project_store.list_projects():
            try:
                cand = project_store.get_project(summary["slug"])
                all_projs[cand.slug] = cand
            except Exception:
                continue
        all_projs.setdefault(clean_primary, primary_proj)
        root_slug = clean_primary
        seen_up: set[str] = {root_slug}
        while True:
            cur_p = all_projs.get(root_slug)
            parent_s = str(getattr(cur_p, "parent_project_slug", "") or "").strip()
            if not parent_s or parent_s in seen_up or parent_s not in all_projs:
                break
            seen_up.add(parent_s)
            root_slug = parent_s
        # Collect root + all descendants via BFS
        family: list[tuple[int, str]] = []
        visited: set[str] = {root_slug}
        queue: list[str] = [root_slug]
        while queue:
            cur_s = queue.pop(0)
            cur_p = all_projs.get(cur_s)
            if cur_p is not None:
                ch_num = int(getattr(cur_p, "series_chapter_number", 1) or 1)
                family.append((ch_num, cur_p.slug))
            for cand_slug, cand_p in all_projs.items():
                if cand_slug in visited:
                    continue
                if str(getattr(cand_p, "parent_project_slug", "") or "").strip() == cur_s:
                    visited.add(cand_slug)
                    queue.append(cand_slug)
        family.sort(key=lambda item: (item[0], item[1]))
        resolved_slugs = [s for _, s in family[:12]] or [clean_primary]

    if not resolved_slugs:
        raise ValueError("At least one chapter slug is required to export an Episode Reel.")

    # Verify all chapter projects exist upfront before doing any rendering
    chapter_projects = [project_store.get_project(cs) for cs in resolved_slugs]
    primary_dir = project_store.project_dir(clean_primary)
    exports_dir = primary_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, pct: float, detail: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb({"stage": stage, "progress_pct": round(max(0.0, min(100.0, pct)), 1), "detail": detail})
            except Exception:
                pass

    def _check_cancel(msg: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            from panelpress.adapters.cloud_image import RenderCancelledError

            raise RenderCancelledError(msg)

    eff_include_music = bool(include_music and float(music_gain) > 0.001)
    out_rel = f"exports/{clean_primary}_episode_reel_{preset}.mp4"
    out_path = primary_dir / out_rel
    poster_rel = f"exports/{clean_primary}_episode_reel_{preset}_poster.jpg"
    poster_path = primary_dir / poster_rel
    srt_rel = f"exports/{clean_primary}_episode_reel_{preset}.srt"
    srt_path = primary_dir / srt_rel
    vtt_rel = f"exports/{clean_primary}_episode_reel_{preset}.vtt"
    vtt_path = primary_dir / vtt_rel

    # Render all chapter bumpers & intermediate chapter MP4s inside an isolated staging dir
    # so standalone chapter Motion Comic MP4/WAV/SRT/VTT exports are NEVER overwritten.
    stage_dir = Path(tempfile.mkdtemp(prefix=".ep_reel_stage_", dir=str(exports_dir)))
    segment_paths: list[Path] = []
    chapters_meta: list[dict[str, Any]] = []
    chapter_mixes: list[dict[str, Any]] = []
    all_timings: list[dict[str, Any]] = []
    running_offset_sec = 0.0
    first_poster_src: Path | None = None
    total_ch = len(chapter_projects)

    try:
        for ch_idx, ch_proj in enumerate(chapter_projects):
            _check_cancel(f"Episode reel cancelled before chapter {ch_idx + 1}")
            base_pct = (ch_idx / float(total_ch)) * 78.0
            _emit(
                "rendering_chapters",
                base_pct + 4.0,
                f"Rendering chapter {ch_idx + 1}/{total_ch}: {ch_proj.title}",
            )
            ch_dir = project_store.project_dir(ch_proj.slug)
            if include_chapter_bumpers:
                b_path = stage_dir / f"bumper_{ch_idx + 1:02d}.mp4"
                first_pn = ch_proj.pages[0].page_number if ch_proj.pages else 1
                first_im = _ensure_page_composite_image(
                    ch_proj,
                    ch_dir,
                    first_pn,
                    project_lock=project_store.get_lock(ch_proj.slug),
                )
                try:
                    accent_hex = getattr(ch_proj.page_chrome, "header_accent_color", None) or "#E5484D"
                    b_dur_est = _render_chapter_bumper_mp4(
                        ffmpeg_bin=ffmpeg_bin,
                        out_mp4=b_path,
                        backdrop_source=first_im,
                        out_size=(out_w, out_h),
                        fps=eff_fps,
                        chapter_label=f"CHAPTER {ch_idx + 1:02d}",
                        title=ch_proj.title,
                        subtitle=ch_proj.subtitle or ch_proj.issue_badge or "",
                        accent_hex=str(accent_hex),
                        title_font_id=ch_proj.title_font,
                        dialogue_font_id=ch_proj.dialogue_font,
                        duration_sec=bumper_sec,
                        stereo=stereo,
                        cancel_event=cancel_event,
                    )
                finally:
                    first_im.close()
                b_dur_actual = _probe_media_duration_sec(ffmpeg_bin, b_path, b_dur_est)
                segment_paths.append(b_path)
                running_offset_sec += b_dur_actual

            ch_music_theme = (
                (chapter_music_themes or {}).get(ch_proj.slug)
                or music_theme
                or getattr(ch_proj, "default_music_theme", None)
            )
            ch_stage_dir = stage_dir / f"ch_{ch_idx + 1:02d}"
            ch_res = export_motion_comic_video(
                slug=ch_proj.slug,
                project_store=project_store,
                config_manager=config_manager,
                engine_registry=engine_registry,
                aspect_ratio=preset,  # type: ignore[arg-type]
                fps=eff_fps,
                burn_subtitles=burn_subtitles,
                spotlight_dim=spotlight_dim,
                ken_burns_zoom=ken_burns_zoom,
                sfx_shake=sfx_shake,
                include_title_card=False,
                voice_mode=voice_mode,
                include_sfx=include_sfx,
                include_ambient=include_ambient,
                include_music=eff_include_music,
                voice_gain=voice_gain,
                sfx_gain=sfx_gain,
                ambient_gain=ambient_gain,
                music_gain=music_gain,
                music_theme=ch_music_theme,
                dynamic_page_scores=dynamic_page_scores,
                beat_gap_sec=beat_gap_sec,
                synthesize_missing=synthesize_missing,
                requested_engine_id=requested_engine_id,
                stereo=stereo,
                reverb_amount=reverb_amount,
                output_dir=ch_stage_dir,
                cancel_event=cancel_event,
            )
            ch_mp4 = Path(str(ch_res.get("video_abs_path") or (ch_dir / str(ch_res["video_path"]))))
            segment_paths.append(ch_mp4)
            if first_poster_src is None and ch_res.get("poster_abs_path"):
                cand_poster = Path(str(ch_res["poster_abs_path"]))
                if cand_poster.is_file():
                    first_poster_src = cand_poster

            ch_start_sec = round(running_offset_sec, 3)
            for b in list(ch_res.get("beat_timings") or []):
                shifted = dict(b)
                shifted["start_sec"] = round(float(b.get("start_sec") or 0.0) + running_offset_sec, 4)
                shifted["end_sec"] = round(float(b.get("end_sec") or 0.0) + running_offset_sec, 4)
                if b.get("speech_end_sec") is not None:
                    shifted["speech_end_sec"] = round(float(b["speech_end_sec"]) + running_offset_sec, 4)
                all_timings.append(shifted)

            ch_dur_est = float(ch_res.get("duration_sec") or 0.0)
            ch_dur_actual = _probe_media_duration_sec(ffmpeg_bin, ch_mp4, ch_dur_est)
            running_offset_sec += ch_dur_actual
            if isinstance(ch_res.get("mix_analysis"), dict):
                chapter_mixes.append(dict(ch_res["mix_analysis"]))
            chapters_meta.append(
                {
                    "chapter_index": ch_idx + 1,
                    "slug": ch_proj.slug,
                    "title": ch_proj.title,
                    "start_sec": ch_start_sec,
                    "duration_sec": round(ch_dur_actual, 3),
                    "beat_count": int(ch_res.get("beat_count") or 0),
                    "video_path": out_rel,
                }
            )

        _check_cancel("Episode reel cancelled before stitching")
        _emit("stitching_reel", 84.0, f"Stitching {len(segment_paths)} video segment(s) into Episode Reel MP4")

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".ep_reel_", suffix=".mp4", dir=str(exports_dir))
        os.close(tmp_fd)
        tmp_mp4 = Path(tmp_name)

        n_seg = len(segment_paths)
        cmd = [ffmpeg_bin, "-nostdin", "-y", "-loglevel", "error"]
        for seg in segment_paths:
            cmd.extend(["-i", str(seg)])
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        ch_layout = "stereo" if stereo else "mono"
        for idx in range(n_seg):
            filter_parts.append(
                f"[{idx}:v:0]scale={out_w}:{out_h},setsar=1,fps={eff_fps},format=yuv420p[v{idx}]"
            )
            filter_parts.append(
                f"[{idx}:a:0]aresample=48000,aformat=channel_layouts={ch_layout}[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={n_seg}:v=1:a=1[vout][aconcat];"
            "[aconcat]alimiter=limit=0.82:attack=3:release=50:level=disabled[aout]"
        )
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_mp4),
            ]
        )
        stderr_file = tempfile.TemporaryFile()
        stitch_proc: subprocess.Popen[bytes] | None = None
        try:
            stitch_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
            deadline = time.monotonic() + 300.0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    stitch_proc.kill()
                    stitch_proc.wait(timeout=5)
                    tmp_mp4.unlink(missing_ok=True)
                    from panelpress.adapters.cloud_image import RenderCancelledError

                    raise RenderCancelledError("Episode reel cancelled during stitching")
                try:
                    rc = stitch_proc.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        stitch_proc.kill()
                        stitch_proc.wait(timeout=5)
                        tmp_mp4.unlink(missing_ok=True)
                        raise MotionComicExportError(
                            "Episode Reel stitch timed out after 300s"
                        ) from None
            if rc != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 1024:
                stderr_file.seek(0)
                detail = stderr_file.read().decode("utf-8", errors="replace").strip()[:360]
                tmp_mp4.unlink(missing_ok=True)
                raise MotionComicExportError(f"Episode Reel stitch failed (exit {rc}): {detail}")
        except Exception:
            if stitch_proc is not None and stitch_proc.poll() is None:
                stitch_proc.kill()
                stitch_proc.wait(timeout=5)
            tmp_mp4.unlink(missing_ok=True)
            raise
        finally:
            stderr_file.close()

        os.replace(tmp_mp4, out_path)
        if first_poster_src is not None and first_poster_src.is_file():
            shutil.copy2(first_poster_src, poster_path)

        srt_text, vtt_text, cue_count = build_subtitle_sidecars(all_timings, time_offset_sec=0.0)
        for target_p, content in ((srt_path, srt_text), (vtt_path, vtt_text)):
            s_fd, s_tmp = tempfile.mkstemp(prefix=".sub_", suffix=target_p.suffix, dir=str(exports_dir))
            try:
                with os.fdopen(s_fd, "w", encoding="utf-8") as sf:
                    sf.write(content)
                os.replace(s_tmp, target_p)
            except Exception:
                Path(s_tmp).unlink(missing_ok=True)
                raise
        size_bytes = out_path.stat().st_size
        final_dur = _probe_media_duration_sec(ffmpeg_bin, out_path, running_offset_sec)

        from panelpress.audio_service import measure_ffmpeg_ebur128

        reel_ebur128 = measure_ffmpeg_ebur128(out_path, ffmpeg_bin=ffmpeg_bin)
        reel_mix_analysis = _aggregate_reel_mix_analysis(chapter_mixes, reel_ebur128)

        _emit("completed", 100.0, f"Stitched {total_ch}-chapter Episode Reel ({size_bytes / (1024 * 1024):.1f} MB)")
        return {
            "ok": True,
            "slug": clean_primary,
            "chapter_slugs": resolved_slugs,
            "chapter_count": total_ch,
            "chapters": chapters_meta,
            "video_path": out_rel,
            "video_url": f"/api/projects/{clean_primary}/files/{out_rel}",
            "poster_path": poster_rel if poster_path.is_file() else None,
            "poster_url": f"/api/projects/{clean_primary}/files/{poster_rel}" if poster_path.is_file() else None,
            "srt_path": srt_rel,
            "srt_url": f"/api/projects/{clean_primary}/files/{srt_rel}",
            "vtt_path": vtt_rel,
            "vtt_url": f"/api/projects/{clean_primary}/files/{vtt_rel}",
            "subtitle_cue_count": cue_count,
            "duration_sec": round(final_dur, 3),
            "width": out_w,
            "height": out_h,
            "fps": eff_fps,
            "size_bytes": size_bytes,
            "aspect_ratio": preset,
            "include_chapter_bumpers": bool(include_chapter_bumpers),
            "include_music": eff_include_music,
            "mix_analysis": reel_mix_analysis,
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _aggregate_reel_mix_analysis(
    chapter_mixes: list[dict[str, Any]],
    reel_ebur128: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not chapter_mixes and reel_ebur128 is None:
        return None

    def _mean_field(key: str) -> float | None:
        vals = [float(m[key]) for m in chapter_mixes if isinstance(m.get(key), (int, float))]
        return round(sum(vals) / float(len(vals)), 2) if vals else None

    clipping_samples = sum(
        int(m.get("clipping_samples") or 0) for m in chapter_mixes
    )
    integrated_lufs = (
        float(reel_ebur128["ebur128_integrated_lufs"])
        if reel_ebur128 and isinstance(reel_ebur128.get("ebur128_integrated_lufs"), (int, float))
        else (_mean_field("integrated_lufs") or -70.0)
    )
    peak_vals = [
        float(m["true_peak_dbfs"])
        for m in chapter_mixes
        if isinstance(m.get("true_peak_dbfs"), (int, float))
    ]
    true_peak_dbfs = (
        float(reel_ebur128["ebur128_true_peak_dbtp"])
        if reel_ebur128 and isinstance(reel_ebur128.get("ebur128_true_peak_dbtp"), (int, float))
        else (round(max(peak_vals), 2) if peak_vals else -96.0)
    )

    diagnostics: list[str] = []
    seen_diags: set[str] = set()
    for m in chapter_mixes:
        for d in m.get("diagnostics") or []:
            ds = str(d).strip()
            if ds and ds not in seen_diags:
                seen_diags.add(ds)
                diagnostics.append(ds)

    grade: Literal["pass", "warn", "fail"] = "pass"
    if clipping_samples > 0 or any(m.get("quality_grade") == "fail" for m in chapter_mixes):
        grade = "fail"
    elif any(m.get("quality_grade") == "warn" for m in chapter_mixes):
        grade = "warn"

    if reel_ebur128 and isinstance(reel_ebur128.get("ebur128_true_peak_dbtp"), (int, float)):
        tp_dbtp = float(reel_ebur128["ebur128_true_peak_dbtp"])
        if tp_dbtp > -0.3:
            msg = f"Encoded Episode Reel true peak exceeded -0.3 dBTP ({tp_dbtp:.2f} dBTP)"
            if msg not in seen_diags:
                diagnostics.append(msg)
            if grade == "pass":
                grade = "warn"

    out: dict[str, Any] = {
        "integrated_lufs": round(integrated_lufs, 2),
        "overall_rms_dbfs": _mean_field("overall_rms_dbfs"),
        "true_peak_dbfs": round(true_peak_dbfs, 2),
        "clipping_samples": clipping_samples,
        "dialogue_rms_dbfs": _mean_field("dialogue_rms_dbfs"),
        "music_under_speech_dbfs": _mean_field("music_under_speech_dbfs"),
        "music_in_gaps_dbfs": _mean_field("music_in_gaps_dbfs"),
        "music_to_dialogue_db": _mean_field("music_to_dialogue_db"),
        "dynamic_range_db": _mean_field("dynamic_range_db"),
        "music_auto_trim_db": _mean_field("music_auto_trim_db") or 0.0,
        "quality_grade": grade,
        "diagnostics": diagnostics,
    }
    if reel_ebur128:
        out.update(reel_ebur128)
    return out
