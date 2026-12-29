"""Motion Comic MP4 Video Exporter synced sample-accurately to Spatial Stereo Audio Drama."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from panelpress.compositor.fonts import get_comic_font, measure_text_width
from panelpress.compositor.koma import render_koma_page
from panelpress.compositor.lettering import sanitize_comic_text
from panelpress.project_store import ProjectStore, resolve_safe_repo_path
from panelpress.templates_meta import PAGE_H, PAGE_W

MotionAspectPreset = Literal["landscape", "portrait", "square"]

_ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "landscape": (1280, 720),
    "portrait": (720, 1280),
    "square": (1080, 1080),
}

_THEATER_BG_RGB = (11, 13, 20)
_STAGE_PAD_X = 480
_STAGE_PAD_Y = 360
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
    Compute a distortion-free `(cx, cy, vw, vh)` camera viewport in padded stage coordinates
    that cleanly encloses `panel_bbox` with the exact output aspect ratio `out_size`.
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

    stage_w = float(page_w + 2 * pad_x)
    stage_h = float(page_h + 2 * pad_y)
    # Clamp viewport so it never exceeds stage bounds
    if vw > stage_w:
        vw = stage_w
        vh = vw / target_ar
    if vh > stage_h:
        vh = stage_h
        vw = vh * target_ar

    half_w = vw * 0.5
    half_h = vh * 0.5
    cx = max(half_w, min(stage_w - half_w, cx))
    cy = max(half_h, min(stage_h - half_h, cy))
    return (cx, cy, vw, vh)


def _mount_page_on_stage(page_rgb: Image.Image) -> Image.Image:
    stage = Image.new(
        "RGB",
        (PAGE_W + 2 * _STAGE_PAD_X, PAGE_H + 2 * _STAGE_PAD_Y),
        color=_THEATER_BG_RGB,
    )
    if page_rgb.size != (PAGE_W, PAGE_H):
        resized = page_rgb.resize((PAGE_W, PAGE_H), Image.Resampling.LANCZOS)
        try:
            stage.paste(resized, (_STAGE_PAD_X, _STAGE_PAD_Y))
        finally:
            resized.close()
    else:
        stage.paste(page_rgb, (_STAGE_PAD_X, _STAGE_PAD_Y))
    return stage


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
        rx0 = int(_STAGE_PAD_X + bx0 * PAGE_W) - 8
        ry0 = int(_STAGE_PAD_Y + by0 * PAGE_H) - 8
        rx1 = int(_STAGE_PAD_X + bx1 * PAGE_W) + 8
        ry1 = int(_STAGE_PAD_Y + by1 * PAGE_H) + 8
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
    cx, cy, vw, vh = viewport
    eff_zoom = max(0.85, min(1.35, float(zoom_factor)))
    zw = vw / eff_zoom
    zh = vh / eff_zoom
    sx, sy = float(shake_xy[0]), float(shake_xy[1])
    x0 = max(0.0, min(stage.width - zw, (cx + sx) - zw * 0.5))
    y0 = max(0.0, min(stage.height - zh, (cy + sy) - zh * 0.5))
    x1 = min(float(stage.width), x0 + zw)
    y1 = min(float(stage.height), y0 + zh)
    crop = stage.crop((int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))))
    try:
        return crop.resize(out_size, Image.Resampling.BILINEAR)
    finally:
        crop.close()


def _draw_cinema_subtitle(
    frame: Image.Image,
    *,
    speaker: str,
    text: str,
    kind: str,
    font_id: str | None = None,
) -> Image.Image:
    clean_txt = sanitize_comic_text(text).strip()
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
    render_koma_page(
        page,
        out_png,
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
    with Image.open(out_png) as im:
        return im.convert("RGB")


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
    voice_mode: Literal["cast", "single"] = "cast",
    include_sfx: bool = True,
    include_ambient: bool = True,
    voice_gain: float = 1.0,
    sfx_gain: float = 0.78,
    ambient_gain: float = 0.24,
    beat_gap_sec: float = 0.34,
    synthesize_missing: bool = True,
    requested_engine_id: str | None = None,
    stereo: bool = True,
    reverb_amount: float = 0.18,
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

    project = project_store.get_project(slug)
    pdir = project_store.project_dir(slug)
    exports_dir = pdir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master the Spatial Stereo Audio Drama WAV + exact beat timing ledger
    from panelpress.audio_service import export_audio_drama_mix

    audio_meta = export_audio_drama_mix(
        slug=slug,
        project_store=project_store,
        config_manager=config_manager,
        engine_registry=engine_registry,
        voice_mode=voice_mode,
        include_sfx=include_sfx,
        include_ambient=include_ambient,
        voice_gain=voice_gain,
        sfx_gain=sfx_gain,
        ambient_gain=ambient_gain,
        beat_gap_sec=beat_gap_sec,
        synthesize_missing=synthesize_missing,
        requested_engine_id=requested_engine_id,
        stereo=stereo,
        reverb_amount=reverb_amount,
    )
    wav_path = pdir / str(audio_meta["audio_path"])
    if not wav_path.is_file():
        raise MotionComicExportError(f"Mastered audio track missing at {wav_path}")

    total_dur = max(0.5, float(audio_meta.get("duration_sec") or 0.5))
    timings: list[dict[str, Any]] = list(audio_meta.get("beat_timings") or [])
    if not timings:
        # Fallback: hold page 1 for the audio duration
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
                "end_sec": total_dur,
                "speech_end_sec": total_dur,
                "duration_sec": total_dur,
            }
        ]

    # Extend last beat cleanly to exact total audio duration (covers reverb tail)
    if float(timings[-1]["end_sec"]) < total_dur:
        timings[-1] = dict(timings[-1])
        timings[-1]["end_sec"] = total_dur

    total_frames = max(1, int(math.ceil(total_dur * eff_fps)))
    out_rel = f"exports/{project.slug}_motion_comic_{preset}.mp4"
    out_path = pdir / out_rel
    poster_rel = f"exports/{project.slug}_motion_comic_{preset}_poster.jpg"
    poster_path = pdir / poster_rel

    # Cache at most 2 page stage pairs (current + previous) to keep RAM bounded
    page_stage_cache: dict[int, tuple[Image.Image, Image.Image]] = {}
    spotlight_cache: dict[tuple[int, tuple[float, ...]], Image.Image] = {}

    def _get_page_stages(pn: int) -> tuple[Image.Image, Image.Image]:
        if pn not in page_stage_cache:
            # Evict stale pages if cache exceeds 2 pages
            while len(page_stage_cache) >= 2:
                old_pn = next(iter(page_stage_cache))
                old_base, old_dim = page_stage_cache.pop(old_pn)
                old_base.close()
                old_dim.close()
                for sk in [k for k in spotlight_cache if k[0] == old_pn]:
                    sp_im = spotlight_cache.pop(sk)
                    if sp_im is not old_base:
                        sp_im.close()
            page_im = _ensure_page_composite_image(project, pdir, pn)
            try:
                base_st = _mount_page_on_stage(page_im)
            finally:
                page_im.close()
            dim_arr = np.asarray(base_st, dtype=np.float32) * (1.0 - eff_dim)
            dim_st = Image.fromarray(np.clip(np.rint(dim_arr), 0, 255).astype(np.uint8), mode="RGB")
            page_stage_cache[pn] = (base_st, dim_st)
        return page_stage_cache[pn]

    def _get_spotlight_for_beat(pn: int, bbox: list[float]) -> Image.Image:
        base_st, dim_st = _get_page_stages(pn)
        if eff_dim <= 0.01:
            return base_st
        key = (pn, tuple(round(float(v), 3) for v in bbox[:4]))
        if key not in spotlight_cache:
            if len(spotlight_cache) >= 6:
                oldest = next(iter(spotlight_cache))
                old_im = spotlight_cache.pop(oldest)
                if old_im is not base_st:
                    old_im.close()
            spotlight_cache[key] = _build_spotlight_stage(base_st, dim_st, bbox)
        return spotlight_cache[key]

    # Precompute viewports for each beat
    beat_viewports = [
        compute_stage_viewport(b.get("panel_bbox"), (out_w, out_h))
        for b in timings
    ]

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".motion_", suffix=".mp4", dir=str(exports_dir))
    os.close(tmp_fd)
    tmp_mp4 = Path(tmp_name)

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
        "-movflags",
        "+faststart",
        "-shortest",
        str(tmp_mp4),
    ]

    poster_saved = False
    beat_idx = 0
    proc: subprocess.Popen[bytes] | None = None
    stderr_out = b""
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if proc.stdin is None:
            raise MotionComicExportError("ffmpeg stdin pipe unavailable")

        for frame_i in range(total_frames):
            t_sec = frame_i / float(eff_fps)
            while beat_idx + 1 < len(timings) and t_sec >= float(timings[beat_idx]["end_sec"]):
                beat_idx += 1

            cur_beat = timings[beat_idx]
            cur_start = float(cur_beat["start_sec"])
            cur_end = max(cur_start + 0.05, float(cur_beat["end_sec"]))
            cur_dur = cur_end - cur_start
            local_t = max(0.0, t_sec - cur_start)
            progress = max(0.0, min(1.0, local_t / cur_dur))

            cur_pn = int(cur_beat["page_number"])
            cur_bbox = list(cur_beat.get("panel_bbox") or [0.0, 0.0, 1.0, 1.0])
            cur_vp = beat_viewports[beat_idx]
            cur_kind = str(cur_beat.get("kind") or "balloon")

            prev_beat = timings[beat_idx - 1] if beat_idx > 0 else None
            prev_pn = int(prev_beat["page_number"]) if prev_beat is not None else cur_pn
            prev_vp = beat_viewports[beat_idx - 1] if beat_idx > 0 else cur_vp

            trans_dur = min(0.42, cur_dur * 0.35)
            zoom_now = 1.0 + eff_zoom * ease_in_out_cubic(progress)

            shake_xy = (0.0, 0.0)
            if sfx_shake and cur_kind == "sfx" and local_t <= 0.36:
                decay = math.exp(-7.5 * local_t)
                amp = 9.0 * decay
                shake_xy = (
                    amp * math.sin(local_t * 78.0),
                    amp * 0.65 * math.cos(local_t * 64.0),
                )

            if prev_beat is not None and prev_pn != cur_pn and local_t < trans_dur:
                # Cross-dissolve between pages
                alpha = ease_in_out_cubic(local_t / max(1e-4, trans_dur))
                prev_stage = _get_spotlight_for_beat(
                    prev_pn, list(prev_beat.get("panel_bbox") or [0.0, 0.0, 1.0, 1.0])
                )
                cur_stage = _get_spotlight_for_beat(cur_pn, cur_bbox)
                f_prev = _sample_camera_frame(prev_stage, prev_vp, (out_w, out_h), zoom_factor=1.0 + eff_zoom)
                f_cur = _sample_camera_frame(cur_stage, cur_vp, (out_w, out_h), zoom_factor=zoom_now, shake_xy=shake_xy)
                try:
                    frame_im = Image.blend(f_prev, f_cur, alpha)
                finally:
                    f_prev.close()
                    f_cur.close()
            else:
                # Smooth cubic camera glide between panels on the same page
                if prev_beat is not None and prev_pn == cur_pn and local_t < trans_dur:
                    u = ease_in_out_cubic(local_t / max(1e-4, trans_dur))
                    interp_vp = (
                        prev_vp[0] + (cur_vp[0] - prev_vp[0]) * u,
                        prev_vp[1] + (cur_vp[1] - prev_vp[1]) * u,
                        prev_vp[2] + (cur_vp[2] - prev_vp[2]) * u,
                        prev_vp[3] + (cur_vp[3] - prev_vp[3]) * u,
                    )
                else:
                    interp_vp = cur_vp
                cur_stage = _get_spotlight_for_beat(cur_pn, cur_bbox)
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

                # Gentle opening fade-in (0.35s) & closing fade-out (0.45s)
                fade = 1.0
                if t_sec < 0.35:
                    fade = min(fade, max(0.0, t_sec / 0.35))
                if (total_dur - t_sec) < 0.45:
                    fade = min(fade, max(0.0, (total_dur - t_sec) / 0.45))
                if fade < 0.995:
                    arr = np.asarray(frame_im, dtype=np.float32) * fade
                    faded_im = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="RGB")
                    frame_im.close()
                    frame_im = faded_im

                if not poster_saved and t_sec >= min(0.45, total_dur * 0.25):
                    frame_im.save(poster_path, format="JPEG", quality=86)
                    poster_saved = True

                try:
                    proc.stdin.write(frame_im.tobytes())
                except BrokenPipeError:
                    # ffmpeg may close pipe early if -shortest reached audio EOF or if encoding errored
                    break
            finally:
                frame_im.close()

        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr_out = proc.stderr.read() if proc.stderr is not None else b""
        rc = proc.wait(timeout=120)
        if rc != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 1024:
            detail = stderr_out.decode("utf-8", errors="replace").strip()
            raise MotionComicExportError(
                f"ffmpeg Motion Comic encode failed (exit {rc}): {detail[:400] or 'empty output'}"
            )

        os.replace(tmp_mp4, out_path)
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        raise
    finally:
        for base_st, dim_st in page_stage_cache.values():
            base_st.close()
            dim_st.close()
        for sp_im in spotlight_cache.values():
            try:
                sp_im.close()
            except Exception:
                pass

    size_bytes = out_path.stat().st_size
    return {
        "ok": True,
        "slug": project.slug,
        "video_path": out_rel,
        "video_url": f"/api/projects/{project.slug}/files/{out_rel}",
        "poster_path": poster_rel if poster_saved and poster_path.is_file() else None,
        "poster_url": (
            f"/api/projects/{project.slug}/files/{poster_rel}"
            if poster_saved and poster_path.is_file()
            else None
        ),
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
        "beat_count": int(audio_meta.get("beat_count") or len(timings)),
        "spoken_count": int(audio_meta.get("spoken_count") or 0),
        "sfx_count": int(audio_meta.get("sfx_count") or 0),
        "stereo": bool(audio_meta.get("stereo", stereo)),
        "reverb_amount": float(audio_meta.get("reverb_amount", reverb_amount)),
        "warnings": list(audio_meta.get("warnings") or []),
    }
