"""Zero-GPU Blueprint ImageEngineAdapter synthesizing 64px-aligned Koma-Wari test cards."""

from __future__ import annotations

import threading
import time
from typing import ClassVar

import numpy as np
from PIL import Image, ImageDraw

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
    extract_mask_luma,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.compositor.fonts import get_comic_font, get_title_font
from panelpress.models import EngineConfig


def _check_cancelled(
    req_event: threading.Event | None,
    local_event: threading.Event,
) -> None:
    if (req_event is not None and req_event.is_set()) or local_event.is_set():
        raise RuntimeError("Blueprint render cancelled")


def _synthesize_blueprint_image(
    width: int,
    height: int,
    panel_id: str,
    seed: int,
    chunks: tuple[str, str, str, str] | list[str],
    crop_center: tuple[float, float] | list[float] | None = None,
    *,
    is_inpaint: bool = False,
) -> Image.Image:
    """Synthesize a 64px-aligned Blueprint test card with focal reticle and HUD."""
    if width < 64 or height < 64 or width % 64 != 0 or height % 64 != 0:
        raise ValueError(
            f"Blueprint dimensions {(width, height)} must be >= 64 and 64px aligned"
        )
    bg_color = "#161d31" if is_inpaint else "#121624"
    grid_color = "#232e4d" if is_inpaint else "#1c2236"
    diag_color = "#2e3c63" if is_inpaint else "#232c47"

    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)

    for x in range(0, width, 64):
        draw.line([(x, 0), (x, height)], fill=grid_color, width=1)
    for y in range(0, height, 64):
        draw.line([(0, y), (width, y)], fill=grid_color, width=1)

    draw.line([(0, 0), (width, height)], fill=diag_color, width=2)
    draw.line([(width, 0), (0, height)], fill=diag_color, width=2)

    cc = crop_center if (crop_center and len(crop_center) == 2) else (0.5, 0.35)
    fx = int(float(cc[0]) * width)
    fy = int(float(cc[1]) * height)
    for r, col in [(140, "#1d2842"), (96, "#00cec9"), (48, "#e84393"), (12, "#fd79a8")]:
        draw.ellipse([fx - r, fy - r, fx + r, fy + r], outline=col, width=3)
    draw.line([(fx - 170, fy), (fx + 170, fy)], fill="#00cec9", width=2)
    draw.line([(fx, fy - 170), (fx, fy + 170)], fill="#00cec9", width=2)

    if width >= 512 and height >= 512:
        cx0 = max(0, min(width - 512, fx - 256))
        cy0 = max(0, min(height - 512, fy - 256))
        draw.rectangle([cx0, cy0, cx0 + 512, cy0 + 512], outline="#ffa502", width=2)

    is_cover_splash = (width, height) == (896, 1280)
    mode_tag = "INPAINT • " if is_inpaint else ""
    if width < 192 or height < 192:
        micro_font = get_comic_font(10, bold=True)
        box_x0, box_y0 = 6, 6
        box_x1, box_y1 = max(box_x0, width - 6), max(box_y0, min(height - 6, 36))
        draw.rectangle(
            [box_x0, box_y0, box_x1, box_y1],
            fill="#090b10",
            outline="#2a3045",
            width=1,
        )
        draw.text(
            (10, 10),
            f"{mode_tag}{panel_id.upper()} {width}x{height}",
            font=micro_font,
            fill="#00cec9",
        )
        return img

    title_font = get_title_font(26)
    meta_font = get_comic_font(14, bold=True)
    top_y = 252 if is_cover_splash else 16
    draw.rectangle([16, top_y, width - 16, top_y + 82], fill="#090b10", outline="#2a3045", width=2)
    draw.text(
        (28, top_y + 8),
        f"{mode_tag}SLOT {panel_id.upper()}  •  {width}×{height} (64PX ALIGNED)",
        font=title_font,
        fill="#00cec9",
    )
    draw.text(
        (28, top_y + 46),
        f"SEED: {seed}  •  AUDIT FOCAL: ({float(cc[0]):.2f}, {float(cc[1]):.2f})",
        font=meta_font,
        fill="#fd79a8",
    )

    y_cursor = (height - 304) if is_cover_splash else (height - 150)
    bot_box_y0 = max(top_y + 92, y_cursor - 10)
    bot_box_y1 = (y_cursor + 124) if is_cover_splash else (height - 16)
    if width - 16 >= 16 and bot_box_y1 >= bot_box_y0:
        draw.rectangle(
            [16, bot_box_y0, width - 16, bot_box_y1],
            fill="#090b10",
            outline="#2a3045",
            width=2,
        )
        for idx, ch in enumerate(list(chunks or [])[:4], start=1):
            snippet = (ch or "").strip().replace("\n", " ")[:68]
            draw.text(
                (28, max(top_y + 98, y_cursor + (idx - 1) * 28)),
                f"C{idx}: {snippet}",
                font=meta_font,
                fill="#dfe6e9",
            )

    return img


class BlueprintAdapter:
    """Built-in deterministic CPU Blueprint ImageEngineAdapter."""

    adapter_type: ClassVar[str] = "blueprint"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_cancels: dict[tuple[str, str], threading.Event] = {}

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online" if engine.enabled else "offline",
            online=bool(engine.enabled),
            protocol="local",
            active_model=engine.default_model or "blueprint-grid-v1",
            models=["blueprint-grid-v1"],
            samplers=["deterministic"],
            details={"zero_gpu": True, "full_adapter": True},
        )

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.monotonic()
        key = (engine.id, req.job_id)
        local_cancel = threading.Event()
        with self._lock:
            self._active_cancels[key] = local_cancel

        img: Image.Image | None = None
        try:
            _check_cancelled(req.cancel_event, local_cancel)
            if emit_event is not None:
                emit_event(
                    "render.signpost",
                    {
                        "job_id": req.job_id,
                        "slot_id": req.slot_id,
                        "panel_id": req.panel_id,
                        "step": 1,
                        "total_steps": 1,
                        "stage": "Synthesizing Blueprint card",
                    },
                )
            img = _synthesize_blueprint_image(
                width=req.width,
                height=req.height,
                panel_id=req.panel_id,
                seed=req.seed,
                chunks=req.chunks,
                crop_center=req.crop_center,
                is_inpaint=False,
            )
            _check_cancelled(req.cancel_event, local_cancel)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(req.out_path, "PNG")
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or engine.default_model or "blueprint-grid-v1",
                sampler=req.sampler or "deterministic",
                steps=req.steps,
                cfg_scale=req.cfg_scale,
                is_inpaint=False,
                elapsed_sec=round(time.monotonic() - t0, 4),
                metadata={"zero_gpu": True, "adapter": "blueprint"},
            )
        finally:
            if img is not None:
                img.close()
            with self._lock:
                self._active_cancels.pop(key, None)

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.monotonic()
        key = (engine.id, req.job_id)
        local_cancel = threading.Event()
        with self._lock:
            self._active_cancels[key] = local_cancel

        init_rgb: Image.Image | None = None
        mask_l: Image.Image | None = None
        refined_rgb: Image.Image | None = None
        composited: Image.Image | None = None
        try:
            _check_cancelled(req.cancel_event, local_cancel)
            if not req.init_image_path.is_file():
                raise FileNotFoundError(f"Init image not found: {req.init_image_path}")

            with Image.open(req.init_image_path) as init_raw:
                iw, ih = init_raw.size
                if iw < 64 or ih < 64 or iw % 64 != 0 or ih % 64 != 0:
                    raise ValueError(
                        f"Init image dimensions {(iw, ih)} must be >= 64 and divisible by 64"
                    )
                init_rgb = init_raw.convert("RGB")
                if init_rgb.size != (req.width, req.height):
                    resized_init = init_rgb.resize((req.width, req.height), Image.Resampling.LANCZOS)
                    init_rgb.close()
                    init_rgb = resized_init

            if req.is_masked:
                if req.mask_path is None or not req.mask_path.is_file():
                    raise ValueError("mask_path is required and must exist when is_masked=True")
                with Image.open(req.mask_path) as mask_img:
                    mw, mh = mask_img.size
                    if mw < 64 or mh < 64 or mw % 64 != 0 or mh % 64 != 0:
                        raise ValueError(
                            f"Mask dimensions {(mw, mh)} must be >= 64 and divisible by 64"
                        )
                    mask_l = extract_mask_luma(mask_img)

                mask_arr = np.asarray(mask_l, dtype=np.uint8)
                active_pixels = int((mask_arr > 127).sum())
                if active_pixels < 100:
                    raise ValueError(
                        f"Mask must contain at least 100 active pixels, got {active_pixels}"
                    )
                if mask_l.size != (req.width, req.height):
                    resized_mask = mask_l.resize((req.width, req.height), Image.Resampling.BILINEAR)
                    mask_l.close()
                    mask_l = resized_mask

            if emit_event is not None:
                emit_event(
                    "render.signpost",
                    {
                        "job_id": req.job_id,
                        "slot_id": req.slot_id,
                        "panel_id": req.panel_id,
                        "step": 1,
                        "total_steps": 1,
                        "stage": "Synthesizing Blueprint inpaint pass",
                    },
                )

            refined_rgb = _synthesize_blueprint_image(
                width=req.width,
                height=req.height,
                panel_id=req.panel_id,
                seed=req.seed,
                chunks=req.chunks,
                crop_center=req.crop_center,
                is_inpaint=True,
            )
            _check_cancelled(req.cancel_event, local_cancel)

            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            if req.is_masked and mask_l is not None:
                composited = Image.composite(refined_rgb, init_rgb, mask_l)
                composited.save(req.out_path, "PNG")
            else:
                refined_rgb.save(req.out_path, "PNG")

            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or engine.default_model or "blueprint-grid-v1",
                sampler=req.sampler or "deterministic",
                steps=req.steps,
                cfg_scale=req.cfg_scale,
                is_inpaint=True,
                elapsed_sec=round(time.monotonic() - t0, 4),
                metadata={
                    "zero_gpu": True,
                    "adapter": "blueprint",
                    "is_masked": req.is_masked,
                },
            )
        finally:
            if composited is not None:
                composited.close()
            if refined_rgb is not None:
                refined_rgb.close()
            if mask_l is not None:
                mask_l.close()
            if init_rgb is not None:
                init_rgb.close()
            with self._lock:
                self._active_cancels.pop(key, None)

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        with self._lock:
            cancelled = 0
            for (eid, jid), ev in list(self._active_cancels.items()):
                if eid == engine_id and (job_id is None or jid == job_id):
                    ev.set()
                    cancelled += 1
            return cancelled


def register_blueprint_adapter(registry: EngineRegistry) -> BlueprintAdapter:
    """Idempotently upgrade the registry's `blueprint` adapter to the full BlueprintAdapter."""
    existing = registry.get_image_adapter("blueprint")
    if isinstance(existing, BlueprintAdapter):
        return existing
    adapter = BlueprintAdapter()
    registry.register_image_adapter("blueprint", adapter)
    return adapter
