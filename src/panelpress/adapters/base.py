"""Locked adapter protocols and transfer models for Image & Writer engines."""

from __future__ import annotations

import gc
import importlib
import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from panelpress.models import (
    UNIVERSAL_NEGATIVE,
    AdapterType,
    EngineConfig,
    EngineStatus,
    HeadroomEvaluation,
    PanelType,
    _validate_64px_dim,
    _validate_norm_point,
    utc_now_iso,
)

EventEmitter = Callable[[str, dict[str, Any]], None]


def extract_mask_luma(im: Image.Image) -> Image.Image:
    """
    Extract an 8-bit 'L' mask image from a PIL Image.
    - Converts palette ('P'/'PA') or transparency-keyed images to 'RGBA' first.
    - Uses the alpha channel when it has spatial variance (`lo < hi`) or is
      completely transparent everywhere (`hi == 0`, i.e. empty mask).
    - Falls back to luminance 'L' when no alpha channel exists or alpha is
      uniformly non-zero (`0 < lo == hi`, e.g. 200 or 255).
    """
    work: Image.Image = im
    owns_work = False
    if im.mode in ("P", "PA") or "transparency" in im.info:
        work = im.convert("RGBA")
        owns_work = True
    try:
        if "A" in work.getbands():
            alpha = work.getchannel("A")
            lo, hi = alpha.getextrema()
            if lo < hi or hi == 0:
                return alpha
            alpha.close()
        return work.convert("L")
    finally:
        if owns_work:
            work.close()


class EngineProbeResult(BaseModel):
    engine_id: str
    adapter: AdapterType
    status: EngineStatus = "unknown"
    online: bool = False
    url: str | None = None
    protocol: str | None = None
    active_model: str | None = None
    models: list[str] = Field(default_factory=list)
    vlm_models: list[str] = Field(default_factory=list)
    loaded_models: list[str] = Field(default_factory=list)
    inventory: dict[str, Any] = Field(default_factory=dict)
    samplers: list[str] = Field(default_factory=list)
    headroom: HeadroomEvaluation | None = None
    npu_used: int | None = None
    npu_cap: int | None = None
    npu_headroom: int | None = None
    shared_secret_missing: bool = False
    secret_env: str | None = None
    secret_configured: bool | None = None
    wedged: bool = False
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    probed_at: str = Field(default_factory=utc_now_iso)


class AdapterRenderRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    job_id: str
    project_slug: str
    page_number: int = Field(ge=1)
    slot_id: str
    panel_id: str
    render_id: str
    out_path: Path
    width: int
    height: int
    chunks: tuple[str, str, str, str]
    prompt: str = ""
    negative_prompt: str = UNIVERSAL_NEGATIVE
    panel_type: PanelType = "character"
    shot_scale: str = "medium_shot"
    seed: int = 888201
    model: str | None = None
    model_explicit: bool = False
    sampler: str = "DPM++ 2M AYS"
    steps: int = Field(default=24, ge=1, le=150)
    cfg_scale: float = Field(default=5.5, ge=0.0, le=30.0)
    clip_skip: int = Field(default=2, ge=1, le=12)
    shift: float = Field(default=1.0, ge=0.1, le=20.0)
    hires_fix: bool = False
    upscaler: str | None = None
    loras: list[dict[str, Any]] = Field(default_factory=list)
    reference_images: list[Path] = Field(default_factory=list)
    reference_labels: list[str] = Field(default_factory=list)
    canonical_wardrobes: list[str] = Field(default_factory=list)
    crop_center: tuple[float, float] = (0.5, 0.35)
    priority: Literal["interactive", "background"] = "interactive"
    force_raw_knobs: bool = False
    explicit_knobs: set[str] = Field(default_factory=set)
    explicit_knobs_tracked: bool = False
    art_style: str | None = None
    sheet_layout: str | None = None
    raw_prompt_override: bool = False
    pose_image_path: Path | None = None
    pose_controlnet_file: str | None = None
    pose_preset: str | None = None
    cancel_event: threading.Event | None = None

    @field_validator("width", "height")
    @classmethod
    def _check_dims(cls, v: int) -> int:
        return _validate_64px_dim(v)

    @field_validator("chunks", mode="before")
    @classmethod
    def _check_chunks(cls, v: Any) -> tuple[str, str, str, str]:
        if isinstance(v, list):
            v = tuple(v)
        if not isinstance(v, tuple) or len(v) != 4:
            raise ValueError("chunks must be a 4-element tuple")
        return (str(v[0] or ""), str(v[1] or ""), str(v[2] or ""), str(v[3] or ""))

    @field_validator("crop_center")
    @classmethod
    def _check_crop_center(cls, v: Any) -> tuple[float, float]:
        return _validate_norm_point(v)


class AdapterInpaintRequest(AdapterRenderRequest):
    init_image_path: Path
    mask_path: Path | None = None
    strength: float = Field(default=0.42, gt=0.0, le=1.0)
    is_masked: bool = True
    auto_align: bool = False


class AdapterRenderResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    render_id: str
    image_path: Path
    width: int
    height: int
    seed: int
    engine_id: str
    model: str = ""
    sampler: str = "DPM++ 2M AYS"
    steps: int = 24
    cfg_scale: float = 5.5
    is_inpaint: bool = False
    elapsed_sec: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("width", "height")
    @classmethod
    def _check_dims(cls, v: int) -> int:
        return _validate_64px_dim(v)


@runtime_checkable
class ImageEngineAdapter(Protocol):
    adapter_type: ClassVar[str]

    def probe(self, engine: EngineConfig) -> EngineProbeResult: ...

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult: ...

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult: ...

    def cancel(self, engine_id: str, job_id: str | None = None) -> int: ...


@runtime_checkable
class WriterEngineAdapter(Protocol):
    adapter_type: ClassVar[str]

    def probe(self, engine: EngineConfig) -> EngineProbeResult: ...

    def chat(
        self,
        engine: EngineConfig,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        images: Sequence[str | bytes | Path] | None = None,
        temperature: float = 0.4,
        max_tokens: int = 2048,
        priority: Literal["interactive", "background"] = "interactive",
        **kwargs: Any,
    ) -> dict[str, Any]: ...


@runtime_checkable
class TTSEngineAdapter(Protocol):
    adapter_type: ClassVar[str]

    def probe(self, engine: EngineConfig) -> EngineProbeResult: ...

    def synthesize_speech(
        self,
        engine: EngineConfig,
        text: str,
        *,
        model: str = "kokoro-82m",
        instruct: str = "",
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "wav",
    ) -> dict[str, Any]: ...


def resolve_max_cached_models(
    default_max: int,
    engine: EngineConfig | None = None,
    *,
    env_var: str,
) -> int:
    """Resolve bounded LRU model residency limit from engine.extra, env, or default."""
    extra_val = (engine.extra or {}).get("max_cached_models") if engine and engine.extra else None
    raw = extra_val if extra_val is not None else os.environ.get(env_var)
    if raw is not None and not isinstance(raw, bool):
        try:
            return max(1, int(str(raw).strip()))
        except (TypeError, ValueError):
            pass
    return max(1, int(default_max))


def release_accelerator_cache() -> None:
    """Best-effort host GC and Apple Silicon MLX / MPS / CUDA memory cache reclamation."""
    gc.collect()
    try:
        mx = importlib.import_module("mlx.core")
        if callable(getattr(mx, "clear_cache", None)):
            mx.clear_cache()
        metal = getattr(mx, "metal", None)
        if metal is not None and callable(getattr(metal, "clear_cache", None)):
            metal.clear_cache()
    except Exception:
        pass
    try:
        torch = importlib.import_module("torch")
        mps = getattr(torch, "mps", None)
        if mps is not None and callable(getattr(mps, "empty_cache", None)):
            mps.empty_cache()
        cuda = getattr(torch, "cuda", None)
        if (
            cuda is not None
            and callable(getattr(cuda, "is_available", None))
            and cuda.is_available()
            and callable(getattr(cuda, "empty_cache", None))
        ):
            cuda.empty_cache()
    except Exception:
        pass
