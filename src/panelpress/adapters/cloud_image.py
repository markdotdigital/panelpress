"""Shared primitives for BYO-Cloud multi-reference image adapters (`fal_ai`, `gemini_image`, `openai_image`)."""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from panelpress.adapters.base import extract_mask_luma
from panelpress.model_registry import get_model_registry
from panelpress.models import EngineConfig


class MaskValidationError(ValueError):
    """Raised when an inpaint mask fails Directive 5 validation (maps to HTTP 422)."""


class RenderCancelledError(RuntimeError):
    """Raised when an active cloud render/inpaint is cancelled or revoked mid-flight (maps to HTTP 409)."""

    def __init__(self, message: str = "Render cancelled") -> None:
        super().__init__(message or "Render cancelled")


class CloudHttpStatusError(RuntimeError):
    """HTTP status failure from a cloud image API with redacted URL and body details."""

    def __init__(self, code: int, detail: str = "", *, url: str = "") -> None:
        self.code = int(code)
        self.detail = str(detail or "").strip()
        self.url = str(url or "").strip()
        msg = f"HTTP {self.code}"
        if self.detail:
            msg = f"{msg}: {self.detail[:260]}"
        super().__init__(msg)


@dataclass
class CloudHttpResponse:
    """Normalized HTTP response returned by `CloudHttpTransport` or `urllib.request.urlopen`."""

    status: int = 200
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)


CloudHttpTransport = Callable[[urllib.request.Request, float], CloudHttpResponse]

_ADAPTER_MAX_REFS_CEILING: dict[str, int] = {
    "gemini_image": 14,
    "fal_ai": 10,
    "openai_image": 16,
    "runpod_serverless": 4,
}

_ADAPTER_DEFAULT_SECRET_ENVS: dict[str, tuple[str, ...]] = {
    "fal_ai": ("FAL_KEY",),
    "gemini_image": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "gemini_tts": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "runpod_serverless": ("RUNPOD_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
}

_PROVIDER_MODEL_ALIASES: dict[str, dict[str, str]] = {
    "fal_ai": {
        "cloud_flux_kontext": "fal-ai/flux-pro/kontext",
        "cloud_flux_2": "fal-ai/flux-2-pro",
        "flux-kontext-pro": "fal-ai/flux-pro/kontext",
        "flux-kontext-max": "fal-ai/flux-pro/kontext/max",
        "flux-kontext-multi": "fal-ai/flux-pro/kontext/multi",
        "flux-2": "fal-ai/flux-2",
        "flux-2-pro": "fal-ai/flux-2-pro",
        "flux-2-max": "fal-ai/flux-2-max",
        "flux-2-flex": "fal-ai/flux-2-flex",
        "black-forest-labs/flux.2-pro": "fal-ai/flux-2-pro",
        "black-forest-labs/flux.2-flex": "fal-ai/flux-2-flex",
        "flux.2-pro": "fal-ai/flux-2-pro",
        "flux.2-flex": "fal-ai/flux-2-flex",
    },
    "gemini_image": {
        "cloud_gemini_image": "gemini-2.5-flash-image",
        "nano-banana": "gemini-2.5-flash-image",
        "nano-banana-pro": "gemini-3-pro-image-preview",
        "nano-banana-2": "gemini-3.1-flash-image-preview",
        "google/gemini-2.5-flash-image": "gemini-2.5-flash-image",
        "google/gemini-2.5-flash-image-preview": "gemini-2.5-flash-image-preview",
        "google/gemini-3-pro-image-preview": "gemini-3-pro-image-preview",
        "google/gemini-3.1-flash-image-preview": "gemini-3.1-flash-image-preview",
    },
    "openai_image": {
        "cloud_gpt_image": "gpt-image-1",
        "cloud_flux_kontext": "flux-kontext-pro",
        "cloud_flux_2": "flux-2-pro",
        "cloud_gemini_image": "google/gemini-2.5-flash-image",
        "lumina_image_2_0": "Alpha-VLLM/Lumina-Image-2.0",
        "lumina-image-2.0": "Alpha-VLLM/Lumina-Image-2.0",
        "chroma_1_hd": "lodestones/Chroma1-HD",
        "chroma1-hd": "lodestones/Chroma1-HD",
        "animagine_xl_4_0": "cagliostrolab/animagine-xl-4.0",
        "playground_v2_5": "playgroundai/playground-v2.5-1024px-aesthetic",
        "pixart_sigma_1024": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "sd_3_5_medium": "stabilityai/stable-diffusion-3.5-medium",
        "flux_1_schnell": "black-forest-labs/FLUX.1-schnell",
    },
}

_QUERY_KEY_RE = re.compile(r"([?&](?:key|api_key|token|secret)=)[^&\s\"']+", re.IGNORECASE)
_HEADER_AUTH_RE = re.compile(
    r"((?:authorization|x-goog-api-key|x-api-key)\s*[:=]\s*(?:bearer\s+|key\s+)?)[^\s,;\"']+",
    re.IGNORECASE,
)


def is_native_openai_endpoint(endpoint: str | None) -> bool:
    """Return True if `endpoint` targets OpenAI's official HTTPS host or is omitted (defaults to OpenAI)."""
    raw = str(endpoint or "").strip()
    if not raw:
        return True
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").lower()
    return parsed.scheme.lower() == "https" and host == "api.openai.com"


def resolve_secret_env(
    engine: EngineConfig,
    default_envs: Sequence[str] = (),
) -> tuple[str | None, str | None, bool]:
    """
    Resolve `(env_name, secret_value_or_none, secret_configured)` without logging secrets.
    Precedence: `engine.api_key_env` -> `engine.secret_env` -> `default_envs` in order.
    If an inline raw API key was mistakenly placed in `api_key_env`/`secret_env`, treat it
    as configured under the canonical env name and NEVER return the raw key as `env_name`.
    """
    from panelpress.config import canonical_secret_env_name, looks_like_raw_api_key

    explicit = (engine.api_key_env or "").strip() or (engine.secret_env or "").strip()
    if explicit and looks_like_raw_api_key(explicit):
        canon = (
            str(default_envs[0]).strip()
            if default_envs
            else canonical_secret_env_name(engine.adapter, engine.id)
        )
        return canon, explicit, True
    candidates = [explicit] if explicit else [str(c).strip() for c in default_envs if str(c or "").strip()]
    if not candidates:
        return None, None, False
    for name in candidates:
        val = (os.environ.get(name) or "").strip()
        if val:
            return name, val, True
    return candidates[0], None, False


def resolve_engine_secret_status(engine: EngineConfig) -> tuple[str | None, bool | None]:
    """
    Return `(secret_env, secret_configured)` for API/UI readiness reporting without returning secrets.
    Local unauthenticated adapters without `api_key_env`/`secret_env` return `(None, None)`.
    """
    explicit = (engine.api_key_env or "").strip() or (engine.secret_env or "").strip()
    if explicit:
        env_name, _val, configured = resolve_secret_env(engine, ())
        return env_name, configured

    adapter = str(engine.adapter or "").strip().lower()
    if adapter == "openai_image":
        if is_native_openai_endpoint(engine.endpoint):
            env_name, _val, configured = resolve_secret_env(engine, ("OPENAI_API_KEY",))
            return env_name, configured
        return None, None

    defaults = _ADAPTER_DEFAULT_SECRET_ENVS.get(adapter)
    if defaults:
        env_name, _val, configured = resolve_secret_env(engine, defaults)
        return env_name, configured

    return None, None


def redact_secret(message: str, *secrets: str | None) -> str:
    """Scrub raw secrets, auth headers, and query-param keys from error strings and URLs."""
    text = str(message or "")
    if not text:
        return ""
    for sec in secrets:
        raw = str(sec or "").strip()
        if raw:
            text = text.replace(raw, "[REDACTED]")
            encoded = urllib.parse.quote(raw, safe="")
            if encoded and encoded != raw:
                text = text.replace(encoded, "[REDACTED]")
    text = _QUERY_KEY_RE.sub(r"\1[REDACTED]", text)
    text = _HEADER_AUTH_RE.sub(r"\1[REDACTED]", text)
    return text


def get_adapter_max_refs_ceiling(adapter: str, model: str | None = None) -> int:
    """Return conservative adapter-level multi-ref ceiling when ModelRegistry has no spec."""
    adp = str(adapter or "").strip().lower()
    model_low = str(model or "").strip().lower()
    if adp == "gemini_image":
        return 14
    if adp == "fal_ai":
        if "flux-2" in model_low or "flux.2" in model_low or "cloud_flux_2" in model_low:
            return 10
        if "kontext" in model_low:
            return 4
        if "flux-pro/v1.1" in model_low:
            return 1
        return 4
    if adp == "openai_image":
        if model_low.startswith("gpt-image-") or model_low == "cloud_gpt_image":
            return 16
        return 4
    return _ADAPTER_MAX_REFS_CEILING.get(adp, 4)


def resolve_effective_max_refs(
    model: str | None,
    *,
    adapter: str,
    explicit_max_refs: int = 0,
) -> int:
    """Resolve effective `max_refs` using explicit override, ModelRegistry, and adapter ceiling."""
    if explicit_max_refs > 0:
        return int(explicit_max_refs)
    adp = str(adapter or "").strip().lower()
    ceiling = get_adapter_max_refs_ceiling(adp, model)
    spec = get_model_registry().resolve(model, adapter=adp)
    if spec is not None and spec.max_refs > 0:
        if adp in _ADAPTER_MAX_REFS_CEILING:
            return min(int(spec.max_refs), ceiling)
        return int(spec.max_refs)
    return ceiling


def resolve_provider_model_id(
    raw_model: str | None,
    *,
    adapter: str,
    default_model: str,
) -> str:
    """Map Wave 1/2 registry IDs and aliases to concrete provider model slugs."""
    adp = str(adapter or "").strip().lower()
    candidate = str(raw_model or "").strip() or str(default_model or "").strip()
    if not candidate:
        return ""

    if adp == "gemini_image" and candidate.startswith("models/"):
        candidate = candidate[len("models/") :].strip()

    low = candidate.lower()
    alias_map = _PROVIDER_MODEL_ALIASES.get(adp, {})
    if low in alias_map:
        return alias_map[low]

    spec = get_model_registry().resolve(candidate, adapter=adp)
    if spec is not None and spec.provider_model_id and (
        low == spec.id.lower() or adp in spec.runtime_compatibility
    ):
        # Preserve custom provider slugs unless caller passed the internal registry id or generic alias
        if low == spec.id.lower() or low in {a.lower() for a in spec.aliases}:
            if adp == "openai_image" and candidate in {"flux-kontext-pro", "flux-kontext-max", "gpt-image-1", "gpt-image-1.5", "dall-e-3"}:
                return candidate
            if adp == "fal_ai" and candidate.startswith("fal-ai/"):
                return candidate.lstrip("/")
            if adp == "gemini_image" and candidate.startswith("gemini-"):
                return candidate
            mapped = spec.provider_model_id.strip()
            if adp == "fal_ai":
                return mapped.lstrip("/")
            if adp == "gemini_image":
                return mapped.removeprefix("models/")
            return mapped

    if adp == "fal_ai":
        return candidate.lstrip("/")
    return candidate


def prepare_reference_images(
    reference_images: Sequence[str | Path],
    max_refs: int = 0,
    *,
    model: str = "",
    adapter: str = "",
) -> list[Path]:
    """
    Filter to existing readable files, deduplicate by resolved path preserving caller priority order,
    and deterministically truncate to `effective_max_refs`.
    """
    effective_cap = resolve_effective_max_refs(
        model,
        adapter=adapter,
        explicit_max_refs=max_refs,
    )
    if effective_cap <= 0:
        return []

    out: list[Path] = []
    seen: set[Path] = set()
    for raw_ref in reference_images or ():
        if not raw_ref:
            continue
        p = Path(raw_ref)
        try:
            if not p.is_file():
                continue
            resolved = p.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(p)
        if len(out) >= effective_cap:
            break
    return out


@dataclass(frozen=True)
class ValidatedMask:
    """Validated Directive 5 mask payloads for masked cloud inpainting."""

    width: int
    height: int
    active_pixels: int
    luma_png_bytes: bytes
    openai_rgba_png_bytes: bytes

    @property
    def luma_data_uri(self) -> str:
        b64 = base64.b64encode(self.luma_png_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}"


def validate_and_load_inpaint_mask(
    mask_path: str | Path | None,
    init_image_path: str | Path,
    *,
    is_masked: bool = True,
    auto_align: bool = False,
) -> ValidatedMask | None:
    """
    Directive 5 fail-fast mask validation (`python -O`-safe — zero `assert` statements).
    Returns `None` immediately when `is_masked` is False (unmasked full-image img2img).
    """
    if not is_masked:
        return None

    if mask_path is None or not str(mask_path).strip():
        raise MaskValidationError("Directive 5 violation: mask_path is required when is_masked=True")

    m_path = Path(mask_path)
    if not m_path.is_file():
        raise MaskValidationError(f"Directive 5 violation: mask file not found: {m_path}")

    init_path = Path(init_image_path)
    if not init_path.is_file():
        raise MaskValidationError(f"Directive 5 violation: init_image_path not found: {init_path}")

    try:
        with Image.open(init_path) as init_im:
            init_im.load()
            init_w, init_h = init_im.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise MaskValidationError(f"Corrupt or unreadable init image {init_path}: {exc}") from exc

    target_width = max(64, (init_w // 64) * 64)
    target_height = max(64, (init_h // 64) * 64)

    mask_im: Image.Image | None = None
    try:
        try:
            with Image.open(m_path) as opened:
                opened.load()
                mask_im = opened.copy()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise MaskValidationError(f"Corrupt mask image {m_path}: {exc}") from exc

        w, h = mask_im.size
        if w < 64 or h < 64:
            raise MaskValidationError(
                f"Directive 5 violation: mask dimensions {w}x{h} must be >= 64x64"
            )

        if mask_im.mode in ("P", "PA") or "transparency" in mask_im.info:
            converted = mask_im.convert("RGBA")
            mask_im.close()
            mask_im = converted

        needs_resize = (w % 64 != 0 or h % 64 != 0) or (
            auto_align and (w, h) != (target_width, target_height)
        )
        if w % 64 != 0 or h % 64 != 0:
            if not auto_align:
                raise MaskValidationError(
                    f"Directive 5 violation: mask dimensions {w}x{h} must be divisible by 64"
                )
        if auto_align and needs_resize:
            resized = mask_im.resize((target_width, target_height), Image.Resampling.BILINEAR)
            mask_im.close()
            mask_im = resized
            w, h = mask_im.size

        mask_l = extract_mask_luma(mask_im)
        try:
            mask_arr = np.asarray(mask_l, dtype=np.uint8)
        finally:
            mask_l.close()

        active_mask = mask_arr > 127
        active_pixels = int(np.count_nonzero(active_mask))
        if active_pixels < 100:
            raise MaskValidationError(
                f"Fail-fast Directive 5: mask contains {active_pixels} active pixels (< 100 required)"
            )

        # White-on-black RGB PNG for fal.ai / Gemini editing
        luma_arr = np.where(active_mask, np.uint8(255), np.uint8(0))
        luma_rgb = Image.fromarray(np.stack([luma_arr, luma_arr, luma_arr], axis=-1), mode="RGB")
        luma_buf = io.BytesIO()
        try:
            luma_rgb.save(luma_buf, format="PNG")
        finally:
            luma_rgb.close()

        # OpenAI `/v1/images/edits`: alpha=0 (transparent) marks edited pixels; alpha=255 marks preserved pixels
        rgba_arr = np.zeros((h, w, 4), dtype=np.uint8)
        rgba_arr[..., 0] = 255
        rgba_arr[..., 1] = 255
        rgba_arr[..., 2] = 255
        rgba_arr[..., 3] = np.where(active_mask, np.uint8(0), np.uint8(255))
        rgba_im = Image.fromarray(rgba_arr, mode="RGBA")
        rgba_buf = io.BytesIO()
        try:
            rgba_im.save(rgba_buf, format="PNG")
        finally:
            rgba_im.close()

        return ValidatedMask(
            width=w,
            height=h,
            active_pixels=active_pixels,
            luma_png_bytes=luma_buf.getvalue(),
            openai_rgba_png_bytes=rgba_buf.getvalue(),
        )
    finally:
        if mask_im is not None:
            mask_im.close()


def encode_image_png_bytes(path: str | Path, max_dim: int = 1280) -> bytes:
    """Load an image file, convert to RGB, bound longest edge to `max_dim`, and encode as PNG bytes."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        try:
            w, h = rgb.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                resized = rgb.resize(
                    (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
                rgb.close()
                rgb = resized
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            rgb.close()


def encode_image_data_uri(path: str | Path, max_dim: int = 1280) -> str:
    """Encode an image path as a bounded RGB PNG base64 data URI."""
    png_bytes = encode_image_png_bytes(path, max_dim=max_dim)
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def decode_image_data_uri(value: str) -> bytes:
    """Decode a `data:image/...;base64,...` URI or raw base64 string into bytes."""
    raw = str(value or "").strip()
    if not raw:
        raise RuntimeError("Empty base64 image payload")
    if raw.startswith("data:"):
        if "base64," not in raw:
            raise RuntimeError("Image data URI is missing base64 marker")
        raw = raw.split("base64,", 1)[1].strip()
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError(f"Invalid base64 image payload: {exc}") from exc
    if not decoded:
        raise RuntimeError("Decoded image payload is empty")
    return decoded


def save_cloud_image_bytes(
    raw: bytes,
    out_path: str | Path,
    width: int,
    height: int,
    *,
    crop_center: tuple[float, float] = (0.5, 0.35),
) -> Path:
    """
    Validate non-empty image bytes, fit to `(width, height)` preserving aspect ratio via LANCZOS,
    and write atomically to `out_path`.
    """
    if not raw:
        raise RuntimeError("Image API returned empty image payload")
    target_w = max(64, int(width))
    target_h = max(64, int(height))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            try:
                if rgb.size != (target_w, target_h):
                    fitted = ImageOps.fit(
                        rgb,
                        (target_w, target_h),
                        method=Image.Resampling.LANCZOS,
                        centering=crop_center,
                    )
                    rgb.close()
                    rgb = fitted
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{dest.stem}_",
                    suffix=".png.tmp",
                    dir=str(dest.parent),
                )
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    rgb.save(tmp_path, format="PNG")
                    os.replace(tmp_path, dest)
                    tmp_path = None
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
            finally:
                rgb.close()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to decode or save cloud image: {exc}") from exc
    return dest


def composite_masked_inpaint_bytes(
    *,
    init_image_path: str | Path,
    edited_raw: bytes,
    mask_luma_png_bytes: bytes,
    out_path: str | Path,
    width: int,
    height: int,
    crop_center: tuple[float, float] = (0.5, 0.35),
    feather_radius: float = 4.0,
) -> Path:
    """
    Composite an edited cloud output over `init_image_path` strictly inside the validated binary mask,
    preserving unmasked pixels verbatim while applying an inward seam feather inside the active mask.
    """
    if not edited_raw:
        raise RuntimeError("Image API returned empty image payload")
    target_w = max(64, int(width))
    target_h = max(64, int(height))

    with Image.open(init_image_path) as init_im:
        init_rgb = ImageOps.fit(
            init_im.convert("RGB"),
            (target_w, target_h),
            method=Image.Resampling.LANCZOS,
            centering=crop_center,
        )
    with Image.open(io.BytesIO(edited_raw)) as ed_im:
        ed_rgb = ImageOps.fit(
            ed_im.convert("RGB"),
            (target_w, target_h),
            method=Image.Resampling.LANCZOS,
            centering=crop_center,
        )
    with Image.open(io.BytesIO(mask_luma_png_bytes)) as m_im:
        m_luma = m_im.convert("L")
        if m_luma.size != (target_w, target_h):
            m_luma = m_luma.resize((target_w, target_h), Image.Resampling.NEAREST)

    try:
        active = np.asarray(m_luma, dtype=np.uint8) > 127
        if feather_radius > 0:
            blurred = m_luma.filter(ImageFilter.GaussianBlur(radius=float(feather_radius)))
            blend_arr = np.where(active, np.asarray(blurred, dtype=np.uint8), np.uint8(0))
            alpha_im = Image.fromarray(blend_arr, mode="L")
        else:
            alpha_im = Image.fromarray(np.where(active, np.uint8(255), np.uint8(0)), mode="L")
        blended = Image.composite(ed_rgb, init_rgb, alpha_im)
        buf = io.BytesIO()
        blended.save(buf, format="PNG")
        return save_cloud_image_bytes(
            buf.getvalue(),
            out_path,
            target_w,
            target_h,
            crop_center=crop_center,
        )
    finally:
        init_rgb.close()
        ed_rgb.close()
        m_luma.close()


@dataclass
class ActiveCloudJob:
    """Tracked in-flight cloud request/poll job supporting <50ms abort on cancel or revocation."""

    job_id: str
    engine_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    external_cancel_event: threading.Event | None = None
    cond: threading.Condition = field(default_factory=threading.Condition)
    closers: list[Callable[[], None]] = field(default_factory=list)

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set() or (
            self.external_cancel_event is not None and self.external_cancel_event.is_set()
        )

    def trigger_cancel(self) -> None:
        with self.cond:
            self.cancel_event.set()
            closers = list(self.closers)
            self.cond.notify_all()
        for closer in closers:
            try:
                closer()
            except Exception:
                pass


class CloudJobTracker:
    """Thread-safe registry of active cloud adapter jobs for instant `cancel(engine_id, job_id)`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ActiveCloudJob] = {}

    def start_job(
        self,
        *,
        engine_id: str,
        job_id: str,
        external_cancel_event: threading.Event | None = None,
    ) -> ActiveCloudJob:
        job = ActiveCloudJob(
            job_id=job_id,
            engine_id=engine_id,
            external_cancel_event=external_cancel_event,
        )
        with self._lock:
            self._jobs[job_id] = job
        return job

    def finish_job(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        with self._lock:
            targets = [
                job
                for job in self._jobs.values()
                if job.engine_id == engine_id and (job_id is None or job.job_id == job_id)
            ]
        count = 0
        for job in targets:
            if not job.cancel_event.is_set():
                count += 1
            job.trigger_cancel()
        return count


def cancellable_sleep(job: ActiveCloudJob, seconds: float) -> None:
    """Sleep up to `seconds` while waking in <=5ms on `adapter.cancel()` or `external_cancel_event`."""
    if job.is_cancelled():
        raise RenderCancelledError("Render cancelled")
    remaining = max(0.0, float(seconds))
    if remaining <= 0.0:
        return
    deadline = time.monotonic() + remaining
    with job.cond:
        while True:
            if job.is_cancelled():
                raise RenderCancelledError("Render cancelled")
            left = deadline - time.monotonic()
            if left <= 0.0:
                return
            job.cond.wait(timeout=min(0.005, left))


def cancellable_request(
    job: ActiveCloudJob,
    req: urllib.request.Request,
    *,
    timeout: float = 120.0,
    transport: CloudHttpTransport | None = None,
    secrets: Sequence[str | None] = (),
) -> bytes:
    """
    Execute an HTTP request in a daemon worker thread and abort in <50ms on cancellation.
    Dynamically resolves `urllib.request.urlopen` at call time when `transport is None`.
    """
    if job.is_cancelled():
        raise RenderCancelledError("Render cancelled")

    result_box: dict[str, Any] = {"done": False, "body": None, "error": None}
    local_closers: list[Callable[[], None]] = []

    def _close_resp(resp: Any) -> None:
        close_fn = getattr(resp, "close", None)
        if callable(close_fn):
            close_fn()

    def _worker() -> None:
        try:
            if transport is not None:
                resp = transport(req, timeout)
                body_bytes = bytes(resp.body)
                status_code = int(getattr(resp, "status", 200) or 200)
                if status_code >= 400:
                    detail = redact_secret(body_bytes.decode("utf-8", errors="replace"), *secrets)
                    raise CloudHttpStatusError(
                        status_code,
                        detail,
                        url=redact_secret(req.full_url, *secrets),
                    )
                result_box["body"] = body_bytes
            else:
                import urllib.request as _urllib_request

                opened = _urllib_request.urlopen(req, timeout=timeout)
                closer = lambda r=opened: _close_resp(r)  # noqa: E731
                with job.cond:
                    job.closers.append(closer)
                    local_closers.append(closer)
                if job.is_cancelled():
                    _close_resp(opened)
                    return
                with opened as resp:
                    status_code = int(getattr(resp, "status", 200) or 200)
                    raw_bytes = resp.read()
                    if status_code >= 400:
                        detail = redact_secret(
                            raw_bytes.decode("utf-8", errors="replace"), *secrets
                        )
                        raise CloudHttpStatusError(
                            status_code,
                            detail,
                            url=redact_secret(req.full_url, *secrets),
                        )
                    result_box["body"] = raw_bytes
        except urllib.error.HTTPError as http_err:
            try:
                detail_raw = http_err.read().decode("utf-8", errors="replace").strip()
            except Exception:
                detail_raw = ""
            try:
                http_err.close()
            except Exception:
                pass
            result_box["error"] = CloudHttpStatusError(
                http_err.code,
                redact_secret(detail_raw or str(http_err.reason or ""), *secrets),
                url=redact_secret(req.full_url, *secrets),
            )
        except Exception as exc:
            result_box["error"] = exc
        finally:
            with job.cond:
                for cl in local_closers:
                    try:
                        job.closers.remove(cl)
                    except ValueError:
                        pass
                result_box["done"] = True
                job.cond.notify_all()

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    with job.cond:
        while not result_box["done"]:
            if job.is_cancelled():
                closers = list(job.closers)
                job.cond.release()
                try:
                    for closer in closers:
                        try:
                            closer()
                        except Exception:
                            pass
                finally:
                    job.cond.acquire()
                raise RenderCancelledError("Render cancelled")
            job.cond.wait(timeout=0.005)

    if job.is_cancelled():
        raise RenderCancelledError("Render cancelled")

    err = result_box["error"]
    if err is not None:
        if isinstance(err, (CloudHttpStatusError, RenderCancelledError)):
            raise err
        raise RuntimeError(redact_secret(str(err), *secrets)) from err

    return bytes(result_box["body"] or b"")


def cancellable_json_request(
    job: ActiveCloudJob,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    timeout: float = 180.0,
    transport: CloudHttpTransport | None = None,
    secrets: Sequence[str | None] = (),
) -> dict[str, Any]:
    """Perform a cancellable JSON HTTP request and return the parsed JSON object."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    raw = cancellable_request(
        job,
        req,
        timeout=timeout,
        transport=transport,
        secrets=secrets,
    )
    text = raw.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid JSON response from {redact_secret(url, *secrets)}: {redact_secret(text[:160], *secrets)}"
        ) from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from {redact_secret(url, *secrets)}, got {type(parsed).__name__}"
        )
    return parsed


def download_image_bytes(
    job: ActiveCloudJob,
    url: str,
    *,
    engine_endpoint: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    transport: CloudHttpTransport | None = None,
    secrets: Sequence[str | None] = (),
) -> bytes:
    """
    Download an image URL with <50ms cancellation, stripping auth headers when targeting external CDNs.
    """
    target_url = str(url or "").strip()
    if not target_url:
        raise RuntimeError("Image download URL is empty")
    if target_url.startswith("data:"):
        return decode_image_data_uri(target_url)

    parsed_target = urllib.parse.urlparse(target_url)
    if parsed_target.scheme.lower() not in {"http", "https"} or not parsed_target.netloc:
        raise ValueError(
            f"Refusing to download image from non-HTTP(S) URL scheme: {parsed_target.scheme!r}"
        )
    origin_host = urllib.parse.urlparse(str(engine_endpoint or "")).netloc.lower()
    target_host = parsed_target.netloc.lower()
    dl_headers: dict[str, str] = {}
    if origin_host and target_host == origin_host and headers:
        dl_headers = {
            k: v
            for k, v in headers.items()
            if k.lower() not in {"content-type"}
        }
    req = urllib.request.Request(target_url, headers=dl_headers, method="GET")
    raw = cancellable_request(
        job,
        req,
        timeout=timeout,
        transport=transport,
        secrets=secrets,
    )
    if not raw:
        raise RuntimeError("Image download returned empty payload")
    return raw
