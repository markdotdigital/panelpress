"""Clean-room OpenAI-compatible Open-Model Diffusers HTTP Worker.

Exposes `/health`, `/v1/models`, and `/v1/images/generations` so PanelPress's
`openai_image` adapter can directly execute open-weights HuggingFace Diffusers
checkpoints (`Lumina-Image-2.0`, `Chroma1-HD`, `Playground v2.5`,
`Animagine XL 4.0`, `PixArt-Sigma`, `SD 3.5 Medium`, `FLUX.1-schnell`, etc.)
on ephemeral cloud GPUs (e.g., `/dev/shm` RAM-disk pods) or local workstations.

Design invariants:
- Zero hard dependency on `torch`/`diffusers` at import time (lazy-loaded on GPU hosts).
- Single-active-pipeline VRAM eviction before loading a different checkpoint.
- Can run either via `panelpress diffusers-worker` or standalone (`python diffusers_worker.py`).
- Strict clean-room hygiene: zero hardcoded hosts, IPs, or secrets.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import gc
import inspect
import io
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from fastapi import FastAPI, Header, HTTPException, status
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

try:
    from panelpress.adapters.base import extract_mask_luma
except ImportError:  # pragma: no cover - standalone pod fallback when panelpress isn't installed
    def extract_mask_luma(img: Image.Image) -> Image.Image:
        """Standalone Directive-5 luma/alpha mask extractor matching panelpress.adapters.base."""
        if img.mode in ("RGBA", "LA"):
            alpha = img.getchannel("A")
            arr_a = np.asarray(alpha, dtype=np.uint8)
            if int(arr_a.min()) < 250:
                return Image.fromarray(arr_a, mode="L")
        return img.convert("L")


DEFAULT_OPEN_DIFFUSERS_MODELS: tuple[str, ...] = (
    "Alpha-VLLM/Lumina-Image-2.0",
    "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
    "lodestones/Chroma1-HD",
    "playgroundai/playground-v2.5-1024px-aesthetic",
    "cagliostrolab/animagine-xl-4.0",
    "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
    "stabilityai/stable-diffusion-3.5-medium",
)

SUPPORTED_QUANTIZATIONS: frozenset[str] = frozenset({"none", "nf4", "int8"})

# Per-checkpoint calibrated inference defaults when caller omits steps/CFG.
_MODEL_INFERENCE_DEFAULTS: dict[str, dict[str, Any]] = {
    "lumina-image-2": {"steps": 30, "cfg": 4.0, "cfg_trunc": 0.25, "cfg_norm": True, "supports_neg": True},
    "sana1.5": {"steps": 20, "cfg": 4.5, "supports_neg": True},
    "sana_1600m": {"steps": 20, "cfg": 4.5, "supports_neg": True},
    "sana-sprint": {"steps": 2, "cfg": 4.5, "supports_neg": False},
    "chroma": {"steps": 26, "cfg": 4.5, "supports_neg": True},
    "playground-v2.5": {"steps": 28, "cfg": 3.0, "supports_neg": True},
    "animagine-xl-4": {"steps": 28, "cfg": 5.5, "supports_neg": True},
    "pixart-sigma": {"steps": 20, "cfg": 4.5, "supports_neg": True},
    "stable-diffusion-3.5": {"steps": 28, "cfg": 4.5, "supports_neg": True},
    "flux.1-schnell": {"steps": 4, "cfg": 0.0, "supports_neg": False},
}


def resolve_worker_model_defaults(model_id: str) -> dict[str, Any]:
    low = str(model_id or "").strip().lower()
    for token, cfg in _MODEL_INFERENCE_DEFAULTS.items():
        if token in low:
            return dict(cfg)
    return {"steps": 28, "cfg": 4.5, "supports_neg": True}


def parse_size_string(size: str | None, *, default: tuple[int, int] = (1024, 1024)) -> tuple[int, int]:
    """Parse `WIDTHxHEIGHT` into 64px-aligned bounded `(width, height)`."""
    raw = str(size or "").strip().lower()
    if not raw:
        return default
    sep = "x" if "x" in raw else ("*" if "*" in raw else "")
    if not sep:
        raise ValueError(f"Invalid size string {size!r}; expected WIDTHxHEIGHT")
    parts = raw.split(sep, 1)
    try:
        w = int(parts[0].strip())
        h = int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"Invalid size dimensions {size!r}") from exc
    if w < 64 or h < 64 or w > 2048 or h > 2048:
        raise ValueError(f"Dimensions {w}x{h} must be within [64, 2048]")
    # Align gently to multiples of 64 for latent-safe diffusion
    w_aligned = max(64, (w // 64) * 64)
    h_aligned = max(64, (h // 64) * 64)
    return (w_aligned, h_aligned)


_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,127})?$")


def validate_worker_model_id(
    model_id: str,
    *,
    allowed_models: Sequence[str] | None = None,
    strict_models: bool = False,
) -> str:
    """Validate HuggingFace model identifier and reject path traversal or local filesystem paths."""
    cleaned = str(model_id or "").strip()
    if not cleaned:
        raise ValueError("Model identifier must not be empty")
    if (
        cleaned.startswith(("/", "\\", "~", "."))
        or ".." in cleaned
        or "://" in cleaned
        or not _SAFE_MODEL_ID_RE.match(cleaned)
    ):
        raise ValueError(
            f"Invalid or unsafe model identifier {model_id!r}; expected a HuggingFace repo ID (org/model)"
        )
    if strict_models and allowed_models is not None and cleaned not in set(allowed_models):
        raise ValueError(
            f"Model {cleaned!r} is not in this worker's allowed model list"
        )
    return cleaned


def decode_data_uri_image(raw_uri: str, *, mode: str | None = "RGB") -> Image.Image:
    max_decode_bytes = 25 * 1024 * 1024
    raw = str(raw_uri or "").strip()
    if raw.startswith("data:"):
        if "base64," not in raw:
            raise ValueError("Invalid data URI: missing base64 marker")
        raw = raw.split("base64,", 1)[1].strip()
    if len(raw) > ((max_decode_bytes * 4) // 3) + 64:
        raise ValueError("Image payload exceeds maximum allowed size (25 MiB)")
    try:
        blob = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    if len(blob) > max_decode_bytes:
        raise ValueError("Image payload exceeds maximum allowed size (25 MiB)")
    try:
        with Image.open(io.BytesIO(blob)) as im:
            im.load()
            return im.convert(mode).copy() if mode is not None else im.copy()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or unreadable image payload: {exc}") from exc


def validate_worker_mask_image(mask_raw: Image.Image) -> Image.Image:
    """Directive 5 fail-fast mask validation (`python -O`-safe) returning validated binary L mask."""
    w, h = mask_raw.size
    if w < 64 or h < 64:
        raise ValueError(f"Directive 5 violation: mask dimensions {w}x{h} must be >= 64x64")
    working = mask_raw
    converted: Image.Image | None = None
    if mask_raw.mode in ("P", "PA") or "transparency" in mask_raw.info:
        converted = mask_raw.convert("RGBA")
        working = converted
    mask_l = extract_mask_luma(working)
    try:
        arr = np.asarray(mask_l, dtype=np.uint8)
        active_mask = arr > 127
        active_pixels = int(np.count_nonzero(active_mask))
        if active_pixels < 100:
            raise ValueError(
                f"Fail-fast Directive 5: mask contains {active_pixels} active pixels (< 100 required)"
            )
        bin_arr = np.where(active_mask, np.uint8(255), np.uint8(0))
        return Image.fromarray(bin_arr, mode="L")
    finally:
        mask_l.close()
        if converted is not None:
            converted.close()


class InsufficientStorageError(RuntimeError):
    """Raised when cache tmpfs/disk lacks minimum free headroom to download a checkpoint."""


@dataclass(frozen=True)
class WorkerGenerationRequest:
    model: str
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    seed: int | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    sampler: str | None = None
    strength: float = 0.75
    init_image: Image.Image | None = None
    mask_image: Image.Image | None = None


@dataclass(frozen=True)
class WorkerGenerationResult:
    png_bytes: bytes
    model: str
    width: int
    height: int
    seed: int
    elapsed_sec: float
    meta: dict[str, Any] = field(default_factory=dict)


class DiffusersWorkerBackend(Protocol):
    """Pluggable image-generation backend for `create_diffusers_worker_app`."""

    def list_models(self) -> list[str]: ...

    def status_snapshot(self) -> dict[str, Any]: ...

    def generate(self, req: WorkerGenerationRequest) -> WorkerGenerationResult: ...


class TorchDiffusersBackend:
    """Lazy-loading CUDA/MPS/CPU HuggingFace Diffusers backend with single-model VRAM swap."""

    def __init__(
        self,
        *,
        default_model: str = DEFAULT_OPEN_DIFFUSERS_MODELS[0],
        allowed_models: Sequence[str] | None = None,
        cache_dir: str | Path | None = None,
        device: str = "auto",
        dtype: str = "bf16",
        quantization: str = "none",
        cpu_offload: bool = False,
        evict_cache_on_swap: bool = False,
        min_cache_free_gb: float = 2.0,
    ) -> None:
        self._lock = threading.Lock()
        self._default_model = str(default_model).strip()
        models_clean: list[str] = []
        for m in list(allowed_models or DEFAULT_OPEN_DIFFUSERS_MODELS):
            ms = str(m or "").strip()
            if ms and ms not in models_clean:
                models_clean.append(ms)
        if self._default_model and self._default_model not in models_clean:
            models_clean.insert(0, self._default_model)
        self._allowed_models = models_clean
        self._cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self._device_pref = str(device or "auto").strip().lower()
        self._dtype_pref = str(dtype or "bf16").strip().lower()
        quant_norm = str(quantization or "none").strip().lower()
        if quant_norm not in SUPPORTED_QUANTIZATIONS:
            raise ValueError(
                f"Unsupported quantization mode {quantization!r}; expected one of {sorted(SUPPORTED_QUANTIZATIONS)}"
            )
        self._quantization = quant_norm
        self._cpu_offload = bool(cpu_offload)
        self._evict_cache_on_swap = bool(evict_cache_on_swap)
        self._min_cache_free_gb = max(0.0, float(min_cache_free_gb))
        self._loaded_model_id: str | None = None
        self._loaded_mode: str = "t2i"
        self._pipeline: Any = None
        self._pipeline_name: str = ""

        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(self._cache_dir)
            os.environ["HF_HUB_CACHE"] = str(self._cache_dir / "hub")
            os.environ["HF_XET_CACHE"] = str(self._cache_dir / "xet")
            os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
            if self._is_noexec_path(self._cache_dir):
                # Containers mount /dev/shm with noexec; prevent transformers/kernels
                # from attempting dlopen() on downloaded .so kernels in cache_dir.
                os.environ.setdefault("USE_HUB_KERNELS", "NO")

    @staticmethod
    def _is_noexec_path(path: Path) -> bool:
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        if resolved == "/dev/shm" or resolved.startswith("/dev/shm/"):
            return True
        mounts_file = Path("/proc/mounts")
        if mounts_file.is_file():
            best_mp = ""
            best_opts = ""
            try:
                for line in mounts_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) < 4:
                        continue
                    mp, opts = parts[1], parts[3]
                    if (
                        resolved == mp
                        or resolved.startswith(mp.rstrip("/") + "/")
                        or mp == "/"
                    ) and len(mp) > len(best_mp):
                        best_mp = mp
                        best_opts = opts
            except OSError:
                return False
            if "noexec" in best_opts.split(","):
                return True
        return False

    def list_models(self) -> list[str]:
        return list(self._allowed_models)

    def _hub_model_cache_dir(self, model_id: str) -> Path | None:
        if self._cache_dir is None:
            return None
        safe_key = f"models--{model_id.replace('/', '--')}"
        hub_root = (self._cache_dir / "hub").resolve()
        candidate = (hub_root / safe_key).resolve()
        try:
            if not candidate.is_relative_to(hub_root) or candidate == hub_root:
                return None
        except ValueError:
            return None
        return candidate

    def _evict_model_cache_locked(self, model_id: str | None) -> None:
        if not self._evict_cache_on_swap or not model_id:
            return
        cache_path = self._hub_model_cache_dir(model_id)
        if cache_path is not None and cache_path.is_dir():
            shutil.rmtree(cache_path, ignore_errors=True)
        if self._cache_dir is None:
            return
        # Prune unreferenced shared blobs (huggingface_hub >= 2.x / hf_xet stores
        # deduplicated weight files in sharded hub/blobs/<2hex>/<sha> and xet/
        # outside models--<org>--<repo>). Walk leaf files only so shard dirs
        # containing blobs referenced by other cached models stay intact.
        hub_root = (self._cache_dir / "hub").resolve()
        shared_blobs = hub_root / "blobs"
        if shared_blobs.is_dir():
            shared_blobs_resolved = shared_blobs.resolve()
            referenced: set[Path] = set()
            for model_dir in hub_root.glob("models--*"):
                if not model_dir.is_dir():
                    continue
                for entry in model_dir.rglob("*"):
                    try:
                        if entry.is_symlink():
                            referenced.add(entry.resolve())
                    except OSError:
                        continue
            for blob in list(shared_blobs.rglob("*")):
                try:
                    if not blob.is_file() or blob.name == ".huggingface-shared-blobs":
                        continue
                    resolved = blob.resolve()
                    if not resolved.is_relative_to(shared_blobs_resolved):
                        continue
                    if resolved in referenced:
                        continue
                    blob.unlink(missing_ok=True)
                except OSError:
                    continue
            # Clean up now-empty 2-hex shard subdirectories
            for subdir in sorted(
                (p for p in shared_blobs.rglob("*") if p.is_dir()),
                key=lambda p: len(p.parts),
                reverse=True,
            ):
                try:
                    if subdir.resolve().is_relative_to(shared_blobs_resolved):
                        subdir.rmdir()
                except OSError:
                    continue
        xet_dir = (self._cache_dir / "xet").resolve()
        if xet_dir.is_dir() and xet_dir.is_relative_to(self._cache_dir.resolve()):
            shutil.rmtree(xet_dir, ignore_errors=True)

    def _check_cache_headroom_locked(self, model_id: str) -> None:
        if self._cache_dir is None or self._min_cache_free_gb <= 0.0:
            return
        existing = self._hub_model_cache_dir(model_id)
        if existing is not None and existing.is_dir():
            return
        usage = shutil.disk_usage(self._cache_dir)
        free_gb = usage.free / float(1024**3)
        if free_gb < self._min_cache_free_gb:
            raise InsufficientStorageError(
                f"Cache directory {self._cache_dir} has only {free_gb:.2f} GiB free "
                f"(< {self._min_cache_free_gb:.2f} GiB minimum) to download {model_id!r}"
            )

    def status_snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "default_model": self._default_model,
            "loaded_model": self._loaded_model_id,
            "loaded_mode": self._loaded_mode if self._pipeline is not None else None,
            "pipeline": self._pipeline_name or None,
            "cache_dir": str(self._cache_dir) if self._cache_dir else None,
            "quantization": self._quantization,
            "cpu_offload": self._cpu_offload,
            "evict_cache_on_swap": self._evict_cache_on_swap,
        }
        if self._cache_dir is not None and self._cache_dir.exists():
            try:
                usage = shutil.disk_usage(self._cache_dir)
                snap["cache_free_gib"] = round(usage.free / float(1024**3), 2)
            except OSError:
                pass
        return snap

    def _evict_locked(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.to("cpu")
            except Exception:
                pass
            self._pipeline = None
            self._loaded_model_id = None
            self._pipeline_name = ""
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def _resolve_device_and_dtype(self, torch_mod: Any) -> tuple[str, Any]:
        if self._device_pref == "auto":
            if torch_mod.cuda.is_available():
                dev = "cuda"
            elif getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        else:
            dev = self._device_pref

        if dev == "cpu":
            dt = torch_mod.float32
        elif self._dtype_pref == "fp16":
            dt = torch_mod.float16
        elif self._dtype_pref == "fp32":
            dt = torch_mod.float32
        else:
            dt = torch_mod.bfloat16
        return dev, dt

    def _build_quantization_config(self, diffusers_mod: Any, torch_mod: Any, dev: str) -> Any:
        if self._quantization == "none" or dev != "cuda":
            return None
        pqc = getattr(diffusers_mod, "PipelineQuantizationConfig", None)
        if pqc is None:
            raise RuntimeError(
                f"Quantization mode {self._quantization!r} requires diffusers.PipelineQuantizationConfig"
            )
        if self._quantization == "nf4":
            return pqc(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch_mod.bfloat16,
                },
                components_to_quantize=["transformer", "unet", "text_encoder", "text_encoder_2"],
            )
        return pqc(
            quant_backend="bitsandbytes_8bit",
            quant_kwargs={"load_in_8bit": True},
            components_to_quantize=["transformer", "unet", "text_encoder", "text_encoder_2"],
        )

    @staticmethod
    def _move_unquantized_components_to_device(pipe: Any, dev: str) -> None:
        """Move non-quantized sub-modules (especially `vae`) to `dev` without calling `.to()` on bnb modules."""
        comp_map = getattr(pipe, "components", None)
        candidates: list[Any] = (
            list(comp_map.values())
            if isinstance(comp_map, dict)
            else [
                getattr(pipe, attr, None)
                for attr in ("vae", "text_encoder", "text_encoder_2", "text_encoder_3", "image_encoder")
            ]
        )
        for comp in candidates:
            if comp is None or not hasattr(comp, "to") or not hasattr(comp, "parameters"):
                continue
            if (
                getattr(comp, "is_loaded_in_4bit", False)
                or getattr(comp, "is_loaded_in_8bit", False)
                or getattr(comp, "hf_quantizer", None) is not None
                or getattr(comp, "quantization_method", None) is not None
            ):
                continue
            try:
                comp.to(dev)
            except ValueError:
                # bitsandbytes raises ValueError if .to() is attempted on a quantized module
                continue

    def _load_pipeline_locked(self, model_id: str, mode: str) -> tuple[Any, str, Any]:
        import diffusers
        import torch

        dev, dt = self._resolve_device_and_dtype(torch)
        if self._pipeline is not None and self._loaded_model_id == model_id and self._loaded_mode == mode:
            return self._pipeline, dev, torch

        # Fast in-memory pipeline mode conversion (t2i <-> inpaint/img2img) on the SAME checkpoint
        if self._pipeline is not None and self._loaded_model_id == model_id:
            target_auto = None
            if mode == "inpaint":
                target_auto = getattr(diffusers, "AutoPipelineForInpainting", None)
            elif mode == "img2img":
                target_auto = getattr(diffusers, "AutoPipelineForImage2Image", None)
            elif mode == "t2i":
                target_auto = getattr(diffusers, "AutoPipelineForText2Image", None)
            if target_auto is not None and hasattr(target_auto, "from_pipe"):
                try:
                    converted_pipe = target_auto.from_pipe(self._pipeline)
                    self._pipeline = converted_pipe
                    self._loaded_mode = mode
                    self._pipeline_name = type(converted_pipe).__name__
                    return converted_pipe, dev, torch
                except ValueError as exc:
                    # Architecture doesn't support this mode — fail fast WITHOUT evicting the warm pipeline.
                    raise ValueError(
                        f"Model {model_id!r} does not support {mode} mode via Diffusers AutoPipeline: {exc}"
                    ) from exc
                except Exception:
                    # Non-capability error: fall through to clean eviction + full from_pretrained
                    pass

        prev_model_id = self._loaded_model_id
        self._evict_locked()
        if prev_model_id and prev_model_id != model_id:
            self._evict_model_cache_locked(prev_model_id)
        was_cached_before = bool(
            (existing_cache := self._hub_model_cache_dir(model_id)) is not None
            and existing_cache.is_dir()
        )
        self._check_cache_headroom_locked(model_id)

        load_kwargs: dict[str, Any] = {"torch_dtype": dt}
        if self._cache_dir is not None:
            load_kwargs["cache_dir"] = str(self._cache_dir / "hub")
        q_cfg = self._build_quantization_config(diffusers, torch, dev)
        if q_cfg is not None:
            load_kwargs["quantization_config"] = q_cfg

        low = model_id.lower()
        pipe: Any = None
        try:
            if mode == "inpaint":
                auto_inpaint = getattr(diffusers, "AutoPipelineForInpainting", None)
                if auto_inpaint is None:
                    raise ValueError(
                        f"Installed diffusers package does not expose AutoPipelineForInpainting for {model_id!r}"
                    )
                try:
                    pipe = auto_inpaint.from_pretrained(model_id, **load_kwargs)
                except ValueError as exc:
                    raise ValueError(
                        f"Model {model_id!r} does not support inpaint mode via Diffusers AutoPipeline: {exc}"
                    ) from exc
            elif mode == "img2img":
                auto_i2i = getattr(diffusers, "AutoPipelineForImage2Image", None)
                if auto_i2i is None:
                    raise ValueError(
                        f"Installed diffusers package does not expose AutoPipelineForImage2Image for {model_id!r}"
                    )
                try:
                    pipe = auto_i2i.from_pretrained(model_id, **load_kwargs)
                except ValueError as exc:
                    raise ValueError(
                        f"Model {model_id!r} does not support img2img mode via Diffusers AutoPipeline: {exc}"
                    ) from exc

            if pipe is None:
                if "lumina-image-2" in low and hasattr(diffusers, "Lumina2Pipeline"):
                    pipe = diffusers.Lumina2Pipeline.from_pretrained(model_id, **load_kwargs)
                elif "sana" in low and "sprint" in low and hasattr(diffusers, "SanaSprintPipeline"):
                    pipe = diffusers.SanaSprintPipeline.from_pretrained(model_id, **load_kwargs)
                elif "sana" in low and hasattr(diffusers, "SanaPipeline"):
                    pipe = diffusers.SanaPipeline.from_pretrained(model_id, **load_kwargs)
                elif "chroma" in low and hasattr(diffusers, "ChromaPipeline"):
                    pipe = diffusers.ChromaPipeline.from_pretrained(model_id, **load_kwargs)
                elif "pixart-sigma" in low and hasattr(diffusers, "PixArtSigmaPipeline"):
                    pipe = diffusers.PixArtSigmaPipeline.from_pretrained(model_id, **load_kwargs)
                elif "stable-diffusion-3" in low and hasattr(diffusers, "StableDiffusion3Pipeline"):
                    pipe = diffusers.StableDiffusion3Pipeline.from_pretrained(model_id, **load_kwargs)
                else:
                    pipe = diffusers.DiffusionPipeline.from_pretrained(model_id, **load_kwargs)

            if self._cpu_offload and dev == "cuda" and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            elif q_cfg is None:
                pipe = pipe.to(dev)
            else:
                self._move_unquantized_components_to_device(pipe, dev)
        except Exception:
            if not was_cached_before:
                self._evict_model_cache_locked(model_id)
            raise
        if hasattr(pipe, "enable_attention_slicing") and dev == "cuda":
            try:
                pipe.enable_attention_slicing("auto")
            except Exception:
                pass
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            try:
                pipe.vae.enable_slicing()
            except Exception:
                pass

        self._pipeline = pipe
        self._loaded_model_id = model_id
        self._loaded_mode = mode
        self._pipeline_name = type(pipe).__name__
        return pipe, dev, torch

    def generate(self, req: WorkerGenerationRequest) -> WorkerGenerationResult:
        with self._lock:
            t0 = time.time()
            model_id = str(req.model or self._default_model).strip() or self._default_model
            mode = "t2i"
            if req.init_image is not None and req.mask_image is not None:
                mode = "inpaint"
            elif req.init_image is not None:
                mode = "img2img"

            pipe, dev, torch = self._load_pipeline_locked(model_id, mode)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()

            defaults = resolve_worker_model_defaults(model_id)
            steps = int(req.num_inference_steps or defaults["steps"])
            cfg = float(defaults["cfg"] if req.guidance_scale is None else req.guidance_scale)
            seed = int(req.seed) if req.seed is not None else int(time.time_ns() % (2**31 - 1))

            gen_device = dev if dev != "mps" else "cpu"
            generator = torch.Generator(device=gen_device).manual_seed(seed)

            sig_params = set(inspect.signature(pipe.__call__).parameters.keys())
            kwargs: dict[str, Any] = {
                "prompt": req.prompt,
                "num_inference_steps": max(1, min(100, steps)),
                "generator": generator,
            }
            if "guidance_scale" in sig_params:
                kwargs["guidance_scale"] = cfg
            if "width" in sig_params:
                kwargs["width"] = req.width
            if "height" in sig_params:
                kwargs["height"] = req.height
            if (
                req.negative_prompt
                and defaults.get("supports_neg", True)
                and "negative_prompt" in sig_params
            ):
                kwargs["negative_prompt"] = req.negative_prompt
            if "cfg_trunc_ratio" in sig_params and "cfg_trunc" in defaults:
                kwargs["cfg_trunc_ratio"] = defaults["cfg_trunc"]
            if "cfg_normalization" in sig_params and "cfg_norm" in defaults:
                kwargs["cfg_normalization"] = defaults["cfg_norm"]
            if mode in {"img2img", "inpaint"} and req.init_image is not None:
                init_fit = ImageOps.fit(req.init_image.convert("RGB"), (req.width, req.height))
                if "image" in sig_params:
                    kwargs["image"] = init_fit
                if "strength" in sig_params:
                    kwargs["strength"] = max(0.05, min(1.0, float(req.strength)))
                if mode == "inpaint" and req.mask_image is not None and "mask_image" in sig_params:
                    fitted_mask = ImageOps.fit(
                        req.mask_image.convert("L"),
                        (req.width, req.height),
                        method=Image.Resampling.NEAREST,
                    )
                    fitted_active = int(np.count_nonzero(np.asarray(fitted_mask, dtype=np.uint8) > 127))
                    if fitted_active < 100:
                        fitted_mask.close()
                        raise ValueError(
                            f"Fail-fast Directive 5: mask contains only {fitted_active} active pixels "
                            f"after fitting to {req.width}x{req.height} (< 100 required)"
                        )
                    kwargs["mask_image"] = fitted_mask

            with torch.inference_mode():
                result = pipe(**kwargs)

            images = getattr(result, "images", None)
            if not images:
                raise RuntimeError(f"Diffusers pipeline {self._pipeline_name} returned no images")
            out_img = images[0].convert("RGB")
            buf = io.BytesIO()
            out_img.save(buf, format="PNG")
            elapsed = round(time.time() - t0, 3)

            vram_peak_mib = 0.0
            if dev == "cuda":
                vram_peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

            return WorkerGenerationResult(
                png_bytes=buf.getvalue(),
                model=model_id,
                width=out_img.width,
                height=out_img.height,
                seed=seed,
                elapsed_sec=elapsed,
                meta={
                    "worker_elapsed_sec": elapsed,
                    "vram_peak_mib": vram_peak_mib,
                    "device": dev,
                    "pipeline": self._pipeline_name,
                    "mode": mode,
                    "quantization": self._quantization if dev == "cuda" else "none",
                    "steps": kwargs["num_inference_steps"],
                    "guidance_scale": cfg,
                },
            )


class OpenAIImageGenerationBody(BaseModel):
    model: str | None = None
    prompt: str = Field(min_length=1, max_length=16000)
    negative_prompt: str | None = Field(default=None, max_length=8000)
    size: str | None = "1024x1024"
    n: int = Field(default=1, ge=1, le=4)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    num_inference_steps: int | None = Field(default=None, ge=1, le=120)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    sampler: str | None = None
    response_format: str | None = "b64_json"
    init_image: str | None = None
    mask: str | None = None
    strength: float = Field(default=0.75, ge=0.05, le=1.0)
    images: list[str] | None = None


def create_diffusers_worker_app(
    *,
    default_model: str = DEFAULT_OPEN_DIFFUSERS_MODELS[0],
    allowed_models: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    api_key_env: str | None = None,
    device: str = "auto",
    dtype: str = "bf16",
    quantization: str = "none",
    cpu_offload: bool = False,
    evict_cache_on_swap: bool = False,
    min_cache_free_gb: float = 2.0,
    strict_models: bool = False,
    backend: DiffusersWorkerBackend | None = None,
) -> FastAPI:
    """Build a FastAPI OpenAI-compatible image generation worker app."""
    worker_backend: DiffusersWorkerBackend = backend or TorchDiffusersBackend(
        default_model=default_model,
        allowed_models=allowed_models,
        cache_dir=cache_dir,
        device=device,
        dtype=dtype,
        quantization=quantization,
        cpu_offload=cpu_offload,
        evict_cache_on_swap=evict_cache_on_swap,
        min_cache_free_gb=min_cache_free_gb,
    )
    key_env = str(api_key_env or "").strip() or None

    app = FastAPI(title="PanelPress Open-Model Diffusers Worker", version="1.0.0")

    def _require_auth(authorization: str | None) -> None:
        if not key_env:
            return
        expected = (os.environ.get(key_env) or "").strip()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Worker auth env {key_env} is not set",
            )
        raw_hdr = str(authorization or "").strip()
        token = raw_hdr[7:].strip() if raw_hdr.lower().startswith("bearer ") else ""
        if not token or not secrets.compare_digest(token, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer token",
            )

    @app.get("/health")
    def health(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        snap = dict(worker_backend.status_snapshot())
        if key_env:
            expected = (os.environ.get(key_env) or "").strip()
            raw_hdr = str(authorization or "").strip()
            token = raw_hdr[7:].strip() if raw_hdr.lower().startswith("bearer ") else ""
            is_authed = bool(expected and token and secrets.compare_digest(token, expected))
            if not is_authed:
                snap.pop("cache_dir", None)
        return {
            "ok": True,
            "models": worker_backend.list_models(),
            "auth_required": bool(key_env),
            **snap,
        }

    @app.get("/v1/models")
    def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        _require_auth(authorization)
        now_ts = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "panelpress-diffusers",
                }
                for mid in worker_backend.list_models()
            ],
        }

    @app.post("/v1/images/generations")
    def generate_image(
        body: OpenAIImageGenerationBody,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_auth(authorization)
        try:
            width, height = parse_size_string(body.size)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

        init_im: Image.Image | None = None
        mask_im: Image.Image | None = None
        raw_mask: Image.Image | None = None
        try:
            if body.mask and not body.init_image:
                raise ValueError("Directive 5 violation: mask requires init_image")
            if body.init_image:
                init_im = decode_data_uri_image(body.init_image, mode="RGB")
            if body.mask:
                raw_mask = decode_data_uri_image(body.mask, mode=None)
                mask_im = validate_worker_mask_image(raw_mask)
        except ValueError as exc:
            if init_im is not None:
                init_im.close()
            if raw_mask is not None:
                raw_mask.close()
            if mask_im is not None:
                mask_im.close()
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        finally:
            if raw_mask is not None:
                raw_mask.close()

        raw_model = str(body.model or "").strip() or (
            worker_backend.list_models()[0] if worker_backend.list_models() else default_model
        )
        try:
            req_model = validate_worker_model_id(
                raw_model,
                allowed_models=worker_backend.list_models(),
                strict_models=strict_models,
            )
        except ValueError as exc:
            if init_im is not None:
                init_im.close()
            if mask_im is not None:
                mask_im.close()
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

        results: list[WorkerGenerationResult] = []
        try:
            for idx in range(body.n):
                iter_seed = (int(body.seed) + idx) if body.seed is not None else None
                results.append(
                    worker_backend.generate(
                        WorkerGenerationRequest(
                            model=req_model,
                            prompt=body.prompt,
                            negative_prompt=str(body.negative_prompt or "").strip(),
                            width=width,
                            height=height,
                            seed=iter_seed,
                            num_inference_steps=body.num_inference_steps,
                            guidance_scale=body.guidance_scale,
                            sampler=body.sampler,
                            strength=body.strength,
                            init_image=init_im,
                            mask_image=mask_im,
                        )
                    )
                )
        except InsufficientStorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Diffusers generation failed: {exc}",
            ) from exc
        finally:
            if init_im is not None:
                init_im.close()
            if mask_im is not None:
                mask_im.close()

        first = results[0]
        total_elapsed = round(sum(r.elapsed_sec for r in results), 3)
        return {
            "created": int(time.time()),
            "model": first.model,
            "data": [
                {
                    "b64_json": base64.b64encode(r.png_bytes).decode("ascii"),
                    "revised_prompt": body.prompt,
                }
                for r in results
            ],
            "meta": {
                "width": first.width,
                "height": first.height,
                "seed": first.seed,
                "seeds": [r.seed for r in results],
                "worker_elapsed_sec": total_elapsed,
                **first.meta,
            },
        }

    return app


def build_worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panelpress diffusers-worker",
        description="Run a clean-room OpenAI-compatible HuggingFace Diffusers HTTP image worker.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")
    parser.add_argument(
        "--model",
        default=DEFAULT_OPEN_DIFFUSERS_MODELS[0],
        help=f"Default HuggingFace model ID (default: {DEFAULT_OPEN_DIFFUSERS_MODELS[0]})",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated list of advertised HuggingFace model IDs",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional HuggingFace cache directory (e.g. /dev/shm/hf_cache on ephemeral GPU pods)",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Optional environment variable name holding a required Bearer token",
    )
    parser.add_argument("--device", default="auto", help="Device preference: auto|cuda|mps|cpu")
    parser.add_argument("--dtype", default="bf16", help="Torch dtype: bf16|fp16|fp32")
    parser.add_argument(
        "--quantize",
        default="none",
        choices=["none", "nf4", "int8"],
        help="Optional bitsandbytes quantization mode for CUDA pipelines: none|nf4|int8 (default: none)",
    )
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        help="Enable Diffusers model CPU offload on CUDA to run larger models in tighter VRAM",
    )
    parser.add_argument(
        "--evict-cache-on-swap",
        action="store_true",
        help="Evict the previous model's hub cache directory inside --cache-dir when swapping checkpoints",
    )
    parser.add_argument(
        "--min-cache-free-gb",
        type=float,
        default=2.0,
        help="Minimum free GiB required in --cache-dir before downloading an uncached model (default: 2.0)",
    )
    parser.add_argument(
        "--strict-models",
        action="store_true",
        help="Reject generation requests for models outside --model/--models",
    )
    return parser


def run_diffusers_worker(argv: Sequence[str] | None = None) -> int:
    import uvicorn

    args = build_worker_parser().parse_args(list(argv) if argv is not None else None)
    models_list = [m.strip() for m in str(args.models or "").split(",") if m.strip()]
    if args.model and args.model not in models_list:
        models_list.insert(0, args.model)
    app = create_diffusers_worker_app(
        default_model=args.model,
        allowed_models=models_list or DEFAULT_OPEN_DIFFUSERS_MODELS,
        cache_dir=args.cache_dir,
        api_key_env=args.api_key_env,
        device=args.device,
        dtype=args.dtype,
        quantization=args.quantize,
        cpu_offload=args.cpu_offload,
        evict_cache_on_swap=args.evict_cache_on_swap,
        min_cache_free_gb=args.min_cache_free_gb,
        strict_models=args.strict_models,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_diffusers_worker())
