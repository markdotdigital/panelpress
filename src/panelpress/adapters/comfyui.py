"""ComfyUI native REST + WebSocket adapter implementing ImageEngineAdapter."""

from __future__ import annotations

import base64
import copy
import io
import json
import os
import random
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
    extract_mask_luma,
)
from panelpress.model_registry import resolve_model_capability
from panelpress.models import EngineConfig

_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "workflows" / "comfyui"

_DEFAULT_COMFY_SAMPLERS: list[str] = [
    "euler",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_sde",
    "ddim",
    "uni_pc",
    "lcm",
]

_SAMPLER_LABEL_MAP: dict[str, tuple[str, str]] = {
    "dpm++ 2m karras": ("dpmpp_2m", "karras"),
    "dpm++ 2m ays": ("dpmpp_2m", "karras"),
    "dpm++ 2m trailing": ("dpmpp_2m", "simple"),
    "dpm++ sde karras": ("dpmpp_sde", "karras"),
    "dpm++ sde ays": ("dpmpp_sde", "karras"),
    "dpm++ sde trailing": ("dpmpp_sde", "simple"),
    "dpm++ sde substep": ("dpmpp_sde", "normal"),
    "euler a": ("euler_ancestral", "normal"),
    "euler a trailing": ("euler_ancestral", "simple"),
    "euler a ays": ("euler_ancestral", "karras"),
    "euler a substep": ("euler_ancestral", "normal"),
    "euler": ("euler", "normal"),
    "ddim": ("ddim", "normal"),
    "ddim trailing": ("ddim", "simple"),
    "unipc": ("uni_pc", "simple"),
    "unipc trailing": ("uni_pc", "simple"),
    "unipc ays": ("uni_pc", "karras"),
    "lcm": ("lcm", "simple"),
    "tcd": ("euler", "simple"),
    "tcd trailing": ("euler", "simple"),
}

_KNOWN_COMFY_SAMPLERS: frozenset[str] = frozenset(
    {
        "euler",
        "euler_cfg_pp",
        "euler_ancestral",
        "euler_ancestral_cfg_pp",
        "heun",
        "heunpp2",
        "dpm_2",
        "dpm_2_ancestral",
        "lms",
        "dpm_fast",
        "dpm_adaptive",
        "dpmpp_2s_ancestral",
        "dpmpp_sde",
        "dpmpp_sde_gpu",
        "dpmpp_2m",
        "dpmpp_2m_sde",
        "dpmpp_2m_sde_gpu",
        "dpmpp_3m_sde",
        "dpmpp_3m_sde_gpu",
        "ddpm",
        "lcm",
        "ipndm",
        "ipndm_v",
        "deis",
        "ddim",
        "uni_pc",
        "uni_pc_bh2",
        "tcd",
    }
)


@dataclass
class _ActiveComfyJob:
    engine_id: str
    job_id: str
    base_url: str
    headers: dict[str, str]
    cancel_event: threading.Event
    ws: Any = None
    prompt_id: str | None = None
    extra_cancel_events: list[threading.Event] = field(default_factory=list)


def _normalize_http_base(endpoint: str | None) -> str:
    raw = str(endpoint or "").strip()
    if not raw:
        raise ValueError("ComfyUI engine requires a non-empty endpoint URL")
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid ComfyUI endpoint URL: {endpoint!r}")
    path = parsed.path.rstrip("/")
    return f"{scheme}://{parsed.netloc}{path}"


def _build_ws_url(http_base: str, client_id: str) -> str:
    parsed = urllib.parse.urlparse(http_base)
    ws_scheme = "wss" if parsed.scheme.lower() == "https" else "ws"
    path = parsed.path.rstrip("/")
    qs = urllib.parse.urlencode({"clientId": client_id})
    return f"{ws_scheme}://{parsed.netloc}{path}/ws?{qs}"


def _auth_headers(engine: EngineConfig, *, json_body: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    if json_body:
        headers["Content-Type"] = "application/json"
    env_name = (engine.api_key_env or engine.secret_env or "").strip()
    if env_name:
        token = os.getenv(env_name, "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    extra_hdrs = (engine.extra or {}).get("extra_headers")
    if isinstance(extra_hdrs, dict):
        for k, v in extra_hdrs.items():
            ks = str(k or "").strip()
            if ks and isinstance(v, (str, int, float)):
                if ks.lower() == "authorization" and "Authorization" in headers:
                    continue
                headers[ks] = str(v)
    return headers


def _http_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> Any:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8", errors="replace")) if raw else {}


def _http_bytes(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> bytes:
    req_headers = {k: v for k, v in (headers or {}).items() if k.lower() != "content-type"}
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_multipart_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    fields: dict[str, str] | None = None,
    file_field: str = "image",
    filename: str = "upload.png",
    file_bytes: bytes = b"",
    mime_type: str = "image/png",
    timeout: float = 30.0,
) -> dict[str, Any]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in (fields or {}).items():
        if v is None or v == "":
            continue
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n"
            ).encode()
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode()
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)

    req_headers = {k: v for k, v in (headers or {}).items() if k.lower() != "content-type"}
    req_headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw) if raw else {}
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _node_choices(object_info: dict[str, Any], node_name: str, field_name: str) -> list[str]:
    node = object_info.get(node_name)
    if not isinstance(node, dict):
        return []
    inp = node.get("input")
    if not isinstance(inp, dict):
        return []
    for section in ("required", "optional"):
        sec = inp.get(section)
        if not isinstance(sec, dict):
            continue
        spec = sec.get(field_name)
        if isinstance(spec, (list, tuple)) and spec and isinstance(spec[0], (list, tuple)):
            return [str(x).strip() for x in spec[0] if str(x or "").strip()]
    return []


def _extract_object_info_inventory(object_info: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(object_info, dict):
        object_info = {}
    checkpoints = _node_choices(object_info, "CheckpointLoaderSimple", "ckpt_name")
    unets = _node_choices(object_info, "UNETLoader", "unet_name")
    gguf_unets = _node_choices(object_info, "UnetLoaderGGUF", "unet_name")
    loras = _node_choices(object_info, "LoraLoader", "lora_name")
    loras_model_only = _node_choices(object_info, "LoraLoaderModelOnly", "lora_name")
    clips = _node_choices(object_info, "CLIPLoader", "clip_name")
    dual_clips_1 = _node_choices(object_info, "DualCLIPLoader", "clip_name1")
    dual_clips_2 = _node_choices(object_info, "DualCLIPLoader", "clip_name2")
    vaes = _node_choices(object_info, "VAELoader", "vae_name")
    samplers = _node_choices(object_info, "KSampler", "sampler_name")
    schedulers = _node_choices(object_info, "KSampler", "scheduler")

    all_models = list(dict.fromkeys([*checkpoints, *unets, *gguf_unets]))
    all_loras = list(dict.fromkeys([*loras, *loras_model_only]))
    flags = {
        "has_gguf": "UnetLoaderGGUF" in object_info,
        "has_ipadapter": (
            "IPAdapterUnifiedLoader" in object_info or "IPAdapterAdvanced" in object_info
        ),
        "has_reference_latent": "ReferenceLatent" in object_info,
        "has_qwen_edit": (
            "TextEncodeQwenImageEdit" in object_info
            or "TextEncodeQwenImageEditPlus" in object_info
        ),
        "has_flux_guidance": "FluxGuidance" in object_info,
    }
    return {
        "checkpoints": checkpoints,
        "unets": unets,
        "gguf_unets": gguf_unets,
        "all_models": all_models,
        "all_loras": all_loras,
        "clips": clips,
        "dual_clips_1": dual_clips_1,
        "dual_clips_2": dual_clips_2,
        "vaes": vaes,
        "samplers": samplers or list(_DEFAULT_COMFY_SAMPLERS),
        "schedulers": schedulers,
        "flags": flags,
    }


def _raise_mask_validation_error(message: str) -> None:
    try:
        from panelpress.render_service import MaskValidationError

        raise MaskValidationError(message)
    except ImportError as exc:
        raise ValueError(message) from exc


def _validate_and_prepare_mask_bytes(req: AdapterInpaintRequest) -> bytes | None:
    """Directive 5 fail-fast mask validation BEFORE any gate or ComfyUI network call."""
    if not req.is_masked:
        return None
    if req.mask_path is None:
        _raise_mask_validation_error(
            "Directive 5 violation: mask_path is required when is_masked=True"
        )
    mask_path = Path(req.mask_path)  # type: ignore[arg-type]
    if not mask_path.is_file():
        _raise_mask_validation_error(f"Mask image not found: {mask_path}")

    try:
        with Image.open(mask_path) as raw_im:
            raw_im.load()
            w, h = raw_im.size
            if w < 64 or h < 64:
                _raise_mask_validation_error(
                    f"Directive 5 violation: mask dimensions {w}x{h} must be >= 64x64"
                )
            if (w % 64 != 0 or h % 64 != 0) and not req.auto_align:
                _raise_mask_validation_error(
                    f"Directive 5 violation: mask dimensions {w}x{h} must be divisible by 64"
                )
            mask_l = extract_mask_luma(raw_im)
    except (UnidentifiedImageError, OSError) as exc:
        _raise_mask_validation_error(f"Corrupt or unreadable mask image {mask_path}: {exc}")
        raise  # unreachable

    try:
        if (w % 64 != 0 or h % 64 != 0) and req.auto_align:
            resized = mask_l.resize((req.width, req.height), Image.Resampling.BILINEAR)
            mask_l.close()
            mask_l = resized

        mask_arr = np.asarray(mask_l, dtype=np.uint8)
        active_pixels = int(np.count_nonzero(mask_arr > 127))
        if active_pixels < 100:
            _raise_mask_validation_error(
                f"Fail-fast Directive 5: mask contains {active_pixels} active pixels (< 100 required)"
            )

        # Normalize to RGB PNG where R==G==B==luma so ComfyUI ImageToMask(channel="red")
        # deterministically treats mask > 127 -> 1.0 active inpaint area.
        mask_rgb = Image.merge("RGB", (mask_l, mask_l, mask_l))
        try:
            buf = io.BytesIO()
            mask_rgb.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            mask_rgb.close()
    finally:
        mask_l.close()


def _load_image_png_bytes(path: Path) -> bytes:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        try:
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            rgb.close()


def _resolve_comfy_sampler(
    raw_sampler: str | None,
    available_samplers: list[str],
) -> tuple[str, str]:
    raw = str(raw_sampler or "").strip()
    low = raw.lower()
    if low in _SAMPLER_LABEL_MAP:
        s_name, sched = _SAMPLER_LABEL_MAP[low]
        if available_samplers and s_name not in available_samplers:
            if s_name == "tcd":
                return ("euler", "simple")
        return (s_name, sched)
    if low in _KNOWN_COMFY_SAMPLERS or (available_samplers and low in available_samplers):
        return (low, "normal")
    if available_samplers and raw in available_samplers:
        return (raw, "normal")
    return ("dpmpp_2m", "karras")


def _select_workflow_template_name(
    chosen_model: str,
    *,
    is_inpaint: bool,
    spec: Any,
) -> str:
    if is_inpaint:
        return "inpaint_mask.json"
    if spec is not None and getattr(spec, "comfyui_workflow_template", None):
        return str(spec.comfyui_workflow_template)
    low = chosen_model.lower()
    if "qwen" in low:
        return "qwen_image_edit_multiref.json"
    if any(tok in low for tok in ("flux", "z_image", "z-image", "chroma", "ernie", "hidream")) or low.endswith(
        ".gguf"
    ):
        return "flux_lora_gguf.json"
    return "sdxl_illustrious_lora_ipa.json"


def _load_workflow_template(
    *,
    engine: EngineConfig,
    chosen_model: str,
    is_inpaint: bool,
    spec: Any,
) -> dict[str, dict[str, Any]]:
    custom_workflows = (engine.extra or {}).get("workflows")
    if isinstance(custom_workflows, dict):
        lookup_keys: list[str] = []
        if is_inpaint:
            lookup_keys.append("inpaint")
        if spec is not None:
            if getattr(spec, "id", None):
                lookup_keys.append(str(spec.id))
            if getattr(spec, "family", None):
                lookup_keys.append(str(spec.family))
            if getattr(spec, "arch_group", None):
                lookup_keys.append(str(spec.arch_group))
        lookup_keys.append("default")
        for key in lookup_keys:
            raw_override = custom_workflows.get(key)
            if isinstance(raw_override, dict):
                return copy.deepcopy(raw_override)
            if isinstance(raw_override, str) and raw_override.strip():
                candidate_path = Path(raw_override.strip()).expanduser()
                if candidate_path.is_file():
                    loaded = json.loads(candidate_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        return loaded

    template_name = _select_workflow_template_name(
        chosen_model, is_inpaint=is_inpaint, spec=spec
    )
    tpl_path = _WORKFLOWS_DIR / template_name
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Bundled ComfyUI workflow template missing: {tpl_path}")
    loaded = json.loads(tpl_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid ComfyUI workflow template {template_name}: expected JSON object")
    return loaded


def _next_node_id(graph: dict[str, dict[str, Any]]) -> str:
    max_num = 100
    for k in graph:
        try:
            max_num = max(max_num, int(k))
        except ValueError:
            pass
    return str(max_num + 1)


def _find_node_ids(graph: dict[str, dict[str, Any]], class_type: str) -> list[str]:
    return [nid for nid, node in graph.items() if isinstance(node, dict) and node.get("class_type") == class_type]


def _pick_companion_choice(choices: list[str], preferred_tokens: tuple[str, ...], fallback: str) -> str:
    for tok in preferred_tokens:
        for ch in choices:
            if tok in ch.lower():
                return ch
    return choices[0] if choices else fallback


def _resolve_effective_knobs(
    req: AdapterRenderRequest,
    chosen_model: str,
    inv: dict[str, Any],
) -> dict[str, Any]:
    spec = resolve_model_capability(chosen_model, adapter="comfyui")
    sd = spec.sampler_defaults if spec is not None else None
    explicit = set(req.explicit_knobs or set())
    force_raw = bool(req.force_raw_knobs)

    if force_raw or "steps" in explicit or sd is None:
        eff_steps = int(req.steps)
    else:
        eff_steps = int(sd.steps)

    if force_raw or "cfg_scale" in explicit or sd is None:
        eff_cfg = float(req.cfg_scale)
    else:
        eff_cfg = float(sd.cfg_scale)

    if force_raw or "clip_skip" in explicit or sd is None:
        eff_clip_skip = int(req.clip_skip)
    else:
        eff_clip_skip = int(sd.clip_skip)

    avail_samplers = inv.get("samplers") or []
    if force_raw or "sampler" in explicit or sd is None:
        eff_sampler, eff_scheduler = _resolve_comfy_sampler(req.sampler, avail_samplers)
        eff_sampler_label = str(req.sampler or eff_sampler)
    else:
        eff_sampler = str(sd.comfy_sampler or "dpmpp_2m")
        eff_scheduler = str(sd.comfy_scheduler or "karras")
        eff_sampler_label = eff_sampler

    eff_guidance = float(sd.guidance_embed) if (sd is not None and sd.guidance_embed is not None) else None
    if sd is not None and not sd.negative_prompt_supported and not force_raw:
        eff_negative = ""
    else:
        eff_negative = str(req.negative_prompt or "")

    raw_seed = int(req.seed)
    eff_seed = random.randrange(0, 2**32) if raw_seed < 0 else raw_seed

    return {
        "spec": spec,
        "steps": max(1, eff_steps),
        "cfg_scale": max(0.0, eff_cfg),
        "clip_skip": max(1, min(4, eff_clip_skip)),
        "comfy_sampler": eff_sampler,
        "comfy_scheduler": eff_scheduler,
        "sampler_label": eff_sampler_label,
        "guidance_embed": eff_guidance,
        "negative_prompt": eff_negative,
        "seed": eff_seed,
    }


def build_comfyui_workflow(
    *,
    req: AdapterRenderRequest,
    engine: EngineConfig,
    chosen_model: str,
    object_info: dict[str, Any],
    uploaded_refs: list[str] | None = None,
    uploaded_init: str | None = None,
    uploaded_mask: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build and dynamically rewire a portable ComfyUI API-prompt graph for `req`."""
    is_inpaint = isinstance(req, AdapterInpaintRequest)
    inv = _extract_object_info_inventory(object_info)
    knobs = _resolve_effective_knobs(req, chosen_model, inv)
    spec = knobs["spec"]
    has_obj_info = bool(object_info)

    graph = _load_workflow_template(
        engine=engine,
        chosen_model=chosen_model,
        is_inpaint=is_inpaint,
        spec=spec,
    )

    # 1. Identify primary loader & model/clip/vae links
    loader_ids = (
        _find_node_ids(graph, "CheckpointLoaderSimple")
        + _find_node_ids(graph, "UNETLoader")
        + _find_node_ids(graph, "UnetLoaderGGUF")
    )
    loader_id = loader_ids[0] if loader_ids else "1"
    model_link: list[Any] = [loader_id, 0]
    clip_link: list[Any] = [loader_id, 1]
    vae_link: list[Any] = [loader_id, 2]

    low_model = chosen_model.lower()
    is_gguf_file = low_model.endswith(".gguf")
    in_ckpt = chosen_model in inv["checkpoints"]
    in_unet = chosen_model in inv["unets"]
    in_gguf = chosen_model in inv["gguf_unets"]
    wants_unet_loader = (is_gguf_file or in_gguf or in_unet) and not in_ckpt

    use_gguf_node = False
    use_unet_node = False
    if wants_unet_loader:
        if is_gguf_file and ((not has_obj_info) or "UnetLoaderGGUF" in object_info):
            use_gguf_node = True
        elif (not has_obj_info) or ("UNETLoader" in object_info):
            use_unet_node = True

    if loader_id in graph:
        if use_gguf_node or use_unet_node:
            if use_gguf_node:
                graph[loader_id] = {
                    "class_type": "UnetLoaderGGUF",
                    "inputs": {"unet_name": chosen_model},
                    "_meta": {"title": "Unet Loader (GGUF)"},
                }
            else:
                graph[loader_id] = {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": chosen_model, "weight_dtype": "default"},
                    "_meta": {"title": "Load Diffusion Model"},
                }
            clip_node_id = _next_node_id(graph)
            if (not has_obj_info) or "DualCLIPLoader" in object_info:
                c1 = _pick_companion_choice(inv["dual_clips_1"], ("t5", "qwen", "clip_l"), "t5xxl_fp8_e4m3fn.safetensors")
                c2 = _pick_companion_choice(inv["dual_clips_2"], ("clip_l", "clip_g"), "clip_l.safetensors")
                clip_type = "sd3" if "qwen" in low_model else "flux"
                graph[clip_node_id] = {
                    "class_type": "DualCLIPLoader",
                    "inputs": {"clip_name1": c1, "clip_name2": c2, "type": clip_type},
                    "_meta": {"title": "DualCLIPLoader"},
                }
            else:
                c_single = _pick_companion_choice(inv["clips"], ("qwen", "t5", "clip"), "clip_l.safetensors")
                graph[clip_node_id] = {
                    "class_type": "CLIPLoader",
                    "inputs": {"clip_name": c_single, "type": "flux" if "flux" in low_model else "sd3"},
                    "_meta": {"title": "Load CLIP"},
                }
            vae_node_id = _next_node_id(graph)
            vae_name = _pick_companion_choice(inv["vaes"], ("ae.", "flux", "qwen", "sdxl"), "ae.safetensors")
            graph[vae_node_id] = {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
                "_meta": {"title": "Load VAE"},
            }
            model_link = [loader_id, 0]
            clip_link = [clip_node_id, 0]
            vae_link = [vae_node_id, 0]
        else:
            graph[loader_id]["class_type"] = "CheckpointLoaderSimple"
            graph[loader_id]["inputs"] = {"ckpt_name": chosen_model}

    # Rewire any VAE references in VAEDecode / VAEEncode / VAEEncodeForInpaint
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") in {"VAEDecode", "VAEEncode", "VAEEncodeForInpaint"}:
            inputs = node.setdefault("inputs", {})
            if "vae" in inputs:
                inputs["vae"] = list(vae_link)

    # 2. Apply LoRA chain
    for lora in req.loras or []:
        if not isinstance(lora, dict):
            continue
        lora_file = str(lora.get("file") or "").strip()
        if not lora_file:
            continue
        weight = float(lora.get("weight", 0.75))
        lora_id = _next_node_id(graph)
        use_model_only = (use_gguf_node or use_unet_node or ("flux" in low_model)) and (
            (not has_obj_info) or ("LoraLoaderModelOnly" in object_info)
        )
        if use_model_only:
            graph[lora_id] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": lora_file,
                    "strength_model": weight,
                    "model": list(model_link),
                },
                "_meta": {"title": "Load LoRA (Model Only)"},
            }
            model_link = [lora_id, 0]
        else:
            graph[lora_id] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "lora_name": lora_file,
                    "strength_model": weight,
                    "strength_clip": weight,
                    "model": list(model_link),
                    "clip": list(clip_link),
                },
                "_meta": {"title": "Load LoRA"},
            }
            model_link = [lora_id, 0]
            clip_link = [lora_id, 1]

    # 3. Handle CLIPSetLastLayer (insert dynamically when clip_skip > 1 or strip if unavailable)
    clip_layer_ids = _find_node_ids(graph, "CLIPSetLastLayer")
    if clip_layer_ids:
        for cl_id in clip_layer_ids:
            if has_obj_info and "CLIPSetLastLayer" not in object_info:
                graph.pop(cl_id, None)
            else:
                cl_inputs = graph[cl_id].setdefault("inputs", {})
                cl_inputs["stop_at_clip_layer"] = -abs(int(knobs["clip_skip"]))
                cl_inputs["clip"] = list(clip_link)
                clip_link = [cl_id, 0]
    elif int(knobs["clip_skip"]) > 1 and ((not has_obj_info) or ("CLIPSetLastLayer" in object_info)):
        cl_id = _next_node_id(graph)
        graph[cl_id] = {
            "class_type": "CLIPSetLastLayer",
            "inputs": {
                "stop_at_clip_layer": -abs(int(knobs["clip_skip"])),
                "clip": list(clip_link),
            },
            "_meta": {"title": "CLIP Set Last Layer"},
        }
        clip_link = [cl_id, 0]

    # 4. Identify KSampler, positive/negative CLIPTextEncode, and latent nodes
    ksampler_ids = _find_node_ids(graph, "KSampler")
    ksampler_id = ksampler_ids[0] if ksampler_ids else None
    ks_inputs = graph[ksampler_id].setdefault("inputs", {}) if ksampler_id else {}

    clip_enc_ids = _find_node_ids(graph, "CLIPTextEncode")
    pos_enc_id: str | None = None
    neg_enc_id: str | None = None
    if ksampler_id:
        neg_ref = ks_inputs.get("negative")
        if isinstance(neg_ref, list) and neg_ref and str(neg_ref[0]) in clip_enc_ids:
            neg_enc_id = str(neg_ref[0])
        pos_ref = ks_inputs.get("positive")
        if isinstance(pos_ref, list) and pos_ref:
            pos_ref_id = str(pos_ref[0])
            if pos_ref_id in clip_enc_ids:
                pos_enc_id = pos_ref_id
            elif pos_ref_id in graph and graph[pos_ref_id].get("class_type") == "FluxGuidance":
                fg_cond = graph[pos_ref_id].get("inputs", {}).get("conditioning")
                if isinstance(fg_cond, list) and fg_cond and str(fg_cond[0]) in clip_enc_ids:
                    pos_enc_id = str(fg_cond[0])
    if pos_enc_id is None and clip_enc_ids:
        pos_enc_id = clip_enc_ids[0]
    if neg_enc_id is None and len(clip_enc_ids) > 1:
        neg_enc_id = next((cid for cid in clip_enc_ids if cid != pos_enc_id), None)

    for cid in clip_enc_ids:
        graph[cid].setdefault("inputs", {})["clip"] = list(clip_link)
    if pos_enc_id is not None:
        graph[pos_enc_id]["inputs"]["text"] = str(req.prompt or "")
    if neg_enc_id is not None:
        graph[neg_enc_id]["inputs"]["text"] = str(knobs["negative_prompt"])

    pos_cond_link: list[Any] = [pos_enc_id, 0] if pos_enc_id else (ks_inputs.get("positive") or ["2", 0])
    neg_cond_link: list[Any] = [neg_enc_id, 0] if neg_enc_id else (ks_inputs.get("negative") or ["3", 0])

    # 5. Handle FluxGuidance (insert dynamically when guidance_embed is set, or strip if unavailable)
    fg_ids = _find_node_ids(graph, "FluxGuidance")
    if fg_ids:
        for fg_id in fg_ids:
            if has_obj_info and "FluxGuidance" not in object_info:
                graph.pop(fg_id, None)
            else:
                fg_inputs = graph[fg_id].setdefault("inputs", {})
                fg_val = float(knobs["guidance_embed"]) if knobs["guidance_embed"] is not None else 3.5
                fg_inputs["guidance"] = fg_val
                fg_inputs["conditioning"] = list(pos_cond_link)
                pos_cond_link = [fg_id, 0]
    elif knobs["guidance_embed"] is not None and ((not has_obj_info) or ("FluxGuidance" in object_info)):
        fg_id = _next_node_id(graph)
        graph[fg_id] = {
            "class_type": "FluxGuidance",
            "inputs": {
                "guidance": float(knobs["guidance_embed"]),
                "conditioning": list(pos_cond_link),
            },
            "_meta": {"title": "FluxGuidance"},
        }
        pos_cond_link = [fg_id, 0]

    # 6. Handle EmptySD3LatentImage fallback & dimensions
    for lid in _find_node_ids(graph, "EmptySD3LatentImage") + _find_node_ids(graph, "EmptyLatentImage"):
        node = graph[lid]
        if node.get("class_type") == "EmptySD3LatentImage" and has_obj_info and "EmptySD3LatentImage" not in object_info:
            node["class_type"] = "EmptyLatentImage"
        l_inputs = node.setdefault("inputs", {})
        l_inputs["width"] = int(req.width)
        l_inputs["height"] = int(req.height)
        l_inputs.setdefault("batch_size", 1)

    # 7. Handle references (IP-Adapter for SDXL/Illustrious, Qwen Edit / ReferenceLatent)
    refs = [r for r in (uploaded_refs or []) if r]
    if refs and not is_inpaint:
        template_hint = _select_workflow_template_name(chosen_model, is_inpaint=False, spec=spec)
        if template_hint == "sdxl_illustrious_lora_ipa.json":
            if inv["flags"]["has_ipadapter"] and "IPAdapterUnifiedLoader" in object_info and "IPAdapterAdvanced" in object_info:
                load_ref_id = _next_node_id(graph)
                graph[load_ref_id] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": refs[0]},
                    "_meta": {"title": "Load Reference Image"},
                }
                ipa_loader_id = _next_node_id(graph)
                graph[ipa_loader_id] = {
                    "class_type": "IPAdapterUnifiedLoader",
                    "inputs": {"model": list(model_link), "preset": "PLUS (high strength)"},
                    "_meta": {"title": "IPAdapter Unified Loader"},
                }
                ipa_apply_id = _next_node_id(graph)
                graph[ipa_apply_id] = {
                    "class_type": "IPAdapterAdvanced",
                    "inputs": {
                        "model": [ipa_loader_id, 0],
                        "ipadapter": [ipa_loader_id, 1],
                        "image": [load_ref_id, 0],
                        "weight": 0.75,
                        "weight_type": "linear",
                        "combine_embeds": "concat",
                        "start_at": 0.0,
                        "end_at": 1.0,
                        "embeds_scaling": "V only",
                    },
                    "_meta": {"title": "IPAdapter Advanced"},
                }
                model_link = [ipa_apply_id, 0]
        elif template_hint == "qwen_image_edit_multiref.json":
            if "TextEncodeQwenImageEditPlus" in object_info:
                edit_inputs: dict[str, Any] = {
                    "clip": list(clip_link),
                    "vae": list(vae_link),
                    "prompt": str(req.prompt or ""),
                }
                for idx, ref_name in enumerate(refs[:3], start=1):
                    ref_nid = _next_node_id(graph)
                    graph[ref_nid] = {
                        "class_type": "LoadImage",
                        "inputs": {"image": ref_name},
                        "_meta": {"title": f"Load Ref {idx}"},
                    }
                    edit_inputs[f"image{idx}"] = [ref_nid, 0]
                edit_nid = _next_node_id(graph)
                graph[edit_nid] = {
                    "class_type": "TextEncodeQwenImageEditPlus",
                    "inputs": edit_inputs,
                    "_meta": {"title": "TextEncodeQwenImageEditPlus"},
                }
                pos_cond_link = [edit_nid, 0]
            elif "TextEncodeQwenImageEdit" in object_info:
                ref_nid = _next_node_id(graph)
                graph[ref_nid] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": refs[0]},
                    "_meta": {"title": "Load Ref 1"},
                }
                edit_nid = _next_node_id(graph)
                graph[edit_nid] = {
                    "class_type": "TextEncodeQwenImageEdit",
                    "inputs": {
                        "clip": list(clip_link),
                        "vae": list(vae_link),
                        "prompt": str(req.prompt or ""),
                        "image": [ref_nid, 0],
                    },
                    "_meta": {"title": "TextEncodeQwenImageEdit"},
                }
                pos_cond_link = [edit_nid, 0]
            elif "ReferenceLatent" in object_info:
                for idx, ref_name in enumerate(refs[:3], start=1):
                    ref_nid = _next_node_id(graph)
                    graph[ref_nid] = {
                        "class_type": "LoadImage",
                        "inputs": {"image": ref_name},
                        "_meta": {"title": f"Load Ref {idx}"},
                    }
                    enc_nid = _next_node_id(graph)
                    graph[enc_nid] = {
                        "class_type": "VAEEncode",
                        "inputs": {"pixels": [ref_nid, 0], "vae": list(vae_link)},
                        "_meta": {"title": f"VAE Encode Ref {idx}"},
                    }
                    rl_nid = _next_node_id(graph)
                    graph[rl_nid] = {
                        "class_type": "ReferenceLatent",
                        "inputs": {"conditioning": list(pos_cond_link), "latent": [enc_nid, 0]},
                        "_meta": {"title": f"ReferenceLatent {idx}"},
                    }
                    pos_cond_link = [rl_nid, 0]
        elif "ReferenceLatent" in object_info:
            for idx, ref_name in enumerate(refs[:2], start=1):
                ref_nid = _next_node_id(graph)
                graph[ref_nid] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": ref_name},
                    "_meta": {"title": f"Load Ref {idx}"},
                }
                enc_nid = _next_node_id(graph)
                graph[enc_nid] = {
                    "class_type": "VAEEncode",
                    "inputs": {"pixels": [ref_nid, 0], "vae": list(vae_link)},
                    "_meta": {"title": f"VAE Encode Ref {idx}"},
                }
                rl_nid = _next_node_id(graph)
                graph[rl_nid] = {
                    "class_type": "ReferenceLatent",
                    "inputs": {"conditioning": list(pos_cond_link), "latent": [enc_nid, 0]},
                    "_meta": {"title": f"ReferenceLatent {idx}"},
                }
                pos_cond_link = [rl_nid, 0]

    # 8. Inpaint vs full-image img2img wiring
    eff_denoise = 1.0
    if is_inpaint:
        eff_denoise = max(0.15, min(1.0, float(req.strength)))
        load_img_ids = _find_node_ids(graph, "LoadImage")
        inpaint_enc_ids = _find_node_ids(graph, "VAEEncodeForInpaint")
        mask_conv_ids = _find_node_ids(graph, "ImageToMask")

        init_node_id = load_img_ids[0] if load_img_ids else "4"
        mask_node_id = load_img_ids[1] if len(load_img_ids) > 1 else None
        if init_node_id in graph and uploaded_init:
            graph[init_node_id].setdefault("inputs", {})["image"] = uploaded_init

        if req.is_masked and uploaded_mask:
            if mask_node_id and mask_node_id in graph:
                graph[mask_node_id].setdefault("inputs", {})["image"] = uploaded_mask
        else:
            # Full-image img2img: strip mask nodes and rewire VAEEncode -> KSampler
            if mask_node_id:
                graph.pop(mask_node_id, None)
            for mid in mask_conv_ids:
                graph.pop(mid, None)
            for eid in inpaint_enc_ids:
                graph.pop(eid, None)
            vae_enc_id = inpaint_enc_ids[0] if inpaint_enc_ids else _next_node_id(graph)
            graph[vae_enc_id] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": [init_node_id, 0], "vae": list(vae_link)},
                "_meta": {"title": "VAE Encode (Img2Img)"},
            }
            if ksampler_id:
                ks_inputs["latent_image"] = [vae_enc_id, 0]

    # 9. Final KSampler wiring
    if ksampler_id:
        ks_inputs["model"] = list(model_link)
        ks_inputs["positive"] = list(pos_cond_link)
        ks_inputs["negative"] = list(neg_cond_link)
        ks_inputs["seed"] = int(knobs["seed"])
        ks_inputs["steps"] = int(knobs["steps"])
        ks_inputs["cfg"] = float(knobs["cfg_scale"])
        ks_inputs["sampler_name"] = str(knobs["comfy_sampler"])
        ks_inputs["scheduler"] = str(knobs["comfy_scheduler"])
        ks_inputs["denoise"] = float(eff_denoise)

    # 10. Defensive strip of any unknown optional custom nodes when object_info is known
    if has_obj_info:
        for opt_cls in (
            "UnetLoaderGGUF",
            "IPAdapterUnifiedLoader",
            "IPAdapterAdvanced",
            "ReferenceLatent",
            "TextEncodeQwenImageEdit",
            "TextEncodeQwenImageEditPlus",
            "FluxGuidance",
            "CLIPSetLastLayer",
        ):
            if opt_cls not in object_info:
                for nid in _find_node_ids(graph, opt_cls):
                    graph.pop(nid, None)

    return graph, knobs


class ComfyUIAdapter:
    """Native ComfyUI REST + WebSocket adapter implementing `ImageEngineAdapter`."""

    adapter_type: ClassVar[str] = "comfyui"

    def __init__(self) -> None:
        self._jobs_lock = threading.Lock()
        self._jobs: dict[tuple[str, str], _ActiveComfyJob] = {}

    def _fetch_object_info(
        self, base: str, headers: dict[str, str], *, timeout: float = 3.0
    ) -> dict[str, Any]:
        try:
            raw = _http_json("GET", f"{base}/object_info", headers=headers, timeout=timeout)
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def list_models(self, engine: EngineConfig) -> dict[str, list[dict[str, Any]]]:
        try:
            base = _normalize_http_base(engine.endpoint)
        except ValueError:
            return {"checkpoints": [], "loras": []}
        headers = _auth_headers(engine)
        obj_info = self._fetch_object_info(base, headers, timeout=3.0)
        if not obj_info:
            return {"checkpoints": [], "loras": []}
        inv = _extract_object_info_inventory(obj_info)
        return {
            "checkpoints": [
                {
                    "file": m,
                    "name": m,
                    "asset_kind": "checkpoint",
                    "source": "installed",
                }
                for m in inv["all_models"]
            ],
            "loras": [
                {
                    "file": lr,
                    "name": lr,
                    "asset_kind": "lora",
                    "source": "installed",
                }
                for lr in inv["all_loras"]
            ],
        }

    def unload_models(self, engine: EngineConfig) -> dict[str, Any]:
        base = _normalize_http_base(engine.endpoint)
        headers = _auth_headers(engine, json_body=True)
        _http_json(
            "POST",
            f"{base}/free",
            headers=headers,
            payload={"unload_models": True, "free_memory": True},
            timeout=5.0,
        )
        return {
            "ok": True,
            "unload_mode": "comfyui_freed",
            "note": "Unloaded ComfyUI models and freed VRAM",
        }

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        try:
            base = _normalize_http_base(engine.endpoint)
        except ValueError as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                protocol="http",
                error=str(exc),
            )

        headers = _auth_headers(engine)
        try:
            stats = _http_json("GET", f"{base}/system_stats", headers=headers, timeout=3.0)
        except urllib.error.HTTPError as http_err:
            detail = http_err.read().decode("utf-8", errors="replace").strip()
            http_err.close()
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="http",
                error=f"HTTP {http_err.code}: {detail[:200]}",
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="http",
                error=str(exc),
            )

        obj_info = self._fetch_object_info(base, headers, timeout=3.0)
        inv = _extract_object_info_inventory(obj_info)

        q_running = 0
        q_pending = 0
        try:
            queue_data = _http_json("GET", f"{base}/queue", headers=headers, timeout=3.0)
            if isinstance(queue_data, dict):
                q_running = len(queue_data.get("queue_running") or [])
                q_pending = len(queue_data.get("queue_pending") or [])
        except Exception:
            pass

        sys_obj = stats.get("system") if isinstance(stats, dict) and isinstance(stats.get("system"), dict) else {}
        devices = stats.get("devices") if isinstance(stats, dict) and isinstance(stats.get("devices"), list) else []
        dev0 = devices[0] if devices and isinstance(devices[0], dict) else {}

        vram_total = dev0.get("vram_total")
        vram_free = dev0.get("vram_free")
        vram_total_gb = (
            round(float(vram_total) / (1024**3), 2)
            if isinstance(vram_total, (int, float))
            else None
        )
        vram_free_gb = (
            round(float(vram_free) / (1024**3), 2)
            if isinstance(vram_free, (int, float))
            else None
        )

        models_list = inv["all_models"]
        active_model = engine.default_model or (models_list[0] if models_list else None)
        probe_inventory = {
            "models": [
                {"file": m, "name": m, "asset_kind": "checkpoint", "source": "installed"}
                for m in models_list
            ],
            "loras": [
                {"file": lr, "name": lr, "asset_kind": "lora", "source": "installed"}
                for lr in inv["all_loras"]
            ],
            "flags": inv["flags"],
            "queue_running": q_running,
            "queue_pending": q_pending,
        }
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            url=base,
            protocol="http",
            active_model=active_model,
            models=models_list,
            inventory=probe_inventory,
            samplers=inv["samplers"],
            details={
                "comfyui_version": sys_obj.get("comfyui_version"),
                "device_name": dev0.get("name"),
                "vram_total_gb": vram_total_gb,
                "vram_free_gb": vram_free_gb,
                "queue_running": q_running,
                "queue_pending": q_pending,
                "flags": inv["flags"],
            },
        )

    def _upload_png_bytes(
        self,
        base: str,
        headers: dict[str, str],
        *,
        filename: str,
        png_bytes: bytes,
    ) -> str:
        resp = _http_multipart_json(
            f"{base}/upload/image",
            headers=headers,
            fields={"overwrite": "true", "type": "input"},
            file_field="image",
            filename=filename,
            file_bytes=png_bytes,
            mime_type="image/png",
            timeout=30.0,
        )
        name = str(resp.get("name") or filename).strip()
        subfolder = str(resp.get("subfolder") or "").strip().strip("/")
        return f"{subfolder}/{name}" if subfolder else name

    def _execute_graph(
        self,
        *,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None,
        is_inpaint: bool,
        mask_png_bytes: bytes | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        cancel_ev = req.cancel_event or threading.Event()
        if cancel_ev.is_set():
            raise RuntimeError("ComfyUI render cancelled")

        base = _normalize_http_base(engine.endpoint)
        headers = _auth_headers(engine)
        obj_info = self._fetch_object_info(base, headers, timeout=3.0)
        inv = _extract_object_info_inventory(obj_info)

        chosen_model = str(
            req.model
            or engine.default_model
            or (inv["all_models"][0] if inv["all_models"] else "")
            or "sd_xl_base_1.0.safetensors"
        ).strip()

        uploaded_refs: list[str] = []
        uploaded_init: str | None = None
        uploaded_mask: str | None = None

        if isinstance(req, AdapterInpaintRequest):
            init_path = Path(req.init_image_path)
            if not init_path.is_file():
                raise FileNotFoundError(f"Init image not found: {init_path}")
            uploaded_init = self._upload_png_bytes(
                base,
                headers,
                filename=f"pp_init_{req.render_id}.png",
                png_bytes=_load_image_png_bytes(init_path),
            )
            if req.is_masked and mask_png_bytes is not None:
                uploaded_mask = self._upload_png_bytes(
                    base,
                    headers,
                    filename=f"pp_mask_{req.render_id}.png",
                    png_bytes=mask_png_bytes,
                )
        else:
            for idx, ref_p in enumerate((req.reference_images or [])[:4]):
                rp = Path(ref_p)
                if rp.is_file():
                    up_name = self._upload_png_bytes(
                        base,
                        headers,
                        filename=f"pp_ref_{req.render_id}_{idx}.png",
                        png_bytes=_load_image_png_bytes(rp),
                    )
                    uploaded_refs.append(up_name)

        graph, knobs = build_comfyui_workflow(
            req=req,
            engine=engine,
            chosen_model=chosen_model,
            object_info=obj_info,
            uploaded_refs=uploaded_refs,
            uploaded_init=uploaded_init,
            uploaded_mask=uploaded_mask,
        )

        client_id = uuid.uuid4().hex
        ws_url = _build_ws_url(base, client_id)
        ws_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}

        def _emit(event_type: str, payload: dict[str, Any]) -> None:
            if emit_event is not None:
                emit_event(event_type, payload)

        eff_steps = int(knobs["steps"])
        timeout_sec = float((engine.extra or {}).get("render_timeout_sec") or 300.0)
        poll_interval = float((engine.extra or {}).get("poll_interval_sec") or 0.5)
        deadline = time.monotonic() + max(5.0, timeout_sec)

        with ws_connect(
            ws_url,
            additional_headers=ws_headers or None,
            open_timeout=5.0,
            close_timeout=1.0,
            max_size=16 * 1024 * 1024,
        ) as ws:
            job = _ActiveComfyJob(
                engine_id=engine.id,
                job_id=req.job_id,
                base_url=base,
                headers=headers,
                cancel_event=threading.Event(),
                ws=ws,
                extra_cancel_events=[cancel_ev] if req.cancel_event is not None else [],
            )
            job_key = (engine.id, req.job_id)
            with self._jobs_lock:
                self._jobs[job_key] = job

            output_descriptor: dict[str, Any] | None = None
            prompt_id: str | None = None
            last_preview_ts = 0.0

            try:
                if cancel_ev.is_set() or job.cancel_event.is_set():
                    raise RuntimeError("ComfyUI render cancelled")

                try:
                    prompt_resp = _http_json(
                        "POST",
                        f"{base}/prompt",
                        headers={**headers, "Content-Type": "application/json"},
                        payload={"prompt": graph, "client_id": client_id},
                        timeout=10.0,
                    )
                except urllib.error.HTTPError as http_err:
                    raw_err = http_err.read().decode("utf-8", errors="replace").strip()
                    http_err.close()
                    if http_err.code == 400:
                        try:
                            err_json = json.loads(raw_err)
                            node_errors = err_json.get("node_errors")
                            err_obj = err_json.get("error")
                            if node_errors:
                                raise RuntimeError(
                                    f"ComfyUI prompt rejected (HTTP 400 node_errors): {json.dumps(node_errors)[:400]}"
                                ) from http_err
                            if err_obj:
                                raise RuntimeError(
                                    f"ComfyUI prompt rejected (HTTP 400): {err_obj}"
                                ) from http_err
                        except json.JSONDecodeError:
                            pass
                    raise RuntimeError(
                        f"ComfyUI /prompt HTTP {http_err.code}: {raw_err[:300]}"
                    ) from http_err

                prompt_id = str((prompt_resp or {}).get("prompt_id") or "").strip()
                if not prompt_id:
                    raise RuntimeError(f"ComfyUI /prompt missing prompt_id: {prompt_resp}")
                with self._jobs_lock:
                    job.prompt_id = prompt_id

                while time.monotonic() < deadline:
                    if cancel_ev.is_set() or job.cancel_event.is_set():
                        raise RuntimeError("ComfyUI render cancelled")
                    try:
                        raw_msg = ws.recv(timeout=0.1)
                    except TimeoutError:
                        continue
                    except ConnectionClosed:
                        if cancel_ev.is_set() or job.cancel_event.is_set():
                            raise RuntimeError("ComfyUI render cancelled") from None
                        break
                    except OSError:
                        if cancel_ev.is_set() or job.cancel_event.is_set():
                            raise RuntimeError("ComfyUI render cancelled") from None
                        break

                    if isinstance(raw_msg, bytes):
                        if len(raw_msg) > 8:
                            event_type, img_fmt = struct.unpack(">II", raw_msg[:8])
                            if event_type in (1, 2):
                                now = time.monotonic()
                                if (now - last_preview_ts) >= 0.1 or last_preview_ts == 0.0:
                                    img_bytes = raw_msg[8:]
                                    jpeg_b64 = _encode_preview_jpeg_b64(
                                        img_bytes, is_png=(event_type == 2 or img_fmt == 2)
                                    )
                                    if jpeg_b64:
                                        last_preview_ts = now
                                        _emit(
                                            "render.preview",
                                            {
                                                "job_id": req.job_id,
                                                "slot_id": req.slot_id,
                                                "panel_id": req.panel_id,
                                                "page_number": req.page_number,
                                                "preview_b64_jpeg": jpeg_b64,
                                            },
                                        )
                        continue

                    if isinstance(raw_msg, str):
                        try:
                            msg = json.loads(raw_msg)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(msg, dict):
                            continue
                        msg_type = str(msg.get("type") or "")
                        data = msg.get("data") if isinstance(msg.get("data"), dict) else {}
                        msg_pid = str(data.get("prompt_id") or "").strip()
                        if msg_pid and prompt_id and msg_pid != prompt_id:
                            continue

                        if msg_type == "execution_start":
                            _emit(
                                "render.signpost",
                                {
                                    "job_id": req.job_id,
                                    "slot_id": req.slot_id,
                                    "panel_id": req.panel_id,
                                    "page_number": req.page_number,
                                    "step": 0,
                                    "total_steps": eff_steps,
                                    "stage": "generating",
                                    "pct": 5,
                                },
                            )
                        elif msg_type == "progress":
                            val = int(data.get("value") or 0)
                            mx = max(1, int(data.get("max") or eff_steps or 1))
                            pct = min(95, 5 + int(85 * val / mx))
                            _emit(
                                "render.signpost",
                                {
                                    "job_id": req.job_id,
                                    "slot_id": req.slot_id,
                                    "panel_id": req.panel_id,
                                    "page_number": req.page_number,
                                    "step": val,
                                    "total_steps": mx,
                                    "stage": "sampling",
                                    "pct": pct,
                                },
                            )
                        elif msg_type == "executed":
                            out = data.get("output") if isinstance(data.get("output"), dict) else {}
                            imgs = out.get("images") if isinstance(out.get("images"), list) else []
                            if imgs and isinstance(imgs[0], dict):
                                output_descriptor = imgs[0]
                                break
                        elif msg_type == "execution_error":
                            node_type = str(data.get("node_type") or data.get("node_id") or "ComfyUI")
                            exc_msg = str(data.get("exception_message") or data)
                            raise RuntimeError(f"ComfyUI execution error in {node_type}: {exc_msg}")
                        elif msg_type == "execution_interrupted":
                            raise RuntimeError("ComfyUI render cancelled")

                if cancel_ev.is_set() or job.cancel_event.is_set():
                    raise RuntimeError("ComfyUI render cancelled")

                # Query /history/{prompt_id} (also acts as WS-drop fallback)
                history_desc = self._poll_history_for_image(
                    base=base,
                    headers=headers,
                    prompt_id=prompt_id,
                    cancel_ev=cancel_ev,
                    job_cancel_ev=job.cancel_event,
                    deadline=deadline if output_descriptor is None else (time.monotonic() + 2.0),
                    poll_interval=poll_interval,
                    allow_empty=(output_descriptor is not None),
                )
                if history_desc is not None:
                    output_descriptor = history_desc

                if output_descriptor is None:
                    raise RuntimeError(f"ComfyUI timed out waiting for output of prompt {prompt_id}")

                view_params = urllib.parse.urlencode(
                    {
                        "filename": str(output_descriptor.get("filename") or ""),
                        "subfolder": str(output_descriptor.get("subfolder") or ""),
                        "type": str(output_descriptor.get("type") or "output"),
                    }
                )
                raw_img_bytes = _http_bytes(
                    f"{base}/view?{view_params}", headers=headers, timeout=30.0
                )
                if not raw_img_bytes:
                    raise RuntimeError("ComfyUI /view returned empty image payload")

                req.out_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(io.BytesIO(raw_img_bytes)) as im:
                    rgb = im.convert("RGB")
                    try:
                        actual_w, actual_h = rgb.size
                        if actual_w < 64 or actual_h < 64 or actual_w % 64 != 0 or actual_h % 64 != 0:
                            fitted = ImageOps.fit(
                                rgb,
                                (req.width, req.height),
                                method=Image.Resampling.LANCZOS,
                                centering=req.crop_center,
                            )
                            try:
                                actual_w, actual_h = fitted.size
                                fitted.save(req.out_path, format="PNG")
                            finally:
                                fitted.close()
                        else:
                            rgb.save(req.out_path, format="PNG")
                    finally:
                        rgb.close()

                _emit(
                    "render.signpost",
                    {
                        "job_id": req.job_id,
                        "slot_id": req.slot_id,
                        "panel_id": req.panel_id,
                        "page_number": req.page_number,
                        "step": eff_steps,
                        "total_steps": eff_steps,
                        "stage": "image_decoded",
                        "pct": 100,
                    },
                )

                return AdapterRenderResult(
                    render_id=req.render_id,
                    image_path=req.out_path,
                    width=actual_w,
                    height=actual_h,
                    seed=int(knobs["seed"]),
                    engine_id=engine.id,
                    model=chosen_model,
                    sampler=str(knobs["sampler_label"]),
                    steps=eff_steps,
                    cfg_scale=float(knobs["cfg_scale"]),
                    is_inpaint=is_inpaint,
                    elapsed_sec=round(time.time() - t0, 3),
                    metadata={
                        "prompt_id": prompt_id,
                        "comfy_sampler": knobs["comfy_sampler"],
                        "comfy_scheduler": knobs["comfy_scheduler"],
                        "is_masked": bool(getattr(req, "is_masked", False)) if is_inpaint else False,
                    },
                )
            finally:
                with self._jobs_lock:
                    self._jobs.pop(job_key, None)

    def _poll_history_for_image(
        self,
        *,
        base: str,
        headers: dict[str, str],
        prompt_id: str,
        cancel_ev: threading.Event,
        job_cancel_ev: threading.Event,
        deadline: float,
        poll_interval: float,
        allow_empty: bool,
    ) -> dict[str, Any] | None:
        while True:
            if cancel_ev.is_set() or job_cancel_ev.is_set():
                raise RuntimeError("ComfyUI render cancelled")
            try:
                hist = _http_json(
                    "GET",
                    f"{base}/history/{urllib.parse.quote(prompt_id, safe='')}",
                    headers=headers,
                    timeout=5.0,
                )
            except Exception:
                if allow_empty:
                    return None
                hist = {}

            entry = hist.get(prompt_id) if isinstance(hist, dict) else None
            if isinstance(entry, dict):
                status_obj = entry.get("status")
                if isinstance(status_obj, dict) and status_obj.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution failed in history: {status_obj}")
                outputs = entry.get("outputs")
                if isinstance(outputs, dict):
                    for node_out in outputs.values():
                        if isinstance(node_out, dict):
                            imgs = node_out.get("images")
                            if isinstance(imgs, list) and imgs and isinstance(imgs[0], dict):
                                return imgs[0]
            if allow_empty:
                return None
            if time.monotonic() >= deadline:
                return None
            time.sleep(min(0.25, max(0.05, poll_interval)))

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        return self._execute_graph(
            engine=engine,
            req=req,
            emit_event=emit_event,
            is_inpaint=False,
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        # Directive 5: validate mask BEFORE any network call or Protected Node check.
        mask_png_bytes = _validate_and_prepare_mask_bytes(req)
        return self._execute_graph(
            engine=engine,
            req=req,
            emit_event=emit_event,
            is_inpaint=True,
            mask_png_bytes=mask_png_bytes,
        )

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        to_abort: list[_ActiveComfyJob] = []
        with self._jobs_lock:
            for (eid, jid), job in list(self._jobs.items()):
                if eid == engine_id and (job_id is None or jid == job_id):
                    job.cancel_event.set()
                    for ev in job.extra_cancel_events:
                        ev.set()
                    to_abort.append(job)

        for job in to_abort:
            if job.ws is not None:
                try:
                    job.ws.close()
                except Exception:
                    pass

        if not to_abort:
            return 0

        def _send_interrupt(target: _ActiveComfyJob) -> None:
            try:
                payload = {"prompt_id": target.prompt_id} if target.prompt_id else {}
                _http_json(
                    "POST",
                    f"{target.base_url}/interrupt",
                    headers={**target.headers, "Content-Type": "application/json"},
                    payload=payload,
                    timeout=0.3,
                )
            except Exception:
                pass

        threads: list[threading.Thread] = []
        for job in to_abort:
            t = threading.Thread(target=_send_interrupt, args=(job,), daemon=True)
            t.start()
            threads.append(t)
        # Bound wait strictly under 50ms while allowing localhost /interrupt to complete synchronously.
        deadline = time.monotonic() + 0.025
        for t in threads:
            rem = deadline - time.monotonic()
            if rem > 0:
                t.join(timeout=rem)

        return len(to_abort)


def _encode_preview_jpeg_b64(img_bytes: bytes, *, is_png: bool = False) -> str | None:
    if not img_bytes:
        return None
    if not is_png and img_bytes.startswith(b"\xff\xd8"):
        return base64.b64encode(img_bytes).decode("ascii")
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB")
            try:
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=80)
                return base64.b64encode(buf.getvalue()).decode("ascii")
            finally:
                rgb.close()
    except Exception:
        return None
