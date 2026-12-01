"""Clean-room model lifecycle manager: browse, load, unload, and download for image & writer engines."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from uuid import uuid4

from panelpress.adapters.drawthings_client import (
    discover_drawthings_http_url,
)
from panelpress.adapters.drawthings_grpc import (
    discover_drawthings_grpc_endpoint,
    files_exist_on_drawthings_grpc,
    invalidate_drawthings_grpc_cache,
    is_video_model_spec,
    upload_file_to_drawthings_grpc,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
from panelpress.config import ConfigManager
from panelpress.json_utils import sanitize_for_json
from panelpress.models import (
    EngineConfig,
    EngineModelDownloadRequest,
    EngineModelLoadRequest,
    EngineModelUnloadRequest,
    ProjectPatchRequest,
    utc_now_iso,
)
from panelpress.project_store import ProjectStore
from panelpress.sse import SSEBus

DRAWTHINGS_CATALOG_URL = "https://static.drawthings.ai/models.json"
_CATALOG_TTL_SEC = 900.0
_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: dict[str, Any] = {"ts": 0.0, "items": None}

_DOWNLOADS_LOCK = threading.Lock()
_ACTIVE_DOWNLOADS: dict[str, dict[str, Any]] = {}

CURATED_DRAWTHINGS_CATALOG: list[dict[str, Any]] = [
    {
        "file": "nova_anime_xl_il_v6_q8p.ckpt",
        "name": "Nova Anime XL (Illustrious v6 Q8p)",
        "family": "sdxl",
        "version": "sdxl_base_v0.9",
        "size_gb": 3.5,
        "ram_gb": 8.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/nova_anime_xl_il_v6_q8p.ckpt",
        "default_steps": 24,
        "default_cfg": 6.5,
        "default_sampler": "DPM++ 2M AYS",
        "description": "Illustrious SDXL anime/comic checkpoint quantized for Apple Silicon.",
    },
    {
        "file": "juggernaut_xl_ragnarok_f16.ckpt",
        "name": "Juggernaut XL Ragnarok (FP16)",
        "family": "sdxl",
        "version": "sdxl_base_v0.9",
        "size_gb": 6.5,
        "ram_gb": 12.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/juggernaut_xl_ragnarok_f16.ckpt",
        "default_steps": 28,
        "default_cfg": 6.0,
        "default_sampler": "DPM++ 2M Karras",
        "description": "Versatile SDXL comic and cinematic illustration checkpoint.",
    },
    {
        "file": "pony_diffusion_v6_xl_q8p.ckpt",
        "name": "Pony Diffusion V6 XL (Q8p)",
        "family": "sdxl",
        "version": "sdxl_base_v0.9",
        "size_gb": 3.5,
        "ram_gb": 8.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/pony_diffusion_v6_xl_q8p.ckpt",
        "default_steps": 26,
        "default_cfg": 7.0,
        "default_sampler": "Euler A",
        "description": "Expressive anime & stylized character SDXL checkpoint.",
    },
    {
        "file": "flux_1_dev_q8p.ckpt",
        "name": "FLUX.1 [dev] (Q8p)",
        "family": "flux",
        "version": "flux1",
        "size_gb": 11.9,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/flux_1_dev_q8p.ckpt",
        "default_steps": 24,
        "default_cfg": 3.5,
        "default_sampler": "Euler A Trailing",
        "description": "High-detail FLUX.1 dev diffusion transformer.",
    },
    {
        "file": "flux_1_schnell_q8p.ckpt",
        "name": "FLUX.1 [schnell] (Q8p)",
        "family": "flux",
        "version": "flux1",
        "size_gb": 11.9,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/flux_1_schnell_q8p.ckpt",
        "default_steps": 4,
        "default_cfg": 1.0,
        "default_sampler": "Euler A Trailing",
        "description": "4-step fast FLUX.1 schnell checkpoint.",
    },
    {
        "file": "flux_1_kontext_dev_q8p.ckpt",
        "name": "FLUX.1 Kontext [dev] (Q8p)",
        "family": "kontext",
        "version": "flux1",
        "size_gb": 11.9,
        "ram_gb": 20.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/flux_1_kontext_dev_q8p.ckpt",
        "default_steps": 24,
        "default_cfg": 2.5,
        "default_sampler": "Euler A Trailing",
        "description": "Reference-conditioned identity & scene editing checkpoint.",
    },
    {
        "file": "qwen_image_2.1_turbo_q8p.ckpt",
        "name": "Qwen Image 2.1 Turbo (Q8p)",
        "family": "qwen",
        "version": "qwen_image",
        "size_gb": 10.5,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/qwen_image_2.1_turbo_q8p.ckpt",
        "default_steps": 8,
        "default_cfg": 1.5,
        "default_sampler": "Euler A Trailing",
        "description": "Multi-reference cast identity consistency model.",
    },
    {
        "file": "z_image_turbo_1.0_q8p.ckpt",
        "name": "Z-Image Turbo 1.0 (Q8p)",
        "family": "z_image",
        "version": "z_image",
        "size_gb": 6.4,
        "ram_gb": 12.0,
        "media_type": "image",
        "download_url": "https://static.drawthings.ai/z_image_turbo_1.0_q8p.ckpt",
        "default_steps": 8,
        "default_cfg": 1.0,
        "default_sampler": "Euler A Trailing",
        "description": "Fast high-sharpness environment & scene renderer.",
    },
]


def validate_model_filename(raw: str) -> str:
    """Validate a model identifier/filename, rejecting traversal or control chars."""
    if not isinstance(raw, str):
        raise ValueError("Model name must be a string")
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 240:
        raise ValueError("Model name must be 1..240 characters")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Unsafe model filename {raw!r}: path separators and '..' are forbidden")
    if any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("Model name contains illegal control characters")
    return cleaned


def validate_download_url(url: str) -> str:
    """Ensure download URLs use https:// (or localhost http:// for local testing)."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("Download URL cannot be empty")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return cleaned
    if scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        return cleaned
    raise ValueError(
        f"Download URL must use https:// (or http://localhost for local tests), got {url!r}"
    )


def classify_model_family(filename: str, version: str = "") -> str:
    low = f"{filename} {version}".lower()
    if is_video_model_spec({"file": filename, "version": version}):
        return "video"
    if "kontext" in low:
        return "kontext"
    if "qwen" in low:
        return "qwen"
    if "z_image" in low or "z-image" in low or "zimage" in low:
        return "z_image"
    if "flux" in low:
        return "flux"
    if "xl" in low or "illustrious" in low or "pony" in low or "sdxl" in low:
        return "sdxl"
    if "sd1" in low or "v1-" in low or "v1." in low:
        return "sd15"
    return "other"


def _normalize_catalog_entry(raw: dict[str, Any]) -> dict[str, Any] | None:
    file_name = str(raw.get("file") or "").strip()
    if not file_name:
        return None
    try:
        file_name = validate_model_filename(file_name)
    except ValueError:
        return None
    version = str(raw.get("version") or "").strip()
    media_type = str(
        raw.get("media_type") or ("video" if is_video_model_spec(raw) else "image")
    ).lower()
    family = str(raw.get("family") or classify_model_family(file_name, version))
    dl_url = str(raw.get("download_url") or raw.get("url") or "").strip()
    if not dl_url:
        dl_url = f"https://static.drawthings.ai/{urllib.parse.quote(file_name)}"
    return {
        "file": file_name,
        "name": str(raw.get("name") or file_name),
        "family": family,
        "version": version,
        "size_gb": raw.get("size_gb"),
        "ram_gb": raw.get("ram_gb"),
        "media_type": media_type,
        "download_url": dl_url,
        "default_steps": raw.get("default_steps"),
        "default_cfg": raw.get("default_cfg"),
        "default_sampler": raw.get("default_sampler"),
        "description": str(raw.get("description") or ""),
    }


def fetch_drawthings_catalog(
    *,
    refresh: bool = False,
    timeout: float = 4.0,
) -> list[dict[str, Any]]:
    """Fetch official Draw Things catalog with TTL cache and curated clean-room fallback."""
    now = time.monotonic()
    with _CATALOG_LOCK:
        cached_items = _CATALOG_CACHE.get("items")
        cached_ts = float(_CATALOG_CACHE.get("ts") or 0.0)
        if not refresh and isinstance(cached_items, list) and (now - cached_ts) < _CATALOG_TTL_SEC:
            return [dict(item) for item in cached_items]

    items: list[dict[str, Any]] | None = None
    if os.environ.get("PANELPRESS_DISABLE_REMOTE_CATALOG", "").strip() != "1":
        try:
            req = urllib.request.Request(
                DRAWTHINGS_CATALOG_URL,
                headers={"Accept": "application/json", "User-Agent": "PanelPress/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
            if isinstance(raw_data, list):
                normalized: list[dict[str, Any]] = []
                seen_files: set[str] = set()
                for entry in raw_data:
                    if not isinstance(entry, dict):
                        continue
                    norm = _normalize_catalog_entry(entry)
                    if norm and norm["file"] not in seen_files:
                        seen_files.add(norm["file"])
                        normalized.append(norm)
                if normalized:
                    items = normalized
        except Exception:
            items = None

    if items is None:
        items = [dict(item) for item in CURATED_DRAWTHINGS_CATALOG]

    with _CATALOG_LOCK:
        _CATALOG_CACHE["ts"] = now
        _CATALOG_CACHE["items"] = items
    return [dict(item) for item in items]


def _node_agent_url(engine: EngineConfig) -> str | None:
    raw = str((engine.extra or {}).get("node_agent_url") or "").strip().rstrip("/")
    if not raw:
        return None
    if raw.startswith("http://") or raw.startswith("https://"):
        return raw
    return None


def _node_agent_headers(engine: EngineConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    token_env = str((engine.extra or {}).get("node_agent_token_env") or "PANELPRESS_NODE_AGENT_TOKEN").strip()
    token = (os.environ.get(token_env) or "").strip() if token_env else ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _node_agent_request(
    engine: EngineConfig,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    base = _node_agent_url(engine)
    if not base:
        raise RuntimeError("node_agent_url is not configured")
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        method=method,
        headers=_node_agent_headers(engine),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        parsed = json.loads(raw) if raw else {}
        return parsed if isinstance(parsed, dict) else {"ok": True}


def get_active_downloads(engine_id: str | None = None) -> list[dict[str, Any]]:
    with _DOWNLOADS_LOCK:
        vals = [
            dict(v)
            for v in _ACTIVE_DOWNLOADS.values()
            if engine_id is None or v.get("engine_id") == engine_id
        ]
    vals.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    return sanitize_for_json(vals[:20])


def _update_download_job(
    job_id: str,
    *,
    engine_id: str,
    model: str,
    status: str,
    bytes_done: int = 0,
    bytes_total: int = 0,
    message: str = "",
    sse_bus: SSEBus | None = None,
) -> dict[str, Any]:
    pct = (
        max(0, min(100, int(round((bytes_done / float(bytes_total)) * 100))))
        if bytes_total > 0
        else (100 if status == "completed" else 0)
    )
    entry = {
        "job_id": job_id,
        "engine_id": engine_id,
        "model": model,
        "status": status,
        "bytes_done": int(bytes_done),
        "bytes_total": int(bytes_total),
        "pct": pct,
        "message": message,
        "updated_at": utc_now_iso(),
    }
    with _DOWNLOADS_LOCK:
        _ACTIVE_DOWNLOADS[job_id] = entry
        if len(_ACTIVE_DOWNLOADS) > 100:
            oldest = sorted(_ACTIVE_DOWNLOADS.items(), key=lambda kv: str(kv[1].get("updated_at") or ""))
            for k, _ in oldest[:-50]:
                _ACTIVE_DOWNLOADS.pop(k, None)
    if sse_bus is not None:
        sse_bus.publish_all("engine.model_download", entry)
    return entry


def _enforce_protected_node_for_model_op(
    engine: EngineConfig,
    *,
    registry: EngineRegistry,
    sse_bus: SSEBus,
    model_name: str,
    panel_id: str,
    job_id: str | None = None,
) -> None:
    if engine.guard_policy is None:
        return
    gate = registry.approval_gate
    cached = registry.cached_probe(engine)
    eval_res = gate.evaluate_node_eligibility(
        engine,
        model_name=model_name,
        probe_result=cached if cached.status != "unknown" else None,
        wedged_state=registry.get_wedged_state(engine.id),
        force_refresh=True,
    )
    if not eval_res.eligible:
        raise HeadroomIneligibleError(eval_res.reason, engine_id=engine.id, headroom=eval_res)
    if engine.guard_policy.require_human_approval and not gate.is_approved(
        engine, panel_id=panel_id, job_id=job_id
    ):
        app_state = gate.get_approval_state(engine)
        reason = f"{engine.name} requires human approval for model operation on {model_name}."
        sse_bus.publish_all(
            "engine.approval_required",
            {
                "engine_id": engine.id,
                "scope": "panel",
                "job_id": job_id,
                "panel_id": panel_id,
                "reason": reason,
            },
        )
        raise ApprovalRequiredError(
            reason,
            engine_id=engine.id,
            scope="panel",
            job_id=job_id,
            panel_id=panel_id,
            reason=reason,
            headroom=eval_res,
            approval=app_state,
        )


def list_engine_models(
    engine: EngineConfig,
    *,
    registry: EngineRegistry,
    include_catalog: bool = True,
    include_video: bool = False,
    refresh_catalog: bool = False,
) -> dict[str, Any]:
    """Browse installed models (from Echo/probe/node_agent) merged with Draw Things catalog."""
    probe_res = registry.cached_probe(engine)
    if probe_res.status == "unknown" and engine.enabled:
        try:
            probe_res = registry.probe(engine)
        except Exception:
            pass

    active_model = str(probe_res.active_model or engine.default_model or "").strip() or None
    entries_by_file: dict[str, dict[str, Any]] = {}

    # 1. From probe inventory (`draw_things_grpc` Echo override + files)
    inv = probe_res.inventory or {}
    for m in inv.get("models") or []:
        if not isinstance(m, dict):
            continue
        fname = str(m.get("file") or m.get("name") or "").strip()
        if not fname:
            continue
        is_vid = is_video_model_spec(m) or is_video_model_spec(fname)
        entries_by_file[fname] = {
            "file": fname,
            "name": str(m.get("name") or fname),
            "family": classify_model_family(fname, str(m.get("version") or "")),
            "version": str(m.get("version") or ""),
            "media_type": "video" if is_vid else "image",
            "installed": True,
            "loaded": fname == active_model,
            "source": "installed",
            "size_gb": m.get("size_gb"),
            "ram_gb": m.get("ram_gb"),
            "download_url": None,
            "default_steps": m.get("default_steps"),
            "default_cfg": m.get("default_cfg"),
            "default_sampler": m.get("default_sampler"),
            "description": "",
        }

    for fname in list(inv.get("files") or []) + list(probe_res.models or []):
        fs = str(fname or "").strip()
        if not fs or fs in entries_by_file:
            continue
        if engine.adapter == "draw_things_grpc" and not (
            fs.lower().endswith(".ckpt") or fs.lower().endswith(".ckpt-tensordata")
        ):
            continue
        is_vid = is_video_model_spec(fs)
        entries_by_file[fs] = {
            "file": fs,
            "name": fs,
            "family": classify_model_family(fs),
            "version": "",
            "media_type": "video" if is_vid else "image",
            "installed": True,
            "loaded": fs == active_model,
            "source": "installed",
            "size_gb": None,
            "ram_gb": None,
            "download_url": None,
            "description": "",
        }

    # 2. Optional node_agent installed inventory
    agent_url = _node_agent_url(engine)
    if agent_url:
        try:
            agent_resp = _node_agent_request(engine, "/models/list", timeout=3.0)
            for item in agent_resp.get("models") or []:
                if not isinstance(item, dict):
                    continue
                fs = str(item.get("file") or "").strip()
                if not fs:
                    continue
                is_vid = is_video_model_spec(fs)
                existing = entries_by_file.get(fs)
                size_bytes = item.get("size_bytes")
                size_gb = round(float(size_bytes) / (1024**3), 2) if isinstance(size_bytes, (int, float)) else None
                if existing is None:
                    entries_by_file[fs] = {
                        "file": fs,
                        "name": fs,
                        "family": classify_model_family(fs),
                        "version": "",
                        "media_type": "video" if is_vid else "image",
                        "installed": True,
                        "loaded": fs == active_model,
                        "source": "installed",
                        "size_gb": size_gb,
                        "ram_gb": None,
                        "download_url": None,
                        "description": "",
                    }
                elif existing.get("size_gb") is None and size_gb is not None:
                    existing["size_gb"] = size_gb
        except Exception:
            pass

    # 3. Merge official/curated Draw Things catalog
    catalog_count = 0
    if include_catalog and engine.adapter == "draw_things_grpc":
        catalog = fetch_drawthings_catalog(refresh=refresh_catalog)
        for cat in catalog:
            fs = str(cat.get("file") or "").strip()
            if not fs:
                continue
            catalog_count += 1
            if fs in entries_by_file:
                ex = entries_by_file[fs]
                ex["source"] = "both"
                for k in ("name", "family", "version", "size_gb", "ram_gb", "download_url", "default_steps", "default_cfg", "default_sampler", "description"):
                    if not ex.get(k) and cat.get(k) is not None:
                        ex[k] = cat[k]
            else:
                entries_by_file[fs] = {
                    **cat,
                    "installed": False,
                    "loaded": fs == active_model,
                    "source": "catalog",
                }

    models_list = [
        item
        for item in entries_by_file.values()
        if include_video or item.get("media_type") != "video"
    ]
    models_list.sort(
        key=lambda m: (
            0 if m.get("loaded") else (1 if m.get("installed") else 2),
            str(m.get("name") or m.get("file") or "").lower(),
        )
    )
    installed_count = sum(1 for m in models_list if m.get("installed"))

    return sanitize_for_json(
        {
            "ok": True,
            "engine_id": engine.id,
            "adapter": engine.adapter,
            "status": probe_res.status,
            "online": probe_res.online,
            "active_model": active_model,
            "default_model": engine.default_model,
            "node_agent_configured": bool(agent_url),
            "installed_count": installed_count,
            "catalog_count": catalog_count,
            "models": models_list,
            "active_downloads": get_active_downloads(engine.id),
        }
    )


def load_engine_model(
    engine: EngineConfig,
    req: EngineModelLoadRequest,
    *,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
    project_store: ProjectStore | None = None,
) -> dict[str, Any]:
    """Select/load a model checkpoint on an engine and optionally sync project/slot overrides."""
    model_name = validate_model_filename(req.model)
    if engine.adapter == "draw_things_grpc" and is_video_model_spec(model_name):
        raise ValueError(f"Video checkpoints are not permitted for still comic panels: {model_name!r}")

    _enforce_protected_node_for_model_op(
        engine,
        registry=registry,
        sse_bus=sse_bus,
        model_name=model_name,
        panel_id=f"model_load:{model_name}",
    )

    if req.persist_default:
        config_manager.patch_engine(engine.id, {"default_model": model_name})
        updated_eng = config_manager.get_engine(engine.id) or engine
    else:
        updated_eng = engine

    load_mode = "configured_default"
    note = ""
    if req.prewarm and updated_eng.adapter == "draw_things_grpc":
        agent_url = _node_agent_url(updated_eng)
        if agent_url:
            try:
                _node_agent_request(
                    updated_eng,
                    "/models/load",
                    method="POST",
                    payload={"model": model_name},
                    timeout=10.0,
                )
                load_mode = "node_agent_loaded"
            except Exception as exc:
                note = f"node_agent load failed ({exc}); configured default for next render."
        if load_mode == "configured_default":
            try:
                http_url = discover_drawthings_http_url(updated_eng.endpoint, engine=updated_eng)
                http_req = urllib.request.Request(
                    f"{http_url}/sdapi/v1/options",
                    data=json.dumps({"sd_model_checkpoint": model_name, "model": model_name}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(http_req, timeout=8.0):
                    load_mode = "http_preloaded"
            except Exception:
                try:
                    ep = discover_drawthings_grpc_endpoint("auto", engine=updated_eng, timeout=1.5)
                    ep_host = str(ep.get("host") or "")
                    ep_port = int(ep.get("port") or 7859)
                    use_tls = ep.get("transport", "tls") == "tls"
                    secret = (
                        (os.environ.get(updated_eng.secret_env) or "").strip()
                        if updated_eng.secret_env
                        else None
                    )
                    exists = files_exist_on_drawthings_grpc(
                        ep_host, ep_port, [model_name], shared_secret=secret, use_tls=use_tls, timeout=3.0
                    )
                    if exists.get(model_name):
                        load_mode = "grpc_configured_on_next_render"
                    else:
                        load_mode = "grpc_pending_download"
                        note = f"Model {model_name!r} was not reported in remote FilesExist yet."
                except Exception:
                    load_mode = "grpc_configured_on_next_render"

    cached = registry.cached_probe(updated_eng)
    cached.active_model = model_name
    if model_name not in cached.models:
        cached.models = [model_name, *cached.models]
    with registry._lock:  # update cached active_model consistently
        registry._probe_cache[updated_eng.id] = cached

    if req.project_slug and project_store is not None:
        if req.slot_id and req.page_number is not None:
            project_store.update_slot_fields(
                req.project_slug,
                req.slot_id,
                {"model_override": model_name},
                page_number=req.page_number,
            )
        else:
            project_store.patch_project(
                req.project_slug,
                ProjectPatchRequest(default_image_engine_id=updated_eng.id),
            )

    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": updated_eng.id,
            "status": cached.status,
            "active_model": model_name,
            "summary": f"{updated_eng.name} model set to {model_name} ({load_mode})",
        },
    )
    return sanitize_for_json(
        {
            "ok": True,
            "engine_id": updated_eng.id,
            "model": model_name,
            "load_mode": load_mode,
            "persisted_default": req.persist_default,
            "note": note,
        }
    )


def unload_engine_model(
    engine: EngineConfig,
    req: EngineModelUnloadRequest,
    *,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
) -> dict[str, Any]:
    """Attempt live memory unload via node_agent / HTTP API, and clear active model state."""
    unload_mode = "cleared_selection_only"
    note = ""

    if engine.adapter == "draw_things_grpc":
        agent_url = _node_agent_url(engine)
        if agent_url:
            try:
                agent_res = _node_agent_request(
                    engine,
                    "/models/unload",
                    method="POST",
                    payload={"reason": req.reason or "PanelPress unload request"},
                    timeout=15.0,
                )
                unload_mode = str(agent_res.get("mode") or "node_agent_unloaded")
                note = str(agent_res.get("note") or "")
            except Exception as exc:
                note = f"node_agent unload failed ({exc}); cleared selection locally."

        if unload_mode == "cleared_selection_only":
            try:
                http_url = discover_drawthings_http_url(engine.endpoint, engine=engine)
                http_req = urllib.request.Request(
                    f"{http_url}/sdapi/v1/unload-checkpoint",
                    data=b"{}",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(http_req, timeout=8.0):
                    unload_mode = "http_unloaded"
            except Exception:
                if not note:
                    note = (
                        "Draw Things gRPC does not expose a native remote memory-evict RPC; "
                        "cleared active model selection. Configure node_agent_url to recycle headless gRPCServerCLI."
                    )
    elif engine.adapter == "ollama" and engine.endpoint:
        cached_model = registry.cached_probe(engine).active_model or engine.default_model
        if cached_model:
            try:
                http_req = urllib.request.Request(
                    f"{engine.endpoint.rstrip('/')}/api/generate",
                    data=json.dumps({"model": cached_model, "keep_alive": 0}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(http_req, timeout=8.0):
                    unload_mode = "ollama_unloaded"
            except Exception as exc:
                note = f"Ollama keep_alive=0 request failed ({exc}); cleared selection locally."

    if req.clear_default:
        config_manager.patch_engine(engine.id, {"default_model": None})

    cached = registry.cached_probe(engine)
    cached.active_model = None
    with registry._lock:
        registry._probe_cache[engine.id] = cached

    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": engine.id,
            "status": cached.status,
            "active_model": None,
            "summary": f"{engine.name} model unloaded ({unload_mode})",
        },
    )
    return sanitize_for_json(
        {
            "ok": True,
            "engine_id": engine.id,
            "unload_mode": unload_mode,
            "cleared_default": req.clear_default,
            "note": note,
        }
    )


def _stream_download_to_path(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None,
    on_progress: Any,
    timeout: float = 1800.0,
) -> tuple[str, int]:
    req = urllib.request.Request(url, headers={"User-Agent": "PanelPress/1.0"})
    hasher = hashlib.sha256()
    bytes_done = 0
    last_emit = 0.0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_len = resp.headers.get("Content-Length")
        bytes_total = int(raw_len) if raw_len and raw_len.isdigit() else 0
        with dest_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                hasher.update(chunk)
                bytes_done += len(chunk)
                now = time.monotonic()
                if (now - last_emit) >= 0.25 or (bytes_total and bytes_done >= bytes_total):
                    last_emit = now
                    on_progress(bytes_done, bytes_total)
    digest_hex = hasher.hexdigest().lower()
    if expected_sha256:
        clean_expected = expected_sha256.strip().lower()
        if digest_hex != clean_expected:
            raise ValueError(
                f"SHA-256 mismatch for {dest_path.name}: expected {clean_expected}, got {digest_hex}"
            )
    return digest_hex, bytes_done


def _run_download_job(
    *,
    job_id: str,
    engine: EngineConfig,
    filename: str,
    download_url: str,
    sha256: str | None,
    set_as_default: bool,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
) -> dict[str, Any]:
    _update_download_job(
        job_id,
        engine_id=engine.id,
        model=filename,
        status="started",
        message=f"Starting download of {filename}",
        sse_bus=sse_bus,
    )
    try:
        agent_url = _node_agent_url(engine)
        if agent_url:
            _update_download_job(
                job_id,
                engine_id=engine.id,
                model=filename,
                status="downloading",
                message=f"Node agent downloading {filename}",
                sse_bus=sse_bus,
            )
            agent_res = _node_agent_request(
                engine,
                "/models/download",
                method="POST",
                payload={
                    "filename": filename,
                    "url": download_url,
                    "sha256": sha256,
                },
                timeout=1800.0,
            )
            bytes_total = int(agent_res.get("bytes") or 0)
            invalidate_drawthings_grpc_cache(engine.id)
            if set_as_default:
                config_manager.patch_engine(engine.id, {"default_model": filename})
            registry.remove_cached_probe(engine.id)
            _update_download_job(
                job_id,
                engine_id=engine.id,
                model=filename,
                status="completed",
                bytes_done=bytes_total,
                bytes_total=bytes_total,
                message=f"Downloaded {filename} via node agent",
                sse_bus=sse_bus,
            )
            return {
                "ok": True,
                "job_id": job_id,
                "engine_id": engine.id,
                "model": filename,
                "via": "node_agent",
                "bytes": bytes_total,
                "sha256": agent_res.get("sha256"),
                "set_as_default": set_as_default,
            }

        with tempfile.TemporaryDirectory(prefix="panelpress-dl-") as tmp_dir:
            tmp_file = Path(tmp_dir) / filename
            digest_hex, bytes_done = _stream_download_to_path(
                download_url,
                tmp_file,
                expected_sha256=sha256,
                on_progress=lambda done, total: _update_download_job(
                    job_id,
                    engine_id=engine.id,
                    model=filename,
                    status="downloading",
                    bytes_done=done,
                    bytes_total=total,
                    message=f"Downloading {filename}",
                    sse_bus=sse_bus,
                ),
            )
            _update_download_job(
                job_id,
                engine_id=engine.id,
                model=filename,
                status="uploading",
                bytes_done=0,
                bytes_total=bytes_done,
                message=f"Streaming {filename} to Draw Things gRPC",
                sse_bus=sse_bus,
            )
            upload_res = upload_file_to_drawthings_grpc(
                tmp_file,
                remote_filename=filename,
                engine=engine,
                progress_cb=lambda sent, total: _update_download_job(
                    job_id,
                    engine_id=engine.id,
                    model=filename,
                    status="uploading",
                    bytes_done=sent,
                    bytes_total=total,
                    message=f"Uploading {filename} to Draw Things",
                    sse_bus=sse_bus,
                ),
            )
        invalidate_drawthings_grpc_cache(engine.id)
        if set_as_default:
            config_manager.patch_engine(engine.id, {"default_model": filename})
        registry.remove_cached_probe(engine.id)
        _update_download_job(
            job_id,
            engine_id=engine.id,
            model=filename,
            status="completed",
            bytes_done=bytes_done,
            bytes_total=bytes_done,
            message=f"Installed {filename} via Draw Things UploadFile",
            sse_bus=sse_bus,
        )
        return {
            "ok": True,
            "job_id": job_id,
            "engine_id": engine.id,
            "model": filename,
            "via": "grpc_upload",
            "bytes": bytes_done,
            "sha256": digest_hex,
            "upload": upload_res,
            "set_as_default": set_as_default,
        }
    except Exception as exc:
        _update_download_job(
            job_id,
            engine_id=engine.id,
            model=filename,
            status="failed",
            message=str(exc),
            sse_bus=sse_bus,
        )
        raise


def download_engine_model(
    engine: EngineConfig,
    req: EngineModelDownloadRequest,
    *,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
) -> dict[str, Any]:
    """Download a model checkpoint to the engine (via node_agent or gRPC UploadFile)."""
    if engine.adapter != "draw_things_grpc":
        raise ValueError(
            f"Remote model download is only supported for 'draw_things_grpc' engines, got {engine.adapter!r}"
        )

    filename = validate_model_filename(req.model)
    if not (filename.endswith(".ckpt") or filename.endswith(".ckpt-tensordata")):
        raise ValueError(
            f"Draw Things checkpoints must end with .ckpt or .ckpt-tensordata, got {filename!r}"
        )
    if is_video_model_spec(filename):
        raise ValueError(f"Video checkpoints are not permitted for still comic panels: {filename!r}")

    job_id = f"dl_{uuid4().hex[:10]}"
    _enforce_protected_node_for_model_op(
        engine,
        registry=registry,
        sse_bus=sse_bus,
        model_name=filename,
        panel_id=f"model_download:{filename}",
        job_id=job_id,
    )

    resolved_url = (req.download_url or "").strip()
    if not resolved_url:
        catalog = fetch_drawthings_catalog()
        match = next(
            (
                item
                for item in catalog
                if item.get("file") == filename or item.get("name") == filename
            ),
            None,
        )
        if match and match.get("download_url"):
            resolved_url = str(match["download_url"])
    if not resolved_url:
        raise ValueError(
            f"No download_url provided and {filename!r} was not found in the Draw Things catalog"
        )
    validated_url = validate_download_url(resolved_url)

    if req.async_download:
        _update_download_job(
            job_id,
            engine_id=engine.id,
            model=filename,
            status="started",
            message=f"Queued download of {filename}",
            sse_bus=sse_bus,
        )

        def _bg() -> None:
            try:
                _run_download_job(
                    job_id=job_id,
                    engine=engine,
                    filename=filename,
                    download_url=validated_url,
                    sha256=req.sha256,
                    set_as_default=req.set_as_default,
                    config_manager=config_manager,
                    registry=registry,
                    sse_bus=sse_bus,
                )
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()
        return sanitize_for_json(
            {
                "ok": True,
                "queued": True,
                "job_id": job_id,
                "engine_id": engine.id,
                "model": filename,
                "status": "started",
            }
        )

    res = _run_download_job(
        job_id=job_id,
        engine=engine,
        filename=filename,
        download_url=validated_url,
        sha256=req.sha256,
        set_as_default=req.set_as_default,
        config_manager=config_manager,
        registry=registry,
        sse_bus=sse_bus,
    )
    return sanitize_for_json(res)
