"""Unified-memory Art/Brain handoff orchestration for Apple Silicon workstations."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from panelpress.adapters.mlx_local import is_apple_silicon
from panelpress.adapters.writer import discover_lmstudio, is_embedding_model_id
from panelpress.approval_gate import clear_headroom_cache
from panelpress.models import EngineConfig

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_COORDINATED_IMAGE_ADAPTERS: frozenset[str] = frozenset({"draw_things_grpc", "comfyui"})
_PEER_MEMORY_ADAPTERS: frozenset[str] = frozenset({"lm_studio", "ollama", "mlx_local", "qwen3_tts"})

_BATCH_LOCK = threading.RLock()
_BATCH_DEPTH = 0
_BATCH_PREPARED_TARGETS: set[str] = set()


def _extract_host(endpoint: str | None) -> str | None:
    raw = str(endpoint or "").strip()
    if not raw:
        return None
    if raw.lower().startswith("local://"):
        return "local"
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"tcp://{raw}")
    host = (parsed.hostname or "").strip().lower()
    return host or None


def is_loopback_endpoint(endpoint: str | None) -> bool:
    host = _extract_host(endpoint)
    return host is None or host in _LOOPBACK_HOSTS or host == "local"


def is_same_local_host(image_endpoint: str | None, peer_endpoint: str | None) -> bool:
    """Return True when peer_endpoint shares the same physical host as image_endpoint."""
    host_a = _extract_host(image_endpoint)
    host_b = _extract_host(peer_endpoint)
    if host_b == "local":
        return host_a is None or host_a in _LOOPBACK_HOSTS
    if (host_a is None or host_a in _LOOPBACK_HOSTS) and (
        host_b is None or host_b in _LOOPBACK_HOSTS
    ):
        return True
    return bool(host_a and host_b and host_a == host_b)


def should_coordinate_unified_memory(target_engine: EngineConfig) -> bool:
    """Return True when image rendering on target_engine should evict co-resident local LLMs/TTS."""
    if target_engine.adapter not in _COORDINATED_IMAGE_ADAPTERS:
        return False
    extra = target_engine.extra or {}
    explicit = extra.get("coordinate_local_llm_unload")
    if isinstance(explicit, bool):
        return explicit
    return is_apple_silicon() and is_loopback_endpoint(target_engine.endpoint)


def invalidate_unified_memory_handoff() -> None:
    """Mark any active art batch as needing fresh peer eviction before the next image render."""
    with _BATCH_LOCK:
        _BATCH_PREPARED_TARGETS.clear()


@contextmanager
def unified_memory_art_batch() -> Iterator[None]:
    """Scope back-to-back local image renders so peer eviction runs once on entry."""
    global _BATCH_DEPTH
    with _BATCH_LOCK:
        _BATCH_DEPTH += 1
        if _BATCH_DEPTH == 1:
            _BATCH_PREPARED_TARGETS.clear()
    try:
        yield
    finally:
        with _BATCH_LOCK:
            _BATCH_DEPTH = max(0, _BATCH_DEPTH - 1)
            if _BATCH_DEPTH == 0:
                _BATCH_PREPARED_TARGETS.clear()


def _unload_lmstudio_peer(
    engine: EngineConfig,
    *,
    timeout: float = 10.0,
) -> tuple[list[str], list[str]]:
    base_ep = (engine.endpoint or "http://127.0.0.1:1234").strip() or "http://127.0.0.1:1234"
    info = discover_lmstudio(timeout=min(1.5, float(timeout)), urls=[base_ep], allow_tailscale=False)
    if not info.get("up") or not info.get("url"):
        return [], []
    base_url = str(info["url"]).rstrip("/")
    inst_map: dict[str, list[str]] = dict(info.get("loaded_instance_ids") or {})
    evict_ids: list[str] = []
    for loaded_mid, inst_list in inst_map.items():
        if is_embedding_model_id(loaded_mid):
            continue
        for inst_id in inst_list:
            if inst_id and inst_id not in evict_ids:
                evict_ids.append(inst_id)

    unloaded: list[str] = []
    errors: list[str] = []
    for inst_id in evict_ids:
        req = urllib.request.Request(
            f"{base_url}/api/v1/models/unload",
            data=json.dumps({"instance_id": inst_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(1.0, float(timeout))) as resp:
                resp.read()
            unloaded.append(inst_id)
        except urllib.error.HTTPError as http_err:
            http_err.close()
            errors.append(f"{engine.id}:{inst_id}: HTTP {http_err.code}")
        except Exception as exc:
            errors.append(f"{engine.id}:{inst_id}: {exc}")
    return unloaded, errors


def _unload_ollama_peer(
    engine: EngineConfig,
    *,
    timeout: float = 10.0,
) -> tuple[list[str], list[str]]:
    base_url = (engine.endpoint or "http://127.0.0.1:11434").strip().rstrip("/")
    if not base_url:
        return [], []
    ps_req = urllib.request.Request(
        f"{base_url}/api/ps",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(ps_req, timeout=min(1.5, float(timeout))) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return [], []

    rows = payload.get("models") if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        return [], []

    unloaded: list[str] = []
    errors: list[str] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        model_name = str(item.get("name") or item.get("model") or "").strip()
        if not model_name:
            continue
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(1.0, float(timeout))) as resp:
                resp.read()
            unloaded.append(model_name)
        except urllib.error.HTTPError as http_err:
            http_err.close()
            errors.append(f"{engine.id}:{model_name}: HTTP {http_err.code}")
        except Exception as exc:
            errors.append(f"{engine.id}:{model_name}: {exc}")
    return unloaded, errors


def prepare_unified_memory_for_image_render(
    config_manager: Any,
    engine_registry: Any,
    target_engine: EngineConfig,
    *,
    sse_bus: Any | None = None,
    slug: str | None = None,
    timeout: float = 10.0,
    settle_sec: float = 0.35,
    force: bool = False,
) -> dict[str, Any]:
    """
    Evict co-resident local LLM/VLM/TTS models before a unified-memory image render.
    Remote endpoints on distinct hosts are never touched, and offline peers are skipped safely.
    """
    if not should_coordinate_unified_memory(target_engine):
        return {
            "coordinated": False,
            "reason": "not_applicable",
            "unloaded_engines": [],
            "unloaded_instances": [],
            "errors": [],
        }

    with _BATCH_LOCK:
        if not force and _BATCH_DEPTH > 0 and target_engine.id in _BATCH_PREPARED_TARGETS:
            return {
                "coordinated": True,
                "reason": "batch_already_prepared",
                "unloaded_engines": [],
                "unloaded_instances": [],
                "errors": [],
            }

    cfg = config_manager.load()
    unloaded_engines: list[str] = []
    unloaded_instances: list[str] = []
    errors: list[str] = []

    for eng in cfg.engines:
        if not eng.enabled or eng.id == target_engine.id:
            continue
        if eng.adapter not in _PEER_MEMORY_ADAPTERS:
            continue
        if not is_same_local_host(target_engine.endpoint, eng.endpoint):
            continue

        if eng.adapter == "mlx_local":
            adp = engine_registry.get_writer_adapter("mlx_local")
            if adp is not None and callable(getattr(adp, "clear_cache", None)):
                had_cached = bool(
                    getattr(adp, "_lm_cache", None) or getattr(adp, "_vlm_cache", None)
                )
                if had_cached:
                    try:
                        adp.clear_cache()
                        unloaded_engines.append(eng.id)
                        unloaded_instances.append(f"{eng.id}:mlx_cache")
                    except Exception as exc:
                        errors.append(f"{eng.id}: {exc}")
        elif eng.adapter == "qwen3_tts":
            tts_adp = engine_registry.get_tts_adapter("qwen3_tts")
            if tts_adp is not None and callable(getattr(tts_adp, "clear_cache", None)):
                had_cached = bool(getattr(tts_adp, "_model_cache", None))
                if had_cached:
                    try:
                        tts_adp.clear_cache()
                        unloaded_engines.append(eng.id)
                        unloaded_instances.append(f"{eng.id}:qwen3_tts_cache")
                    except Exception as exc:
                        errors.append(f"{eng.id}: {exc}")
        elif eng.adapter == "lm_studio":
            evicted, errs = _unload_lmstudio_peer(eng, timeout=timeout)
            if evicted:
                unloaded_engines.append(eng.id)
                unloaded_instances.extend(evicted)
            errors.extend(errs)
        elif eng.adapter == "ollama":
            evicted, errs = _unload_ollama_peer(eng, timeout=timeout)
            if evicted:
                unloaded_engines.append(eng.id)
                unloaded_instances.extend(evicted)
            errors.extend(errs)

    if unloaded_instances:
        clear_headroom_cache()
        if settle_sec > 0:
            time.sleep(min(float(settle_sec), 1.0))
        payload = {
            "target_engine_id": target_engine.id,
            "unloaded_engines": unloaded_engines,
            "unloaded_instances": unloaded_instances,
            "errors": errors,
        }
        if sse_bus is not None:
            if slug:
                sse_bus.publish(slug, "engine.memory_handoff", payload)
            else:
                sse_bus.publish_all("engine.memory_handoff", payload)

    with _BATCH_LOCK:
        if _BATCH_DEPTH > 0:
            _BATCH_PREPARED_TARGETS.add(target_engine.id)

    return {
        "coordinated": True,
        "reason": "evicted_peers" if unloaded_instances else "already_clear",
        "unloaded_engines": unloaded_engines,
        "unloaded_instances": unloaded_instances,
        "errors": errors,
    }
