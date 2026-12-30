"""Tiiny AI NPU adapter implementing both ImageEngineAdapter and WriterEngineAdapter."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

from PIL import Image, ImageOps

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
)
from panelpress.adapters.writer import (
    prepare_openai_multimodal_messages,
    strip_llm_thinking,
)
from panelpress.models import EngineConfig

TIINY_NPU_CAP = 88
TIINY_CALLER = (
    os.environ.get("PANELPRESS_TIINY_CALLER")
    or os.environ.get("TIINY_CALLER")
    or "panelpress"
).strip() or "panelpress"
TIINY_API_KEY = (os.environ.get("TIINY_API_KEY") or "local").strip() or "local"
TIINY_DEFAULT_URLS: tuple[str, ...] = ()

TIINY_ZIMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo"
TIINY_CHARSHEET_MODEL = "YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet"
TIINY_QWEN_IMAGE_MODEL = "abenzerps/Qwen-Image-2.1-Uncensored-Quantized"
TIINY_TTS_VOICEDESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
TIINY_TTS_CLONE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TIINY_OCR_MODEL = "PaddlePaddle/PP-OCRv6-Medium"

TIINY_PROTECTED_TOKENS: tuple[str, ...] = (
    "embed",
    "ocr",
    "rerank",
    "paddle",
    "whisper",
    "asr",
    "tts",
    "kokoro",
)

UNCENSORED_MODEL_TOKENS: tuple[str, ...] = (
    "abliterat",
    "heretic",
    "uncensored",
    "dolphin",
    "josie",
)

DEFAULT_CIRCUIT_BREAKER_SECONDS = 30.0
_CIRCUIT_LOCK = threading.Lock()
_CIRCUIT_BREAKER: dict[str, tuple[float, str]] = {}

_ART_MODE_STATE_LOCK = threading.RLock()
_ART_MODE_COND = threading.Condition(_ART_MODE_STATE_LOCK)
_ART_MODE_LOCK = _ART_MODE_STATE_LOCK
_ART_MODE_STATE: dict[str, Any] = {
    "depth": 0,
    "owner_ident": None,
    "base_url": None,
    "target_model": None,
    "just_launched": False,
}

_ACTIVE_CANCEL_LOCK = threading.Lock()
_ACTIVE_CANCEL_EVENTS: dict[str, set[threading.Event]] = {}

_BOORU_META_TAGS = frozenset(
    {
        "masterpiece",
        "best quality",
        "absurdres",
        "highres",
        "newest",
        "recent",
        "score_9",
        "score_8_up",
        "score_7_up",
        "score_6_up",
        "score_5_up",
        "score_4_up",
        "source_anime",
        "source_pony",
        "source_cartoon",
        "source_furry",
        "no humans",
        "no_humans",
        "scenery",
    }
)


class TiinyBusyError(RuntimeError):
    """Raised when Tiiny NPU is occupied by an active Art Mode image render or job."""


def default_tiiny_urls() -> list[str]:
    env_raw = os.environ.get("TIINY_BROKER_URLS") or os.environ.get("TIINY_BROKER_URL") or ""
    urls: list[str] = []
    if env_raw.strip():
        urls.extend(u.strip().rstrip("/") for u in env_raw.split(",") if u.strip())
    for extra_key in ("PANELPRESS_TIINY_ENDPOINT", "TIINY_BASE"):
        raw = (os.environ.get(extra_key) or "").strip().rstrip("/")
        if raw.lower().endswith("/v1"):
            raw = raw[:-3].rstrip("/")
        if raw and raw not in urls:
            urls.append(raw)
    if urls:
        return urls
    return [u.rstrip("/") for u in TIINY_DEFAULT_URLS]


def reset_tiiny_circuit(base_url: str | None = None) -> None:
    """Clear circuit-breaker state for one URL or all URLs."""
    with _CIRCUIT_LOCK:
        if base_url is None:
            _CIRCUIT_BREAKER.clear()
        else:
            _CIRCUIT_BREAKER.pop(base_url.rstrip("/"), None)


def _is_circuit_open(base_url: str) -> tuple[bool, str]:
    key = base_url.rstrip("/")
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        entry = _CIRCUIT_BREAKER.get(key)
        if not entry:
            return False, ""
        down_until, reason = entry
        if now >= down_until:
            _CIRCUIT_BREAKER.pop(key, None)
            return False, ""
        return True, reason


def _trip_circuit(
    base_url: str,
    reason: str,
    breaker_seconds: float = DEFAULT_CIRCUIT_BREAKER_SECONDS,
) -> None:
    key = base_url.rstrip("/")
    with _CIRCUIT_LOCK:
        _CIRCUIT_BREAKER[key] = (time.monotonic() + max(1.0, breaker_seconds), reason)


def _clear_circuit(base_url: str) -> None:
    key = base_url.rstrip("/")
    with _CIRCUIT_LOCK:
        _CIRCUIT_BREAKER.pop(key, None)


def tiiny_lane_url(
    base_url: str,
    endpoint: str,
    priority: str = "interactive",
    caller: str | None = None,
) -> str:
    """Build broker lane URL (`/caller/<id>/...` or `/bg/caller/<id>/...`)."""
    base = base_url.rstrip("/")
    ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
    clean_caller = (
        caller
        or os.environ.get("PANELPRESS_TIINY_CALLER")
        or os.environ.get("TIINY_CALLER")
        or TIINY_CALLER
    ).strip() or "panelpress"
    prio = (priority or "interactive").strip().lower()
    if prio == "background":
        return f"{base}/bg/caller/{clean_caller}{ep}"
    return f"{base}/caller/{clean_caller}{ep}"


def tiiny_headers(
    priority: str = "interactive",
    caller: str | None = None,
    api_key: str | None = None,
    json_content: bool = True,
) -> dict[str, str]:
    clean_caller = (
        caller
        or os.environ.get("PANELPRESS_TIINY_CALLER")
        or os.environ.get("TIINY_CALLER")
        or TIINY_CALLER
    ).strip() or "panelpress"
    key = (
        api_key
        if api_key is not None
        else (
            os.environ.get("TIINY_API_KEY")
            or os.environ.get("TIINY_KEY")
            or TIINY_API_KEY
        )
    ).strip() or "local"
    hdrs: dict[str, str] = {
        "Authorization": f"Bearer {key}",
        "X-Tiiny-Caller": clean_caller,
    }
    if (priority or "interactive").strip().lower() == "background":
        hdrs["X-Tiiny-Priority"] = "background"
    if json_content:
        hdrs["Content-Type"] = "application/json"
    return hdrs


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def _extract_model_id(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    return str(
        item.get("model_id") or item.get("id") or item.get("fullname") or item.get("name") or ""
    ).strip()


def _classify_model_entry(item: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return `(is_chat, is_vlm, is_image_gen)` for a Tiiny model catalog or instance entry."""
    mtype = str(item.get("type") or "").strip().lower()
    in_str = str(item.get("input") or "").strip().lower()
    out_str = str(item.get("output") or "").strip().lower()
    caps = {str(c).strip().lower() for c in (item.get("capabilities") or []) if c}

    is_non_chat = (
        any(
            tok in mtype
            for tok in (
                "embedding",
                "rerank",
                "ocr",
                "image-to-text",
                "asr",
                "speech",
                "audio",
                "3d",
                "video",
                "music",
            )
        )
        or bool(
            caps
            & {
                "embedding",
                "reranking",
                "rerank",
                "ocr",
                "asr",
                "tts",
                "audio",
                "3d",
                "video",
                "music",
            }
        )
        or out_str in ("vector", "score", "audio", "3d", "video")
    )
    if is_non_chat:
        return False, False, False

    is_image_gen = (
        out_str == "image"
        or "text-to-image" in mtype
        or ("image" in caps and "text" not in out_str and "image-text-to-text" not in mtype)
    )
    if is_image_gen:
        return False, False, True

    is_chat = (
        out_str in ("text", "")
        or "text" in out_str
        or "llm" in mtype
        or "vlm" in mtype
        or "generation" in mtype
        or "main" in caps
    )
    is_vlm = is_chat and (
        "image" in in_str
        or "image-text-to-text" in mtype
        or "vlm" in mtype
        or "vision" in caps
    )
    return is_chat, is_vlm, False


def _is_tts_model_entry(item: dict[str, Any]) -> bool:
    """Return True if a Tiiny model entry represents a Text-to-Speech synthesis model."""
    mtype = str(item.get("type") or "").strip().lower()
    out_str = str(item.get("output") or "").strip().lower()
    caps = {str(c).strip().lower() for c in (item.get("capabilities") or []) if c}
    mid = _extract_model_id(item).lower()
    return (
        "text-to-speech" in mtype
        or "tts" in mtype
        or out_str == "audio"
        or bool(caps & {"tts", "voice"})
        or "tts" in mid
        or "kokoro" in mid
        or "voicedesign" in mid
    )


def _is_uncensored_model_id(model_id: str) -> bool:
    low = (model_id or "").lower()
    return any(tok in low for tok in UNCENSORED_MODEL_TOKENS)


def _rank_models(model_ids: list[str], running_set: set[str]) -> list[str]:
    """Order models: running uncensored -> running standard -> installed uncensored -> installed standard."""
    deduped: list[str] = []
    seen: set[str] = set()
    for mid in model_ids:
        if mid and mid not in seen:
            seen.add(mid)
            deduped.append(mid)

    def _key(mid: str) -> tuple[int, int]:
        is_run = 0 if mid in running_set else 1
        is_unc = 0 if _is_uncensored_model_id(mid) else 1
        return (is_run * 2 + is_unc, deduped.index(mid))

    return sorted(deduped, key=_key)


def _empty_discovery(
    reason: str = "Tiiny broker offline or not configured",
    npu_cap: int = TIINY_NPU_CAP,
) -> dict[str, Any]:
    return {
        "up": False,
        "url": None,
        "npu_used": 0,
        "npu_cap": int(npu_cap),
        "npu_headroom": int(npu_cap),
        "running_models": [],
        "running_chat_models": [],
        "running_vlm_models": [],
        "running_image_models": [],
        "running_tts_models": [],
        "chat_models": [],
        "vlm_models": [],
        "image_models": [],
        "tts_models": [],
        "uncensored_models": [],
        "zimage_available": False,
        "charsheet_available": False,
        "qwen_image_available": False,
        "model_npu_map": {},
        "reason": reason,
    }


def _parse_running_payload(running_payload: Any) -> dict[str, Any]:
    if not isinstance(running_payload, dict):
        raise ValueError("Malformed /api/v1/models/running response")

    instances_obj = running_payload.get("instances")
    raw_insts = instances_obj.get("running") if isinstance(instances_obj, dict) else None
    running_instances: list[dict[str, Any]] = [
        i for i in (raw_insts or []) if isinstance(i, dict)
    ]

    running_models: list[str] = []
    running_chat: list[str] = []
    running_vlm: list[str] = []
    running_img: list[str] = []
    running_tts: list[str] = []
    npu_map: dict[str, int] = {}
    npu_used = 0

    for inst in running_instances:
        mid = _extract_model_id(inst)
        if not mid:
            continue
        if mid not in running_models:
            running_models.append(mid)
        npu_val = int(inst.get("npu_usage") or 0)
        npu_used += npu_val
        if npu_val > 0 or mid not in npu_map:
            npu_map[mid] = npu_val
        is_chat, is_vlm, is_img = _classify_model_entry(inst)
        is_tts = _is_tts_model_entry(inst)
        if is_chat and mid not in running_chat:
            running_chat.append(mid)
        if is_vlm and mid not in running_vlm:
            running_vlm.append(mid)
        if is_img and mid not in running_img:
            running_img.append(mid)
        if is_tts and mid not in running_tts:
            running_tts.append(mid)

    for raw_id in running_payload.get("running") or []:
        mid = _extract_model_id(raw_id)
        if mid and mid not in running_models:
            running_models.append(mid)

    return {
        "running_models": running_models,
        "running_chat_models": running_chat,
        "running_vlm_models": running_vlm,
        "running_image_models": running_img,
        "running_tts_models": running_tts,
        "npu_used": npu_used,
        "model_npu_map": npu_map,
    }


def discover_tiiny(
    urls: list[str] | None = None,
    timeout: float = 1.0,
    include_catalog: bool = True,
    *,
    api_key: str | None = None,
    npu_cap: int = TIINY_NPU_CAP,
    caller: str | None = None,
    bypass_circuit: bool = False,
) -> dict[str, Any]:
    """
    Probe Tiiny broker URLs via fast-path `GET /api/v1/models/running` (device-level probe)
    and optionally fetch installed catalog `GET /api/v1/models/?including_downloading=false`.
    """
    candidates = [
        u.strip().rstrip("/")
        for u in (urls if urls is not None else default_tiiny_urls())
        if u and u.strip()
    ]
    if not candidates:
        return _empty_discovery("No Tiiny broker URLs configured", npu_cap=npu_cap)

    last_reason = "unreachable"
    for base in candidates:
        if not bypass_circuit:
            open_cb, cb_reason = _is_circuit_open(base)
            if open_cb:
                last_reason = f"circuit open ({cb_reason})"
                continue

        try:
            running_payload = _http_json(
                "GET",
                f"{base}/api/v1/models/running",
                headers=tiiny_headers(caller=caller, api_key=api_key, json_content=False),
                timeout=timeout,
            )
            parsed = _parse_running_payload(running_payload)
        except urllib.error.HTTPError as http_err:
            code = http_err.code
            http_err.close()
            reason = f"HTTP {code}" + (" (locked)" if code == 502 else "")
            if code >= 500:
                _trip_circuit(base, reason)
            last_reason = reason
            continue
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            _trip_circuit(base, reason)
            last_reason = reason
            continue

        _clear_circuit(base)
        running_models = list(parsed["running_models"])
        running_set = set(running_models)
        running_chat = list(parsed["running_chat_models"])
        running_vlm = list(parsed["running_vlm_models"])
        running_img = list(parsed["running_image_models"])
        running_tts = list(parsed.get("running_tts_models") or [])
        npu_used = int(parsed["npu_used"])
        npu_map: dict[str, int] = dict(parsed["model_npu_map"])

        chat_candidates: list[str] = list(running_chat)
        vlm_candidates: list[str] = list(running_vlm)
        img_candidates: list[str] = list(running_img)
        tts_candidates: list[str] = list(running_tts)

        if include_catalog:
            try:
                cat_payload = _http_json(
                    "GET",
                    f"{base}/api/v1/models/?including_downloading=false",
                    headers=tiiny_headers(caller=caller, api_key=api_key, json_content=False),
                    timeout=max(timeout, 1.5),
                )
                if isinstance(cat_payload, list):
                    entries = cat_payload
                elif isinstance(cat_payload, dict):
                    entries = cat_payload.get("data") or cat_payload.get("models") or []
                else:
                    entries = []

                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    mid = _extract_model_id(entry)
                    if not mid:
                        continue
                    if entry.get("npu_usage") is not None:
                        npu_map[mid] = int(entry.get("npu_usage") or 0)
                    is_chat, is_vlm, is_img = _classify_model_entry(entry)
                    is_tts = _is_tts_model_entry(entry)
                    if is_chat and mid not in chat_candidates:
                        chat_candidates.append(mid)
                    if is_vlm and mid not in vlm_candidates:
                        vlm_candidates.append(mid)
                    if is_img and mid not in img_candidates:
                        img_candidates.append(mid)
                    if is_tts and mid not in tts_candidates:
                        tts_candidates.append(mid)
                    if mid in running_set:
                        if is_chat and mid not in running_chat:
                            running_chat.append(mid)
                        if is_vlm and mid not in running_vlm:
                            running_vlm.append(mid)
                        if is_img and mid not in running_img:
                            running_img.append(mid)
                        if is_tts and mid not in running_tts:
                            running_tts.append(mid)
            except urllib.error.HTTPError as http_err:
                http_err.close()
            except Exception:
                pass

        if not chat_candidates and running_models:
            for mid in running_models:
                low = mid.lower()
                if not any(
                    tok in low
                    for tok in (
                        "embed",
                        "rerank",
                        "ocr",
                        "whisper",
                        "asr",
                        "tts",
                        "kokoro",
                        "z-image",
                        "qwen-image",
                        "flux",
                        "trellis",
                        "hunyuan",
                    )
                ):
                    chat_candidates.append(mid)
                    if mid not in running_chat:
                        running_chat.append(mid)

        ranked_chat = _rank_models(chat_candidates, running_set)
        ranked_vlm = _rank_models(vlm_candidates, running_set)
        ranked_img: list[str] = []
        for mid in img_candidates:
            if mid not in ranked_img:
                ranked_img.append(mid)
        ranked_tts: list[str] = sorted(
            dict.fromkeys(tts_candidates),
            key=lambda mid: (
                0 if mid in running_set else 1,
                0 if "voicedesign" in mid.lower() else 1,
                mid.lower(),
            ),
        )

        uncensored = [mid for mid in ranked_chat if _is_uncensored_model_id(mid)]
        zimage_avail = any(m.lower() == TIINY_ZIMAGE_MODEL.lower() for m in ranked_img)
        charsheet_avail = any(m.lower() == TIINY_CHARSHEET_MODEL.lower() for m in ranked_img)
        qwen_image_avail = any(m.lower() == TIINY_QWEN_IMAGE_MODEL.lower() for m in ranked_img)

        return {
            "up": True,
            "url": base,
            "npu_used": npu_used,
            "npu_cap": int(npu_cap),
            "npu_headroom": max(0, int(npu_cap) - npu_used),
            "running_models": running_models,
            "running_chat_models": _rank_models(running_chat, running_set),
            "running_vlm_models": _rank_models(running_vlm, running_set),
            "running_image_models": running_img,
            "running_tts_models": running_tts,
            "chat_models": ranked_chat,
            "vlm_models": ranked_vlm,
            "image_models": ranked_img,
            "tts_models": ranked_tts,
            "uncensored_models": uncensored,
            "zimage_available": zimage_avail,
            "charsheet_available": charsheet_avail,
            "qwen_image_available": qwen_image_avail,
            "model_npu_map": npu_map,
            "reason": "ok",
        }

    return _empty_discovery(last_reason, npu_cap=npu_cap)


def ensure_tiiny_model_loaded(
    base_url: str,
    model_id: str,
    npu_cap: int = TIINY_NPU_CAP,
    wait_timeout: float = 35.0,
    catalog_npu_map: dict[str, int] | None = None,
    *,
    api_key: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """
    Ensure `model_id` is running on Tiiny without ever exceeding `npu_cap`
    and without ever evicting resident services.
    """
    clean_model = (model_id or "").strip()
    if clean_model.startswith("tiiny:"):
        clean_model = clean_model.split(":", 1)[1].strip()

    info = discover_tiiny(
        urls=[base_url],
        timeout=2.5,
        include_catalog=(catalog_npu_map is None),
        api_key=api_key,
        npu_cap=npu_cap,
        caller=caller,
    )
    if not info["up"]:
        raise RuntimeError(f"Tiiny NPU unreachable at {base_url}: {info.get('reason')}")

    if not clean_model or clean_model == "default":
        if info["running_chat_models"]:
            return {
                "status": "running",
                "model_id": info["running_chat_models"][0],
                "npu_used": info["npu_used"],
            }
        raise RuntimeError("No chat model is currently running on Tiiny for 'default' alias.")

    if clean_model in info["running_models"]:
        return {
            "status": "running",
            "model_id": clean_model,
            "npu_used": info["npu_used"],
        }

    npu_map = dict(catalog_npu_map or {})
    npu_map.update(info.get("model_npu_map") or {})
    if clean_model in npu_map:
        needed_npu = int(npu_map[clean_model])
    elif "qwen-image" in clean_model.lower():
        needed_npu = 62
    elif "z-image-turbo" in clean_model.lower():
        needed_npu = 23
    elif "tts" in clean_model.lower() or "voicedesign" in clean_model.lower():
        needed_npu = 8
    else:
        needed_npu = 48

    current_npu = int(info["npu_used"])
    if current_npu + needed_npu > npu_cap:
        raise RuntimeError(
            f"Tiiny NPU budget guard: loading {clean_model} ({needed_npu}%) over {current_npu}% "
            f"exceeds {npu_cap}% cap (refusing to evict resident services)."
        )

    encoded_id = urllib.parse.quote(clean_model, safe="")
    launch_url = f"{base_url.rstrip('/')}/api/v1/models/{encoded_id}/launch"
    try:
        _http_json(
            "POST",
            launch_url,
            payload={"model_id": clean_model},
            headers=tiiny_headers(caller=caller, api_key=api_key, json_content=True),
            timeout=15.0,
        )
    except urllib.error.HTTPError as http_err:
        detail = http_err.read().decode("utf-8", errors="replace").strip()
        http_err.close()
        raise RuntimeError(
            f"Tiiny model launch failed for {clean_model} (HTTP {http_err.code}): {detail[:240]}"
        ) from http_err

    deadline = time.monotonic() + max(1.0, wait_timeout)
    while True:
        time.sleep(0.05)
        try:
            running_payload = _http_json(
                "GET",
                f"{base_url.rstrip('/')}/api/v1/models/running",
                headers=tiiny_headers(caller=caller, api_key=api_key, json_content=False),
                timeout=3.0,
            )
            parsed = _parse_running_payload(running_payload)
            if clean_model in parsed["running_models"]:
                return {
                    "status": "launched",
                    "model_id": clean_model,
                    "npu_used": parsed["npu_used"],
                }
        except Exception:
            pass
        if time.monotonic() >= deadline:
            break
        time.sleep(min(0.95, max(0.05, deadline - time.monotonic())))

    raise RuntimeError(
        f"Timed out waiting for Tiiny model '{clean_model}' to enter running state."
    )


def _is_protected_tiiny_model(model_id: str, inst: dict[str, Any] | None = None) -> bool:
    """Return True for always-on resident services (embeddings, OCR, rerank, audio, 3D, video)."""
    low = (model_id or "").strip().lower()
    if any(tok in low for tok in TIINY_PROTECTED_TOKENS):
        return True
    if inst is not None and _classify_model_entry(inst) == (False, False, False):
        return True
    return False


def stop_tiiny_model(
    base_url: str,
    model_id: str,
    wait_timeout: float = 15.0,
    *,
    api_key: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Stop a specific heavy Tiiny model cleanly without ever touching protected resident services."""
    clean_model = (model_id or "").strip()
    if clean_model.startswith("tiiny:"):
        clean_model = clean_model.split(":", 1)[1].strip()
    if not clean_model:
        raise ValueError("model_id is required to stop a Tiiny model.")
    if _is_protected_tiiny_model(clean_model):
        raise RuntimeError(
            f"Refusing to stop protected Tiiny resident service '{clean_model}'."
        )

    encoded_id = urllib.parse.quote(clean_model, safe="")
    stop_url = f"{base_url.rstrip('/')}/api/v1/models/{encoded_id}/stop"
    try:
        _http_json(
            "POST",
            stop_url,
            payload={"model_id": clean_model},
            headers=tiiny_headers(caller=caller, api_key=api_key, json_content=True),
            timeout=15.0,
        )
    except urllib.error.HTTPError as http_err:
        detail = http_err.read().decode("utf-8", errors="replace").strip()
        http_err.close()
        raise RuntimeError(
            f"Tiiny model stop failed for {clean_model} (HTTP {http_err.code}): {detail[:240]}"
        ) from http_err

    deadline = time.monotonic() + max(1.0, wait_timeout)
    while True:
        time.sleep(0.05)
        try:
            running_payload = _http_json(
                "GET",
                f"{base_url.rstrip('/')}/api/v1/models/running",
                headers=tiiny_headers(caller=caller, api_key=api_key, json_content=False),
                timeout=3.0,
            )
            parsed = _parse_running_payload(running_payload)
            if clean_model not in parsed["running_models"]:
                return {
                    "status": "stopped",
                    "model_id": clean_model,
                    "npu_used": parsed["npu_used"],
                }
        except Exception:
            pass
        if time.monotonic() >= deadline:
            break
        time.sleep(min(0.45, max(0.05, deadline - time.monotonic())))

    raise RuntimeError(f"Timed out waiting for Tiiny model '{clean_model}' to stop.")


def swap_tiiny_chat_model(
    base_url: str,
    target_model: str,
    npu_cap: int = TIINY_NPU_CAP,
    wait_timeout: float = 45.0,
    catalog_npu_map: dict[str, int] | None = None,
    *,
    api_key: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """
    Swap the active chat LLM on Tiiny NPU under `npu_cap` by validating the target
    against the catalog first, guarding against active Art Mode, stopping non-protected
    models as needed, and restoring any stopped models if launching `target_model` fails.
    """
    if is_tiiny_art_mode_active():
        raise TiinyBusyError("Cannot swap Tiiny chat model while Tiiny Art Mode is active.")

    clean_model = (target_model or "").strip()
    if clean_model.startswith("tiiny:"):
        clean_model = clean_model.split(":", 1)[1].strip()
    if not clean_model or clean_model == "default":
        return ensure_tiiny_model_loaded(
            base_url,
            clean_model or "default",
            npu_cap=npu_cap,
            wait_timeout=wait_timeout,
            catalog_npu_map=catalog_npu_map,
            api_key=api_key,
            caller=caller,
        )

    info = discover_tiiny(
        urls=[base_url],
        timeout=2.5,
        include_catalog=True,
        api_key=api_key,
        npu_cap=npu_cap,
        caller=caller,
    )
    if not info.get("up"):
        raise RuntimeError(f"Tiiny NPU unreachable at {base_url}: {info.get('reason')}")

    if clean_model in (info.get("running_models") or []):
        return {
            "status": "running",
            "model_id": clean_model,
            "stopped_models": [],
            "npu_used": int(info.get("npu_used") or 0),
        }

    npu_map = dict(catalog_npu_map or {})
    npu_map.update(info.get("model_npu_map") or {})
    known_catalog: set[str] = set()
    for bucket in (
        info.get("chat_models") or [],
        info.get("catalog_models") or [],
        info.get("models") or [],
        info.get("running_models") or [],
        npu_map.keys(),
    ):
        for item in bucket:
            if isinstance(item, str) and item.strip():
                known_catalog.add(item.strip())
            elif isinstance(item, dict) and str(item.get("id") or item.get("model_id") or "").strip():
                known_catalog.add(str(item.get("id") or item.get("model_id")).strip())
    if known_catalog and clean_model not in known_catalog:
        raise ValueError(f"Unknown Tiiny model '{clean_model}' — not in Tiiny catalog.")

    if clean_model in npu_map:
        needed_npu = int(npu_map[clean_model])
    elif "qwen-image" in clean_model.lower():
        needed_npu = 62
    elif "z-image-turbo" in clean_model.lower():
        needed_npu = 23
    elif "tts" in clean_model.lower() or "voicedesign" in clean_model.lower():
        needed_npu = 8
    else:
        needed_npu = 48

    cur_npu = int(info.get("npu_used") or 0)
    stopped_models: list[str] = []
    try:
        if cur_npu + needed_npu > npu_cap:
            candidates: list[str] = []
            seen_cands: set[str] = set()
            for bucket in (
                info.get("running_chat_models") or [],
                info.get("running_image_models") or [],
            ):
                for mid in bucket:
                    if not mid or mid == clean_model or mid in seen_cands:
                        continue
                    if _is_protected_tiiny_model(mid):
                        continue
                    seen_cands.add(mid)
                    candidates.append(mid)

            for cand in candidates:
                if cur_npu + needed_npu <= npu_cap:
                    break
                stop_res = stop_tiiny_model(
                    base_url,
                    cand,
                    wait_timeout=min(15.0, wait_timeout),
                    api_key=api_key,
                    caller=caller,
                )
                stopped_models.append(cand)
                raw_stop_npu = stop_res.get("npu_used")
                if raw_stop_npu is not None:
                    cur_npu = int(raw_stop_npu)

        if cur_npu + needed_npu > npu_cap:
            raise RuntimeError(
                f"Tiiny NPU budget guard: unable to fit {clean_model} ({needed_npu}%) under {npu_cap}% cap "
                f"without touching protected resident services (current {cur_npu}%)."
            )

        launch_res = ensure_tiiny_model_loaded(
            base_url,
            clean_model,
            npu_cap=npu_cap,
            wait_timeout=wait_timeout,
            catalog_npu_map=npu_map,
            api_key=api_key,
            caller=caller,
        )
        raw_launch_npu = launch_res.get("npu_used")
        return {
            "status": "swapped" if stopped_models else launch_res.get("status", "launched"),
            "model_id": launch_res.get("model_id", clean_model),
            "stopped_models": stopped_models,
            "npu_used": int(raw_launch_npu) if raw_launch_npu is not None else cur_npu,
        }
    except Exception:
        for prev_mid in reversed(stopped_models):
            try:
                ensure_tiiny_model_loaded(
                    base_url,
                    prev_mid,
                    npu_cap=npu_cap,
                    wait_timeout=wait_timeout,
                    catalog_npu_map=npu_map,
                    api_key=api_key,
                    caller=caller,
                )
            except Exception:
                pass
        raise


def is_tiiny_art_mode_active() -> bool:
    """Return True while the re-entrant Tiiny Art Mode session holds the NPU."""
    with _ART_MODE_STATE_LOCK:
        return int(_ART_MODE_STATE.get("depth") or 0) > 0


@contextlib.contextmanager
def tiiny_art_mode(
    base_url: str,
    target_model: str = TIINY_QWEN_IMAGE_MODEL,
    npu_cap: int = TIINY_NPU_CAP,
    restore_on_exit: bool = True,
    wait_timeout: float = 45.0,
    *,
    api_key: str | None = None,
    caller: str | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Re-entrant context manager that temporarily swaps heavy non-protected models off Tiiny NPU
    to run high-NPU Art Mode models under `npu_cap`, NEVER stopping protected resident services
    or calling `/unload_all`, and restoring previously paused models (chat LLM first) in `finally`.
    """
    norm_base = base_url.rstrip("/")
    clean_target = (target_model or TIINY_QWEN_IMAGE_MODEL).strip()
    if clean_target.startswith("tiiny:"):
        clean_target = clean_target.split(":", 1)[1].strip()

    current_ident = threading.get_ident()
    is_reused = False
    with _ART_MODE_COND:
        while (
            int(_ART_MODE_STATE.get("depth") or 0) > 0
            and _ART_MODE_STATE.get("owner_ident") != current_ident
        ):
            _ART_MODE_COND.wait()

        if (
            int(_ART_MODE_STATE.get("depth") or 0) > 0
            and _ART_MODE_STATE.get("owner_ident") == current_ident
        ):
            if (
                _ART_MODE_STATE.get("base_url") == norm_base
                and _ART_MODE_STATE.get("target_model") == clean_target
            ):
                _ART_MODE_STATE["depth"] = int(_ART_MODE_STATE["depth"]) + 1
                is_reused = True
            else:
                raise TiinyBusyError(
                    f"Tiiny Art Mode is already active on this thread for {_ART_MODE_STATE.get('target_model')}."
                )
        else:
            _ART_MODE_STATE["depth"] = 1
            _ART_MODE_STATE["owner_ident"] = current_ident
            _ART_MODE_STATE["base_url"] = norm_base
            _ART_MODE_STATE["target_model"] = clean_target
            _ART_MODE_STATE["just_launched"] = False

    if is_reused:
        try:
            yield {
                "status": "reused",
                "model_id": clean_target,
                "stopped_models": [],
                "launched_target": False,
            }
        finally:
            with _ART_MODE_COND:
                new_depth = max(0, int(_ART_MODE_STATE.get("depth") or 1) - 1)
                _ART_MODE_STATE["depth"] = new_depth
                if new_depth == 0:
                    _ART_MODE_STATE["owner_ident"] = None
                    _ART_MODE_STATE["base_url"] = None
                    _ART_MODE_STATE["target_model"] = None
                    _ART_MODE_STATE["just_launched"] = False
                    _ART_MODE_COND.notify_all()
        return

    stopped_models: list[str] = []
    launched_target = False
    npu_map: dict[str, int] = {}
    try:
        info = discover_tiiny(
            urls=[norm_base],
            timeout=2.5,
            include_catalog=True,
            api_key=api_key,
            npu_cap=npu_cap,
            caller=caller,
        )
        if not info.get("up"):
            raise RuntimeError(f"Tiiny NPU unreachable at {norm_base}: {info.get('reason')}")

        npu_map = dict(info.get("model_npu_map") or {})
        if clean_target in npu_map:
            needed_npu = int(npu_map[clean_target])
        elif "qwen-image" in clean_target.lower():
            needed_npu = 62
        elif "z-image-turbo" in clean_target.lower():
            needed_npu = 23
        else:
            needed_npu = 48

        cur_npu = int(info.get("npu_used") or 0)
        running_models = list(info.get("running_models") or [])

        if clean_target not in running_models:
            evict_candidates: list[str] = []
            seen_cand: set[str] = set()
            for bucket in (
                info.get("running_chat_models") or [],
                info.get("running_image_models") or [],
                running_models,
            ):
                for mid in bucket:
                    if not mid or mid == clean_target or mid in seen_cand:
                        continue
                    if _is_protected_tiiny_model(mid):
                        continue
                    seen_cand.add(mid)
                    evict_candidates.append(mid)

            comfortable_cap = max(needed_npu, npu_cap - 5)
            for cand_mid in evict_candidates:
                need_headroom = (cur_npu + needed_npu > npu_cap) or (
                    cur_npu + needed_npu > comfortable_cap
                )
                if not need_headroom:
                    break
                stop_res = stop_tiiny_model(
                    norm_base,
                    cand_mid,
                    wait_timeout=min(20.0, wait_timeout),
                    api_key=api_key,
                    caller=caller,
                )
                stopped_models.append(cand_mid)
                cur_npu = int(
                    stop_res.get(
                        "npu_used", max(0, cur_npu - int(npu_map.get(cand_mid) or 0))
                    )
                )

            if cur_npu + needed_npu > npu_cap:
                raise RuntimeError(
                    f"Tiiny Art Mode NPU guard: {clean_target} ({needed_npu}%) + remaining {cur_npu}% exceeds {npu_cap}% cap."
                )

            ensure_tiiny_model_loaded(
                norm_base,
                clean_target,
                npu_cap=npu_cap,
                wait_timeout=wait_timeout,
                catalog_npu_map=npu_map,
                api_key=api_key,
                caller=caller,
            )
            launched_target = True

        with _ART_MODE_STATE_LOCK:
            _ART_MODE_STATE["just_launched"] = launched_target
    except Exception:
        if restore_on_exit:
            for prev_mid in stopped_models:
                try:
                    ensure_tiiny_model_loaded(
                        norm_base,
                        prev_mid,
                        npu_cap=npu_cap,
                        wait_timeout=wait_timeout,
                        catalog_npu_map=npu_map,
                        api_key=api_key,
                        caller=caller,
                    )
                except Exception:
                    pass
        with _ART_MODE_COND:
            new_depth = max(0, int(_ART_MODE_STATE.get("depth") or 1) - 1)
            _ART_MODE_STATE["depth"] = new_depth
            if new_depth == 0:
                _ART_MODE_STATE["owner_ident"] = None
                _ART_MODE_STATE["base_url"] = None
                _ART_MODE_STATE["target_model"] = None
                _ART_MODE_STATE["just_launched"] = False
                _ART_MODE_COND.notify_all()
        raise

    try:
        yield {
            "status": "entered",
            "model_id": clean_target,
            "stopped_models": list(stopped_models),
            "launched_target": launched_target,
        }
    finally:
        try:
            if restore_on_exit and launched_target:
                try:
                    stop_tiiny_model(
                        norm_base,
                        clean_target,
                        wait_timeout=15.0,
                        api_key=api_key,
                        caller=caller,
                    )
                except Exception:
                    pass
                for prev_mid in stopped_models:
                    try:
                        ensure_tiiny_model_loaded(
                            norm_base,
                            prev_mid,
                            npu_cap=npu_cap,
                            wait_timeout=wait_timeout,
                            catalog_npu_map=npu_map,
                            api_key=api_key,
                            caller=caller,
                        )
                    except Exception:
                        pass
        finally:
            with _ART_MODE_COND:
                new_depth = max(0, int(_ART_MODE_STATE.get("depth") or 1) - 1)
                _ART_MODE_STATE["depth"] = new_depth
                if new_depth == 0:
                    _ART_MODE_STATE["owner_ident"] = None
                    _ART_MODE_STATE["base_url"] = None
                    _ART_MODE_STATE["target_model"] = None
                    _ART_MODE_STATE["just_launched"] = False
                    _ART_MODE_COND.notify_all()


def is_qwen4_model_id(model_id: str | None) -> bool:
    """Return True if a Tiiny model ID targets the Qwen4 family."""
    return "qwen4" in (model_id or "").strip().lower()


def call_tiiny_chat(
    base_url: str,
    messages: list[dict[str, Any]],
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str = "auto",
    temperature: float = 0.35,
    max_tokens: int = 3072,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    priority: str = "interactive",
    timeout: float = 240.0,
    ensure_loaded: bool = False,
    *,
    api_key: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """
    Call Tiiny OpenAI-compatible `/v1/chat/completions` via priority lane.
    Passes `reasoning_effort` when set (`low`/`medium`/`high`/`xhigh`), otherwise passes
    `chat_template_kwargs: {"enable_thinking": bool(enable_thinking)}` and never `response_format`.
    """
    target_model = (model or "").strip()
    if target_model.startswith("tiiny:"):
        target_model = target_model.split(":", 1)[1].strip()
    if not target_model:
        target_model = "default"

    if ensure_loaded and target_model != "default":
        ensure_tiiny_model_loaded(base_url, target_model, api_key=api_key, caller=caller)

    payload: dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    clean_effort = str(reasoning_effort or "").strip().lower()
    if clean_effort in {"low", "medium", "high", "xhigh"}:
        payload["reasoning_effort"] = clean_effort
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice

    url = tiiny_lane_url(base_url, "/v1/chat/completions", priority=priority, caller=caller)
    headers = tiiny_headers(priority=priority, caller=caller, api_key=api_key, json_content=True)

    try:
        data = _http_json("POST", url, payload=payload, headers=headers, timeout=timeout)
    except urllib.error.HTTPError as http_err:
        code = http_err.code
        try:
            detail = http_err.read().decode("utf-8", errors="replace").strip()
        finally:
            http_err.close()
        if code in (502, 503, 504):
            _trip_circuit(base_url, f"HTTP {code}")
        raise RuntimeError(f"Tiiny HTTP {code}: {detail[:300] or http_err.reason}") from http_err
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        _trip_circuit(base_url, f"{type(exc).__name__}: {exc}")
        raise RuntimeError(f"Tiiny connection error: {exc}") from exc

    choices = data.get("choices") or []
    msg = (choices[0].get("message") if choices and isinstance(choices[0], dict) else None) or {}
    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        raw_content = "\n".join(
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text", None)
        )
    raw_content_str = str(raw_content or "")
    reasoning_field = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

    return {
        "model": data.get("model") or target_model,
        "raw_content": raw_content_str,
        "reasoning_field": reasoning_field,
        "tool_calls": msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else [],
    }


def _http_bytes(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def synthesize_tiiny_speech(
    base_url: str,
    text: str,
    *,
    model: str = TIINY_TTS_VOICEDESIGN_MODEL,
    instruct: str | None = None,
    voice: str | None = None,
    ref_audio: str | Path | None = None,
    ref_text: str = "",
    response_format: str = "wav",
    priority: str = "interactive",
    timeout: float = 120.0,
    ensure_loaded: bool = True,
    npu_cap: int = TIINY_NPU_CAP,
    api_key: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """
    Synthesize speech via Tiiny `POST /v1/audio/speech` using Qwen3-VoiceDesign or
    Qwen3-TTS-12Hz-1.7B-Base zero-shot voice cloning when `ref_audio` is provided.
    Never sends OpenAI's `'alloy'` placeholder voice.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Speech text cannot be empty.")

    is_clone = bool(ref_audio)
    clean_model = (model or "").strip()
    if clean_model.startswith("tiiny:"):
        clean_model = clean_model.split(":", 1)[1].strip()
    if is_clone:
        if not clean_model or clean_model == "default" or "voicedesign" in clean_model.lower():
            clean_model = TIINY_TTS_CLONE_MODEL
    elif not clean_model or clean_model == "default":
        clean_model = TIINY_TTS_VOICEDESIGN_MODEL

    clean_fmt = (response_format or "wav").strip().lower() or "wav"
    if ensure_loaded:
        ensure_tiiny_model_loaded(
            base_url,
            clean_model,
            npu_cap=npu_cap,
            wait_timeout=60.0,
            api_key=api_key,
            caller=caller,
        )

    payload: dict[str, Any] = {
        "model": clean_model,
        "input": clean_text,
        "response_format": clean_fmt,
    }
    if is_clone:
        ref_path = Path(str(ref_audio)).expanduser()
        if not ref_path.is_file():
            raise FileNotFoundError(f"Voice clone reference audio not found: {ref_path}")
        raw_ref = ref_path.read_bytes()
        ext_low = ref_path.suffix.lower()
        ref_mime = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".m4a": "audio/mp4",
        }.get(ext_low, "audio/wav")
        payload["ref_audio"] = f"data:{ref_mime};base64,{base64.b64encode(raw_ref).decode('ascii')}"
        clean_ref_text = str(ref_text or "").strip()
        if clean_ref_text:
            payload["ref_text"] = clean_ref_text
    else:
        clean_voice = (voice or "").strip()
        if clean_voice and clean_voice.lower() != "alloy" and "voicedesign" not in clean_model.lower():
            payload["voice"] = clean_voice
        if "voicedesign" in clean_model.lower() or (instruct and instruct.strip()):
            payload["instruct"] = (
                (instruct or "").strip()
                or "A clear, expressive, natural storytelling voice."
            )

    url = tiiny_lane_url(base_url, "/v1/audio/speech", priority=priority, caller=caller)
    headers = tiiny_headers(priority=priority, caller=caller, api_key=api_key, json_content=True)

    audio_bytes = b""
    for attempt in range(2):
        try:
            audio_bytes = _http_bytes("POST", url, payload=payload, headers=headers, timeout=timeout)
            break
        except urllib.error.HTTPError as http_err:
            code = http_err.code
            try:
                detail = http_err.read().decode("utf-8", errors="replace").strip()
            finally:
                http_err.close()
            if code in (502, 503) and attempt == 0:
                time.sleep(1.5)
                continue
            if code in (502, 503, 504):
                _trip_circuit(base_url, f"HTTP {code}")
            raise RuntimeError(
                f"Tiiny TTS HTTP {code}: {detail[:300] or http_err.reason}"
            ) from http_err
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            _trip_circuit(base_url, f"{type(exc).__name__}: {exc}")
            raise RuntimeError(f"Tiiny TTS connection error: {exc}") from exc

    if len(audio_bytes) < 44:
        raise RuntimeError(f"Tiiny TTS returned truncated audio payload ({len(audio_bytes)} bytes).")

    duration_sec = 0.0
    if clean_fmt == "wav":
        if audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
            raise RuntimeError("Tiiny TTS response did not start with a valid RIFF/WAVE header.")
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                duration_sec = round(frames / float(rate), 3) if rate > 0 else 0.0
        except wave.Error as exc:
            raise RuntimeError(f"Invalid WAV stream from Tiiny TTS: {exc}") from exc

    mime_map = {"wav": "audio/wav", "mp3": "audio/mpeg", "pcm": "audio/pcm"}
    return {
        "audio_bytes": audio_bytes,
        "mime_type": mime_map.get(clean_fmt, "application/octet-stream"),
        "duration_sec": duration_sec,
        "model": clean_model,
        "voice_cloned": is_clone,
    }


def ocr_tiiny_image(
    base_url: str,
    image_path: Path | str,
    *,
    model: str = TIINY_OCR_MODEL,
    priority: str = "interactive",
    timeout: float = 25.0,
    api_key: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """
    Run PaddlePaddle/PP-OCRv6-Medium OCR via Tiiny `POST /v1/ocr` on a panel image
    to detect unwanted baked-in subtitles, speech bubbles, or garbled text.
    """
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"OCR image not found: {src}")

    with Image.open(src) as im:
        rgb = im.convert("RGB")
        try:
            img_w, img_h = rgb.size
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            img_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        finally:
            rgb.close()

    clean_model = (model or TIINY_OCR_MODEL).strip() or TIINY_OCR_MODEL
    payload = {
        "model": clean_model,
        "image": img_b64,
        # Disable PP-DocLayoutV3 document-block segmentation so full-bleed comic panels
        # are never classified as `type="image"` with `ocr_skipped=true`.
        "use_layout": False,
    }
    url = tiiny_lane_url(base_url, "/v1/ocr", priority=priority, caller=caller)
    headers = tiiny_headers(priority=priority, caller=caller, api_key=api_key, json_content=True)

    raw_bytes = _http_bytes("POST", url, payload=payload, headers=headers, timeout=timeout)
    data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    items = data.get("data") if isinstance(data, dict) else None
    first = items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else {}
    raw_lines = first.get("lines") if isinstance(first.get("lines"), list) else []

    parsed_lines: list[dict[str, Any]] = []
    for ln in raw_lines:
        if not isinstance(ln, dict):
            continue
        if str(ln.get("type") or "").strip().lower() == "image":
            continue
        txt = str(ln.get("text") or "").strip()
        if not txt:
            continue
        try:
            score = float(ln.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        box = ln.get("box")
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            poly = ln.get("poly")
            if isinstance(poly, (list, tuple)) and len(poly) >= 3:
                try:
                    xs = [float(pt[0]) for pt in poly if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                    ys = [float(pt[1]) for pt in poly if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                    if xs and ys:
                        box = [min(xs), min(ys), max(xs), max(ys)]
                except (TypeError, ValueError):
                    box = None
        norm_box: tuple[float, float, float, float] | None = None
        if isinstance(box, (list, tuple)) and len(box) == 4 and img_w > 0 and img_h > 0:
            try:
                bx0 = max(0.0, min(1.0, float(box[0]) / float(img_w)))
                by0 = max(0.0, min(1.0, float(box[1]) / float(img_h)))
                bx1 = max(0.0, min(1.0, float(box[2]) / float(img_w)))
                by1 = max(0.0, min(1.0, float(box[3]) / float(img_h)))
                if bx1 > bx0 and by1 > by0:
                    norm_box = (round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4))
            except (TypeError, ValueError):
                norm_box = None
        parsed_lines.append(
            {
                "text": txt,
                "score": round(score, 4),
                "box": list(box) if isinstance(box, (list, tuple)) else None,
                "norm_box": norm_box,
            }
        )

    return {
        "model": str(data.get("model") or clean_model) if isinstance(data, dict) else clean_model,
        "text": str(first.get("text") or "").strip(),
        "lines": parsed_lines,
        "width": img_w,
        "height": img_h,
    }


def _clean_booru_to_prose_clauses(chunks_or_prompt: str | list[str]) -> tuple[list[str], bool]:
    if isinstance(chunks_or_prompt, (list, tuple)):
        raw_joined = ", ".join(str(c).strip() for c in chunks_or_prompt if str(c).strip())
    else:
        raw_joined = str(chunks_or_prompt or "").strip()

    low_all = raw_joined.lower()
    is_no_humans = bool(re.search(r"\b(no[_\s]+humans|empty scene|scenery only)\b", low_all))

    cleaned = raw_joined.replace("\n", ", ")
    for _ in range(3):
        cleaned = re.sub(r"\(([^():]+):\s*[0-9.]+\)", r"\1", cleaned)
    cleaned = re.sub(r":\s*[0-9]+(?:\.[0-9]+)?", "", cleaned)
    cleaned = re.sub(r"[\[\]]", "", cleaned)

    clauses: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[,;]+", cleaned):
        tok = re.sub(r"\s+", " ", part).strip(" .()")
        if not tok:
            continue
        tok_low = tok.lower()
        if tok_low in _BOORU_META_TAGS:
            continue
        if tok_low in seen:
            continue
        seen.add(tok_low)
        clauses.append(tok)

    return clauses, is_no_humans


def adapt_chunks_to_zimage_prompt(
    chunks_or_prompt: str | list[str],
    mode: str = "environment",
    character_name: str = "",
    art_style: str = "crisp full-color anime illustration",
    sheet_layout: str = "auto",
) -> str:
    """
    Convert 4-chunk SDXL/Booru prompts into natural-language prose suited for
    `Tongyi-MAI/Z-Image-Turbo` (scenery/environment) or
    `YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet` (`CharacterDesignIZT`).
    """
    clauses, is_no_humans = _clean_booru_to_prose_clauses(chunks_or_prompt)
    prose_body = (
        ", ".join(clauses)
        if clauses
        else "detailed atmospheric sci-fi laboratory interior with dramatic lighting"
    )
    clean_style = (art_style or "crisp full-color anime illustration").strip()
    layout_low = str(sheet_layout or "auto").strip().lower()

    if mode == "character_sheet":
        subj = (character_name or "the character").strip()
        if layout_low in ("portrait", "square"):
            return (
                f"{clean_style} full-body character reference portrait of {subj}, "
                f"clean solid pure white studio background. Appearance and outfit: {prose_body}. "
                f"Single centered head-to-toe front-facing A-pose with feet and shoes clearly visible, "
                f"flat even studio lighting, no floating heads, no color swatches, no text, no watermarks."
            )
        return (
            f"CharacterDesignIZT, character reference turnaround sheet of {subj}, {clean_style}, "
            f"clean solid pure white studio background. Appearance and outfit: {prose_body}. "
            f"Strictly 3 consistent full-body views arranged horizontally in a clean row at identical height: "
            f"(1) front view, (2) 90-degree side profile view, (3) back view, all in a neutral standing A-pose "
            f"with feet and shoes visible, 100% identical outfit and colors on all 3 views. "
            f"NO floating heads, NO expression inset grid, NO color palette swatches, no text, no watermarks."
        )

    if mode == "character":
        return (
            f"{clean_style} comic panel illustration: {prose_body}. "
            f"Expressive character acting, coherent hands and facial features, cohesive cinematic lighting, "
            f"clean ink linework, no text, no speech bubbles, no watermarks."
        )

    suffix = (
        " Empty architectural environment with zero people or human figures visible."
        if is_no_humans
        else ""
    )
    return (
        f"{clean_style} background art: {prose_body}. "
        f"Rich architectural geometry, cohesive atmospheric lighting, crisp linework and depth.{suffix}"
    )


def _encode_reference_image_data_uri(img_path: Path | str, max_dim: int = 1024) -> str:
    """Load an image via Pillow, assert non-trivial geometry (>=16x16), resize <= `max_dim`, and encode as data URI."""
    p = Path(img_path)
    if not p.is_file():
        raise FileNotFoundError(f"Reference image not found: {p}")
    with Image.open(p) as im:
        w, h = im.size
        if w < 16 or h < 16:
            raise ValueError(
                f"Directive 5 violation: reference image {p.name} too small ({w}x{h})."
            )
        rgb = im.convert("RGB")
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            new_w = max(16, int(round(w * scale)))
            new_h = max(16, int(round(h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        raw = buf.getvalue()
        mime = "png"
        if len(raw) > 900_000:
            jbuf = io.BytesIO()
            rgb.save(jbuf, format="JPEG", quality=92, optimize=True)
            raw = jbuf.getvalue()
            mime = "jpeg"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def adapt_chunks_to_qwen_image_prompt(
    chunks_or_prompt: str | list[str],
    reference_labels: list[str] | None = None,
    panel_type: str = "character",
    shot_scale: str = "medium_shot",
    art_style: str = "crisp full-color anime comic illustration",
) -> str:
    """
    Convert 4-chunk panel specs into natural-language prose for
    `abenzerps/Qwen-Image-2.1-Uncensored-Quantized`, anchoring any attached
    cast-sheet reference images explicitly.
    """
    clauses, is_no_humans = _clean_booru_to_prose_clauses(chunks_or_prompt)
    clean_style = (art_style or "crisp full-color anime comic illustration").strip()
    scale_label = str(shot_scale or "medium_shot").replace("_", " ").strip()
    labels = [str(lbl).strip() for lbl in (reference_labels or []) if str(lbl).strip()]
    is_bw_style = any(
        tok in clean_style.lower()
        for tok in (
            "black-and-white",
            "black and white",
            "monochrome",
            "b&w",
            "bw manga",
            "bw_manga",
            "grayscale",
            "greyscale",
            "screentone",
        )
    )

    if (panel_type or "").strip().lower() == "environment" and not labels:
        prose_body = (
            ", ".join(clauses)
            if clauses
            else "detailed atmospheric sci-fi environment with dramatic lighting"
        )
        no_human_note = (
            " Empty environment with zero people or human figures visible."
            if is_no_humans or "no humans" not in prose_body.lower()
            else ""
        )
        env_tone = (
            "High-contrast black-and-white monochrome manga ink and screentone shadows, strictly monochrome with no color"
            if is_bw_style
            else "Cohesive cinematic lighting, rich architectural detail"
        )
        return (
            f"{clean_style} ({scale_label}) comic panel background: {prose_body}. "
            f"{env_tone}, clean linework, no text, no speech bubbles, no watermarks.{no_human_note}"
        )

    prose_body = (
        ", ".join(clauses)
        if clauses
        else "expressive character action pose in atmospheric comic lighting"
    )
    closing_style = (
        "Crisp black-and-white monochrome manga ink panel art, high-contrast screentone shading, "
        "clean linework, coherent hands and facial expression, strictly monochrome with no color, "
        "no text, no speech bubbles, no watermarks."
        if is_bw_style
        else "Crisp full-color manga comic panel art, clean linework, coherent hands and facial expression, "
        "no text, no speech bubbles, no watermarks."
    )

    if labels:
        ref_phrases = [
            f"Reference Image {idx} ({lbl})" for idx, lbl in enumerate(labels[:10], start=1)
        ]
        if len(ref_phrases) == 1:
            ref_intro = (
                f"Using the exact character appearance, face, hair, eyes, and outfit design from {ref_phrases[0]}, "
                f"compose a {scale_label} {clean_style} comic panel: "
            )
        else:
            joined_refs = ", ".join(ref_phrases[:-1]) + f" and {ref_phrases[-1]}"
            ref_intro = (
                f"Using the exact character designs, faces, hair, eyes, and outfits from {joined_refs}, "
                f"show ALL {len(ref_phrases)} characters together in one unified shared {scale_label} {clean_style} comic panel "
                f"(keep every character visually distinct with their own exact species, face, and outfit — never omit a referenced character or blend traits between characters): "
            )
        return f"{ref_intro}{prose_body}. {closing_style}"

    return f"{clean_style} ({scale_label}) comic panel: {prose_body}. {closing_style}"


def adapt_cast_sheet_to_qwen_prompt(
    chunks_or_prompt: str | list[str],
    *,
    character_name: str = "",
    art_style: str = "",
    sheet_layout: str = "portrait",
    has_reference: bool = False,
) -> str:
    """
    Format Cast Bible fields into clean character-sheet prose for Qwen-Image-2.1
    without injecting comic-panel or anime-only boilerplate.
    """
    clauses, _ = _clean_booru_to_prose_clauses(chunks_or_prompt)
    prose_body = ", ".join(clauses) if clauses else "distinctive character design"
    subj = (character_name or "the character").strip()
    clean_style = str(art_style or "").strip()
    style_prefix = f"{clean_style}, " if clean_style else ""
    layout_low = str(sheet_layout or "portrait").strip().lower()

    if has_reference:
        if layout_low == "turnaround":
            return (
                f"Character turnaround reference sheet of {subj}, {style_prefix}"
                f"clean solid white studio background. Using the exact face, hairstyle, eye color, "
                f"and proportions from Reference Image 1, show three consistent full-body views "
                f"(front view, side profile, and back view) side-by-side: {prose_body}. "
                f"No text, no watermarks."
            )
        return (
            f"Character reference portrait of {subj}, {style_prefix}"
            f"clean solid white studio background. Using the exact face, hairstyle, eye color, "
            f"and identity from Reference Image 1, render a refined full-body character sheet pose: "
            f"{prose_body}. No text, no watermarks."
        )

    if layout_low == "turnaround":
        return (
            f"Character turnaround reference sheet of {subj}, {style_prefix}"
            f"clean solid white studio background. Structured multi-view sheet showing three consistent "
            f"full-body views (front view, side profile, and back view) side-by-side: {prose_body}. "
            f"Coherent hands and facial features, no text, no watermarks."
        )
    return (
        f"Character reference sheet portrait of {subj}, {style_prefix}"
        f"clean solid white studio background. Single centered head-to-toe front-facing reference pose: "
        f"{prose_body}. Coherent hands and facial features, no text, no watermarks."
    )


def _clamp_zimage_dimensions(
    width: int, height: int, max_ceil32_tokens: int = 9216
) -> tuple[int, int]:
    """Ensure 64px alignment and diffusion model's token ceiling."""
    if width < 64 or height < 64 or width % 64 != 0 or height % 64 != 0:
        raise ValueError(f"Panel dimensions {width}x{height} must be >= 64 and 64px-aligned.")

    def _ceil32_units(w: int, h: int) -> int:
        raw = (w // 16) * (h // 16)
        return int(math.ceil(raw / 32.0) * 32)

    cur_w, cur_h = width, height
    while _ceil32_units(cur_w, cur_h) > max_ceil32_tokens and (cur_w > 64 or cur_h > 64):
        scale = math.sqrt(max_ceil32_tokens / float(max(1, _ceil32_units(cur_w, cur_h)))) * 0.96
        cur_w = max(64, (int(cur_w * scale) // 64) * 64)
        cur_h = max(64, (int(cur_h * scale) // 64) * 64)
    return cur_w, cur_h


def generate_tiiny_image(
    base_url: str,
    prompt: str,
    out_path: Path,
    model_id: str = TIINY_ZIMAGE_MODEL,
    width: int = 1024,
    height: int = 1024,
    priority: str = "interactive",
    timeout: float = 180.0,
    npu_cap: int = TIINY_NPU_CAP,
    negative_prompt: str | None = None,
    seed: int | None = None,
    steps: int | None = None,
    reference_image_paths: list[Path | str] | None = None,
    max_ceil32_tokens: int | None = None,
    ensure_loaded: bool = True,
    *,
    api_key: str | None = None,
    caller: str | None = None,
    cancel_event: threading.Event | None = None,
    crop_center: tuple[float, float] = (0.5, 0.35),
) -> dict[str, Any]:
    """
    Generate an image on Tiiny (`POST /v1/images/generations`, `n=1`) with NPU budget guard,
    optional `images[]` reference chaining (up to 10 images), launch warm-up retry,
    Directive 5 64px-alignment assertions, and PNG verification.
    """
    if width < 64 or height < 64 or width % 64 != 0 or height % 64 != 0:
        raise ValueError(
            f"Directive 5 violation: width={width}, height={height} must be 64px-aligned."
        )
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Tiiny image render cancelled.")

    is_qwen_model = "qwen-image" in (model_id or "").lower() or "qwen_image" in (model_id or "").lower()
    valid_ref_count = sum(1 for r in (reference_image_paths or []) if r and Path(r).is_file())
    has_refs = valid_ref_count > 0
    # On NPU, Qwen-Image with reference images needs tighter latent & ref budgets as ref count grows
    # (1 ref: 9216 tokens / 512px; 2 refs: 7680 / 448px; 3+ refs: 6144 / 384px) so multi-character panels
    # finish reliably without timing out on the HTTP read window.
    if max_ceil32_tokens is not None:
        resolved_tokens = int(max_ceil32_tokens)
    elif is_qwen_model and has_refs:
        resolved_tokens = 9216 if valid_ref_count <= 1 else (7680 if valid_ref_count == 2 else 6144)
    elif is_qwen_model:
        resolved_tokens = 16896
    else:
        resolved_tokens = 9216
    render_w, render_h = _clamp_zimage_dimensions(
        width, height, max_ceil32_tokens=resolved_tokens
    )
    t0 = time.time()

    art_mode_warmup = False
    if ensure_loaded:
        launch_info = ensure_tiiny_model_loaded(
            base_url,
            model_id,
            npu_cap=npu_cap,
            api_key=api_key,
            caller=caller,
        )
        just_launched = launch_info.get("status") == "launched"
    else:
        just_launched = False
        with _ART_MODE_STATE_LOCK:
            if (
                int(_ART_MODE_STATE.get("depth") or 0) > 0
                and _ART_MODE_STATE.get("target_model") == model_id
                and bool(_ART_MODE_STATE.get("just_launched"))
            ):
                art_mode_warmup = True
                _ART_MODE_STATE["just_launched"] = False

    gen_url = tiiny_lane_url(base_url, "/v1/images/generations", priority=priority, caller=caller)
    headers = tiiny_headers(priority=priority, caller=caller, api_key=api_key, json_content=True)
    payload: dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "size": f"{render_w}x{render_h}",
        "n": 1,
        "response_format": "b64_json",
    }
    if negative_prompt and str(negative_prompt).strip():
        payload["negative_prompt"] = str(negative_prompt).strip()
    if seed is not None:
        payload["seed"] = int(seed)
    if steps is not None:
        payload["steps"] = int(steps)

    encoded_refs: list[str] = []
    if is_qwen_model:
        ref_max_dim = 512 if valid_ref_count <= 1 else (448 if valid_ref_count == 2 else 384)
    else:
        ref_max_dim = 1024
    if reference_image_paths:
        for ref_item in reference_image_paths:
            if len(encoded_refs) >= 10:
                break
            p_ref = Path(ref_item)
            if p_ref.is_file():
                encoded_refs.append(_encode_reference_image_data_uri(p_ref, max_dim=ref_max_dim))
        if encoded_refs:
            payload["images"] = encoded_refs

    max_attempts = 3 if (just_launched or art_mode_warmup) else 1
    data: dict[str, Any] | None = None
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Tiiny image render cancelled.")
        try:
            data = _http_json("POST", gen_url, payload=payload, headers=headers, timeout=timeout)
            break
        except urllib.error.HTTPError as http_err:
            code = http_err.code
            detail = http_err.read().decode("utf-8", errors="replace").strip()
            http_err.close()
            if code in (502, 504):
                _trip_circuit(base_url, f"HTTP {code}")
                raise RuntimeError(
                    f"Tiiny image generation HTTP {code}: {detail[:260]}"
                ) from http_err
            if just_launched:
                transient_warmup = (
                    code in (500, 503)
                    or "backend fail" in detail.lower()
                    or "xh2a" in detail.lower()
                )
            elif art_mode_warmup:
                transient_warmup = (
                    code == 503
                    or "backend fail" in detail.lower()
                    or "xh2a" in detail.lower()
                )
            else:
                transient_warmup = False
            last_err = RuntimeError(f"Tiiny image generation HTTP {code}: {detail[:260]}")
            if transient_warmup and attempt + 1 < max_attempts:
                time.sleep(4.0)
                continue
            raise last_err from http_err
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            _trip_circuit(base_url, f"{type(exc).__name__}: {exc}")
            raise RuntimeError(f"Tiiny image connection error: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("data"), list) or not data["data"]:
        raise RuntimeError(f"Tiiny image response missing data[0]: {str(data)[:240]}")

    item0 = data["data"][0]
    raw_bytes: bytes | None = None
    if isinstance(item0, dict) and item0.get("b64_json"):
        raw_bytes = base64.b64decode(item0["b64_json"])
    elif isinstance(item0, dict) and item0.get("url"):
        img_url = str(item0["url"]).strip()
        if img_url.startswith("/"):
            img_url = f"{base_url.rstrip('/')}{img_url}"
        parsed_img = urllib.parse.urlparse(img_url)
        if parsed_img.scheme.lower() not in {"http", "https"} or not parsed_img.netloc:
            raise ValueError(f"Refusing to fetch image from non-HTTP(S) URL scheme: {parsed_img.scheme!r}")
        origin_netloc = urllib.parse.urlparse(base_url).netloc.lower()
        dl_headers = (
            tiiny_headers(priority=priority, caller=caller, api_key=api_key, json_content=False)
            if origin_netloc and parsed_img.netloc.lower() == origin_netloc
            else {}
        )
        req = urllib.request.Request(img_url, headers=dl_headers)
        max_image_bytes = 50 * 1024 * 1024
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read(max_image_bytes + 1)
        if len(raw_bytes) > max_image_bytes:
            raise RuntimeError("Tiiny image download exceeded 50 MiB limit.")

    if not raw_bytes:
        raise RuntimeError("Tiiny image response returned empty image bytes.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        iw, ih = rgb.size
        if (iw, ih) != (width, height):
            if ih and abs((iw / ih) - (width / height)) > 0.015:
                rgb = ImageOps.fit(
                    rgb,
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                    centering=crop_center,
                )
            else:
                rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        rgb.save(out_path, "PNG")

    with Image.open(out_path) as saved_im:
        if saved_im.size != (width, height):
            raise RuntimeError(
                f"Saved Tiiny image size {saved_im.size} != expected {(width, height)}"
            )

    return {
        "ok": True,
        "model": model_id,
        "width": width,
        "height": height,
        "render_size": [render_w, render_h],
        "reference_count": len(encoded_refs),
        "image_path": str(out_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def generate_tiiny_character_sheet(
    base_url: str,
    *,
    out_path: Path,
    character_name: str,
    description: str | list[str],
    art_style: str = "crisp full-color anime illustration",
    width: int = 1024,
    height: int = 1024,
    priority: str = "interactive",
    npu_cap: int = TIINY_NPU_CAP,
    api_key: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Generate a 3-view character turnaround + expression sheet using `CharacterDesignIZT`."""
    prompt_used = adapt_chunks_to_zimage_prompt(
        description,
        mode="character_sheet",
        character_name=character_name,
        art_style=art_style,
    )
    res = generate_tiiny_image(
        base_url=base_url,
        prompt=prompt_used,
        out_path=out_path,
        model_id=TIINY_CHARSHEET_MODEL,
        width=width,
        height=height,
        priority=priority,
        npu_cap=npu_cap,
        api_key=api_key,
        caller=caller,
    )
    res["prompt_used"] = prompt_used
    res["character_name"] = character_name
    return res


class TiinyAdapter:
    """Unified Image + Writer adapter for Tiiny AI NPU brokers."""

    adapter_type: ClassVar[str] = "tiiny_ai"

    def _urls_for_engine(self, engine: EngineConfig) -> list[str]:
        urls: list[str] = []
        if engine.endpoint and engine.endpoint.strip():
            urls.append(engine.endpoint.strip().rstrip("/"))
        extra_urls = (engine.extra or {}).get("urls")
        if isinstance(extra_urls, list):
            for u in extra_urls:
                s = str(u or "").strip().rstrip("/")
                if s and s not in urls:
                    urls.append(s)
        return urls

    def _api_key_for_engine(self, engine: EngineConfig) -> str | None:
        env_name = engine.api_key_env or engine.secret_env
        if env_name:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return None

    def _caller_for_engine(self, engine: EngineConfig) -> str | None:
        raw = (engine.extra or {}).get("caller")
        return str(raw).strip() if raw else None

    def resolve_charsheet_model(self, engine: EngineConfig) -> str | None:
        """Return `TIINY_CHARSHEET_MODEL` when the Tiiny endpoint is up and has it installed."""
        try:
            info = discover_tiiny(
                urls=self._urls_for_engine(engine),
                timeout=1.2,
                include_catalog=True,
                api_key=self._api_key_for_engine(engine),
                npu_cap=engine.npu_cap_pct,
                caller=self._caller_for_engine(engine),
            )
        except Exception:
            return None
        if info.get("up") and info.get("charsheet_available"):
            return TIINY_CHARSHEET_MODEL
        return None

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        urls = self._urls_for_engine(engine)
        api_key = self._api_key_for_engine(engine)
        caller = self._caller_for_engine(engine)
        info = discover_tiiny(
            urls=urls,
            timeout=2.5,
            include_catalog=True,
            api_key=api_key,
            npu_cap=engine.npu_cap_pct,
            caller=caller,
        )
        up = bool(info.get("up"))
        chat_models = list(info.get("chat_models") or [])
        image_models = list(info.get("image_models") or [])
        vlm_models = list(info.get("vlm_models") or [])
        running_models = list(info.get("running_models") or [])

        all_models = list(chat_models)
        for im_m in image_models:
            if im_m not in all_models:
                all_models.append(im_m)

        running_chat = list(info.get("running_chat_models") or [])
        active_model = (
            running_chat[0]
            if running_chat
            else (chat_models[0] if chat_models else (image_models[0] if image_models else engine.default_model))
        )
        npu_used = int(info.get("npu_used") or 0)
        npu_cap = int(engine.npu_cap_pct)
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online" if up else "offline",
            online=up,
            url=info.get("url") or engine.endpoint,
            protocol="http",
            active_model=active_model,
            models=all_models,
            vlm_models=vlm_models,
            loaded_models=running_models,
            npu_used=npu_used if up else None,
            npu_cap=npu_cap,
            npu_headroom=max(0, npu_cap - npu_used) if up else None,
            details=info,
            error=None if up else str(info.get("reason") or "Tiiny NPU unreachable"),
        )

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        urls = self._urls_for_engine(engine)
        api_key = self._api_key_for_engine(engine)
        caller = self._caller_for_engine(engine)

        info = discover_tiiny(
            urls=urls,
            timeout=5.0,
            include_catalog=True,
            api_key=api_key,
            npu_cap=engine.npu_cap_pct,
            caller=caller,
        )
        if not info.get("up"):
            reason_low = str(info.get("reason") or "").lower()
            if "circuit open" in reason_low and "timeout" in reason_low:
                # Half-open recovery probe: an earlier slow inference may have tripped a transient
                # read timeout while the broker itself is already ready for the next request.
                info = discover_tiiny(
                    urls=urls,
                    timeout=5.0,
                    include_catalog=True,
                    api_key=api_key,
                    npu_cap=engine.npu_cap_pct,
                    caller=caller,
                    bypass_circuit=True,
                )
        if not info.get("up") or not info.get("url"):
            raise RuntimeError(
                f"Tiiny NPU offline or unreachable: {info.get('reason') or engine.endpoint}"
            )

        base_url = str(info["url"])
        is_cast_sheet_req = str(req.panel_id or "").startswith("cast_")
        extra_image_default = (
            ""
            if is_cast_sheet_req
            else str((engine.extra or {}).get("default_image_model") or "").strip()
        )
        raw_chosen = str(req.model or extra_image_default or engine.default_model or "").strip()
        image_models_set = {
            str(m).strip().lower() for m in (info.get("image_models") or []) if str(m).strip()
        }
        chosen_low = raw_chosen.lower()
        looks_like_tiiny_image = bool(raw_chosen) and (
            chosen_low in image_models_set
            or any(
                tok in chosen_low
                for tok in ("characterdesignsheet", "z-image", "z_image", "qwen-image", "qwen_image")
            )
        )
        chosen = raw_chosen if looks_like_tiiny_image else ""
        if not chosen:
            if is_cast_sheet_req and info.get("charsheet_available"):
                chosen = TIINY_CHARSHEET_MODEL
            elif req.panel_type != "environment" and req.reference_images and info.get("qwen_image_available"):
                chosen = TIINY_QWEN_IMAGE_MODEL
            else:
                chosen = TIINY_ZIMAGE_MODEL

        use_qwen_art = (
            "qwen-image" in chosen.lower()
            or "qwen_image" in chosen.lower()
            or (
                bool(req.reference_images)
                and req.panel_type != "environment"
                and chosen == TIINY_QWEN_IMAGE_MODEL
            )
        )
        if use_qwen_art and "qwen" not in chosen.lower():
            chosen = TIINY_QWEN_IMAGE_MODEL

        cancel_ev = req.cancel_event or threading.Event()
        with _ACTIVE_CANCEL_LOCK:
            _ACTIVE_CANCEL_EVENTS.setdefault(engine.id, set()).add(cancel_ev)

        try:
            if emit_event is not None:
                emit_event(
                    "render.signpost",
                    {
                        "job_id": req.job_id,
                        "slot_id": req.slot_id,
                        "panel_id": req.panel_id,
                        "page_number": req.page_number,
                        "step": 0,
                        "total_steps": req.steps,
                        "pct": 10,
                        "stage": "starting",
                    },
                )

            prompt_src: str | list[str] = (
                list(req.chunks)
                if any(c.strip() for c in req.chunks)
                else (req.prompt or "")
            )
            if use_qwen_art:
                if req.raw_prompt_override and (req.prompt or "").strip():
                    qwen_prompt = str(req.prompt).strip()
                elif is_cast_sheet_req:
                    char_name = (
                        str(req.chunks[0]).split(",")[0].strip()
                        if req.chunks and str(req.chunks[0]).strip()
                        else ""
                    )
                    qwen_prompt = adapt_cast_sheet_to_qwen_prompt(
                        prompt_src,
                        character_name=char_name,
                        art_style=req.art_style or "",
                        sheet_layout=req.sheet_layout or "portrait",
                        has_reference=bool(req.reference_images),
                    )
                else:
                    qwen_prompt = adapt_chunks_to_qwen_image_prompt(
                        prompt_src,
                        reference_labels=list(req.reference_labels),
                        panel_type=req.panel_type,
                        shot_scale=req.shot_scale,
                        art_style=req.art_style or "crisp full-color anime comic illustration",
                    )
                try:
                    tiiny_ref_paths = [Path(p) for p in req.reference_images if p and Path(p).is_file()]
                    if tiiny_ref_paths and not is_cast_sheet_req:
                        from panelpress.adapters.drawthings_grpc import (
                            prepare_kontext_reference_images,
                        )

                        crop_cache = req.out_path.parent.parent / "ref_crops"
                        tiiny_ref_paths = prepare_kontext_reference_images(
                            tiiny_ref_paths,
                            crop_cache,
                            shot_scale=req.shot_scale,
                            prompt=req.prompt or " ".join(c for c in req.chunks if c),
                            canonical_wardrobes=req.canonical_wardrobes,
                            reference_labels=req.reference_labels,
                        )

                    with tiiny_art_mode(
                        base_url,
                        chosen,
                        npu_cap=engine.npu_cap_pct,
                        api_key=api_key,
                        caller=caller,
                    ):
                        if emit_event is not None:
                            emit_event(
                                "render.signpost",
                                {
                                    "job_id": req.job_id,
                                    "slot_id": req.slot_id,
                                    "panel_id": req.panel_id,
                                    "page_number": req.page_number,
                                    "step": max(1, req.steps // 2),
                                    "total_steps": req.steps,
                                    "pct": 45,
                                    "stage": "art_mode_ready",
                                },
                            )
                        qwen_timeout = 540.0 if len(tiiny_ref_paths) >= 2 else 420.0
                        gen_res = generate_tiiny_image(
                            base_url=base_url,
                            prompt=qwen_prompt,
                            out_path=req.out_path,
                            model_id=chosen,
                            width=req.width,
                            height=req.height,
                            priority=req.priority,
                            timeout=qwen_timeout,
                            npu_cap=engine.npu_cap_pct,
                            negative_prompt=req.negative_prompt,
                            seed=req.seed,
                            reference_image_paths=tiiny_ref_paths,
                            ensure_loaded=False,
                            api_key=api_key,
                            caller=caller,
                            cancel_event=cancel_ev,
                            crop_center=req.crop_center,
                        )
                except Exception as qwen_exc:
                    if (
                        not req.model_explicit
                        and not is_cast_sheet_req
                        and info.get("zimage_available")
                        and not cancel_ev.is_set()
                        and ("timed out" in str(qwen_exc).lower() or "timeout" in str(qwen_exc).lower())
                    ):
                        chosen = TIINY_ZIMAGE_MODEL
                        compiled_fallback_src: str | list[str] = (
                            str(req.prompt).strip() if (req.prompt or "").strip() else prompt_src
                        )
                        z_fallback_prompt = adapt_chunks_to_zimage_prompt(
                            compiled_fallback_src,
                            mode="character" if req.panel_type != "environment" else "environment",
                            art_style=req.art_style or "crisp full-color anime illustration",
                        )
                        gen_res = generate_tiiny_image(
                            base_url=base_url,
                            prompt=z_fallback_prompt,
                            out_path=req.out_path,
                            model_id=chosen,
                            width=req.width,
                            height=req.height,
                            priority=req.priority,
                            timeout=240.0,
                            npu_cap=engine.npu_cap_pct,
                            negative_prompt=req.negative_prompt,
                            seed=req.seed,
                            ensure_loaded=True,
                            api_key=api_key,
                            caller=caller,
                            cancel_event=cancel_ev,
                            crop_center=req.crop_center,
                        )
                    else:
                        raise
            else:
                is_charsheet_model = "characterdesignsheet" in chosen.lower() or (
                    is_cast_sheet_req and chosen.lower() == TIINY_CHARSHEET_MODEL.lower()
                )
                if is_charsheet_model:
                    char_name = (
                        str(req.chunks[0]).split(",")[0].strip()
                        if req.chunks and str(req.chunks[0]).strip()
                        else ""
                    )
                    z_prompt = (
                        str(req.prompt).strip()
                        if req.raw_prompt_override and (req.prompt or "").strip()
                        else adapt_chunks_to_zimage_prompt(
                            prompt_src,
                            mode="character_sheet",
                            character_name=char_name,
                            art_style=req.art_style or "crisp full-color anime illustration",
                            sheet_layout=req.sheet_layout or "auto",
                        )
                    )
                    with tiiny_art_mode(
                        base_url,
                        chosen,
                        npu_cap=engine.npu_cap_pct,
                        api_key=api_key,
                        caller=caller,
                    ):
                        gen_res = generate_tiiny_image(
                            base_url=base_url,
                            prompt=z_prompt,
                            out_path=req.out_path,
                            model_id=chosen,
                            width=req.width,
                            height=req.height,
                            priority=req.priority,
                            npu_cap=engine.npu_cap_pct,
                            negative_prompt=req.negative_prompt,
                            seed=req.seed,
                            ensure_loaded=False,
                            api_key=api_key,
                            caller=caller,
                            cancel_event=cancel_ev,
                            crop_center=req.crop_center,
                        )
                else:
                    if req.raw_prompt_override and (req.prompt or "").strip():
                        z_prompt = str(req.prompt).strip()
                    elif is_cast_sheet_req:
                        char_name = (
                            str(req.chunks[0]).split(",")[0].strip()
                            if req.chunks and str(req.chunks[0]).strip()
                            else ""
                        )
                        z_prompt = adapt_chunks_to_zimage_prompt(
                            prompt_src,
                            mode="character_sheet",
                            character_name=char_name,
                            art_style=req.art_style or "crisp full-color anime illustration",
                            sheet_layout=req.sheet_layout or "portrait",
                        )
                    else:
                        z_src: str | list[str] = (
                            str(req.prompt).strip() if (req.prompt or "").strip() else prompt_src
                        )
                        z_prompt = adapt_chunks_to_zimage_prompt(
                            z_src,
                            mode="character" if req.panel_type != "environment" else "environment",
                            art_style=req.art_style or "crisp full-color anime illustration",
                        )
                    z_needed_npu = int((info.get("model_npu_map") or {}).get(chosen) or 23)
                    z_running = set(info.get("running_models") or [])
                    z_needs_art_mode = (
                        chosen not in z_running
                        and (int(info.get("npu_used") or 0) + z_needed_npu > int(engine.npu_cap_pct))
                    )
                    if z_needs_art_mode:
                        with tiiny_art_mode(
                            base_url,
                            chosen,
                            npu_cap=engine.npu_cap_pct,
                            api_key=api_key,
                            caller=caller,
                        ):
                            gen_res = generate_tiiny_image(
                                base_url=base_url,
                                prompt=z_prompt,
                                out_path=req.out_path,
                                model_id=chosen,
                                width=req.width,
                                height=req.height,
                                priority=req.priority,
                                npu_cap=engine.npu_cap_pct,
                                negative_prompt=req.negative_prompt,
                                seed=req.seed,
                                ensure_loaded=False,
                                api_key=api_key,
                                caller=caller,
                                cancel_event=cancel_ev,
                                crop_center=req.crop_center,
                            )
                    else:
                        gen_res = generate_tiiny_image(
                            base_url=base_url,
                            prompt=z_prompt,
                            out_path=req.out_path,
                            model_id=chosen,
                            width=req.width,
                            height=req.height,
                            priority=req.priority,
                            npu_cap=engine.npu_cap_pct,
                            negative_prompt=req.negative_prompt,
                            seed=req.seed,
                            ensure_loaded=True,
                            api_key=api_key,
                            caller=caller,
                            cancel_event=cancel_ev,
                            crop_center=req.crop_center,
                        )

            if emit_event is not None:
                emit_event(
                    "render.signpost",
                    {
                        "job_id": req.job_id,
                        "slot_id": req.slot_id,
                        "panel_id": req.panel_id,
                        "page_number": req.page_number,
                        "step": req.steps,
                        "total_steps": req.steps,
                        "pct": 95,
                        "stage": "image_decoded",
                    },
                )

            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=chosen,
                sampler="tiiny_npu",
                steps=req.steps,
                cfg_scale=req.cfg_scale,
                is_inpaint=False,
                elapsed_sec=round(time.time() - t0, 2),
                metadata={
                    "render_size": gen_res.get("render_size"),
                    "reference_count": gen_res.get("reference_count", 0),
                },
            )
        finally:
            with _ACTIVE_CANCEL_LOCK:
                ev_set = _ACTIVE_CANCEL_EVENTS.get(engine.id)
                if ev_set is not None:
                    ev_set.discard(cancel_ev)

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        if req.is_masked:
            if req.mask_path is not None:
                from panelpress.adapters.drawthings_grpc import encode_mask_to_ccv_tensor

                encode_mask_to_ccv_tensor(
                    req.mask_path, width=req.width, height=req.height
                )
            raise NotImplementedError(
                "Tiiny NPU does not support pixel-masked inpainting; use Draw Things gRPC or unmasked refinement."
            )

        unmasked_req = AdapterRenderRequest(
            job_id=req.job_id,
            project_slug=req.project_slug,
            page_number=req.page_number,
            slot_id=req.slot_id,
            panel_id=req.panel_id,
            render_id=req.render_id,
            out_path=req.out_path,
            width=req.width,
            height=req.height,
            chunks=req.chunks,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            panel_type=req.panel_type,
            shot_scale=req.shot_scale,
            seed=req.seed,
            model=req.model or TIINY_QWEN_IMAGE_MODEL,
            sampler=req.sampler,
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            clip_skip=req.clip_skip,
            shift=req.shift,
            reference_images=[req.init_image_path, *req.reference_images[:3]],
            reference_labels=["Base Panel", *req.reference_labels[:3]],
            crop_center=req.crop_center,
            priority=req.priority,
            force_raw_knobs=req.force_raw_knobs,
            cancel_event=req.cancel_event,
        )
        res = self.render_panel(engine, unmasked_req, emit_event=emit_event)
        res.is_inpaint = True
        return res

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        del job_id
        with _ACTIVE_CANCEL_LOCK:
            events = list(_ACTIVE_CANCEL_EVENTS.get(engine_id) or ())
        count = 0
        for ev in events:
            ev.set()
            count += 1
        return count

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
    ) -> dict[str, Any]:
        if is_tiiny_art_mode_active():
            raise TiinyBusyError(
                "Tiiny NPU is occupied by active Art Mode; defer chat/VLM calls until Art Mode exits."
            )
        urls = self._urls_for_engine(engine)
        api_key = self._api_key_for_engine(engine)
        caller = self._caller_for_engine(engine)

        info = discover_tiiny(
            urls=urls,
            timeout=2.5,
            include_catalog=True,
            api_key=api_key,
            npu_cap=engine.npu_cap_pct,
            caller=caller,
        )
        if not info.get("up") or not info.get("url"):
            raise RuntimeError(
                f"Tiiny NPU unreachable: {info.get('reason') or engine.endpoint}"
            )

        base_url = str(info["url"])
        models = list(info.get("chat_models") or [])
        running_set = set(info.get("running_models") or [])
        running_chats = list(info.get("running_chat_models") or [])
        model_npu_map = dict(info.get("model_npu_map") or {})

        requested = str(model or "").strip()
        if requested.startswith("tiiny:"):
            requested = requested.split(":", 1)[1].strip()

        default_is_uncensored = bool(
            engine.default_model and _is_uncensored_model_id(engine.default_model)
        )
        if requested and (
            not models or requested in models or requested in running_set or requested == "default"
        ):
            target_model = requested
        elif engine.default_model and engine.default_model in running_chats:
            target_model = engine.default_model
        elif default_is_uncensored and (not models or engine.default_model in models):
            target_model = str(engine.default_model)
        elif running_chats:
            target_model = running_chats[0]
        elif engine.default_model and (not models or engine.default_model in models):
            target_model = engine.default_model
        elif models:
            target_model = models[0]
        else:
            target_model = requested or "default"

        if target_model != "default" and target_model not in running_set:
            try:
                launch_res = ensure_tiiny_model_loaded(
                    base_url,
                    target_model,
                    npu_cap=engine.npu_cap_pct,
                    catalog_npu_map=model_npu_map,
                    api_key=api_key,
                    caller=caller,
                )
                target_model = str(launch_res.get("model_id") or target_model)
            except RuntimeError as exc:
                if "budget guard" in str(exc).lower() and running_chats:
                    target_model = running_chats[0]
                else:
                    raise

        explicit_enable_thinking = "enable_thinking" in kwargs
        enable_thinking = bool(kwargs.get("enable_thinking", False))
        reasoning_effort = kwargs.get("reasoning_effort")
        if (
            reasoning_effort is None
            and is_qwen4_model_id(target_model)
            and not explicit_enable_thinking
        ):
            reasoning_effort = "low"
        prepared_messages = prepare_openai_multimodal_messages(messages, images=images)
        raw_res = call_tiiny_chat(
            base_url=base_url,
            messages=prepared_messages,
            model=target_model,
            tools=tools,
            tool_choice=str(kwargs.get("tool_choice") or "auto"),
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            priority=priority,
            timeout=float(kwargs.get("timeout", 240.0)),
            ensure_loaded=False,
            api_key=api_key,
            caller=caller,
        )

        raw_content_str = str(raw_res.get("raw_content") or "")
        clean_content, inline_thinking = strip_llm_thinking(raw_content_str)
        combined_reasoning = "\n\n".join(
            p for p in (str(raw_res.get("reasoning_field") or ""), inline_thinking) if p
        ).strip()
        if not clean_content and combined_reasoning:
            clean_content = combined_reasoning

        return {
            "model": str(raw_res.get("model") or target_model),
            "content": clean_content,
            "raw_content": raw_content_str,
            "reasoning": combined_reasoning or None,
            "tool_calls": list(raw_res.get("tool_calls") or []),
            "mode": "tiiny_ai",
        }

    def synthesize_speech(
        self,
        engine: EngineConfig,
        text: str,
        *,
        model: str | None = None,
        instruct: str | None = None,
        voice: str | None = None,
        ref_audio: str | Path | None = None,
        ref_text: str = "",
        response_format: str = "wav",
        priority: Literal["interactive", "background"] = "interactive",
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        urls = self._urls_for_engine(engine)
        api_key = self._api_key_for_engine(engine)
        caller = self._caller_for_engine(engine)

        info = discover_tiiny(
            urls=urls,
            timeout=5.0,
            include_catalog=True,
            api_key=api_key,
            npu_cap=engine.npu_cap_pct,
            caller=caller,
        )
        if not info.get("up"):
            reason_low = str(info.get("reason") or "").lower()
            if "circuit open" in reason_low and "timeout" in reason_low:
                # Half-open recovery probe: an earlier slow inference may have tripped a transient
                # read timeout while the broker itself is already ready for the next request.
                info = discover_tiiny(
                    urls=urls,
                    timeout=5.0,
                    include_catalog=True,
                    api_key=api_key,
                    npu_cap=engine.npu_cap_pct,
                    caller=caller,
                    bypass_circuit=True,
                )
        if not info.get("up") or not info.get("url"):
            raise RuntimeError(
                f"Tiiny NPU unreachable: {info.get('reason') or engine.endpoint}"
            )

        base_url = str(info["url"])
        tts_models = list(info.get("tts_models") or [])
        running_tts = list(info.get("running_tts_models") or [])
        target_model = str(model or "").strip()
        if target_model.startswith("tiiny:"):
            target_model = target_model.split(":", 1)[1].strip()
        if ref_audio:
            if not target_model or target_model == "default" or "voicedesign" in target_model.lower():
                base_cand = next(
                    (m for m in (running_tts + tts_models) if "base" in m.lower() and "tts" in m.lower()),
                    None,
                )
                target_model = base_cand or TIINY_TTS_CLONE_MODEL
        elif not target_model or target_model == "default":
            if running_tts:
                target_model = running_tts[0]
            elif tts_models:
                target_model = tts_models[0]
            else:
                target_model = TIINY_TTS_VOICEDESIGN_MODEL

        return synthesize_tiiny_speech(
            base_url,
            text,
            model=target_model,
            instruct=instruct,
            voice=voice,
            ref_audio=ref_audio,
            ref_text=ref_text,
            response_format=response_format,
            priority=priority,
            timeout=timeout,
            ensure_loaded=True,
            npu_cap=engine.npu_cap_pct,
            api_key=api_key,
            caller=caller,
        )

    def ocr_image(
        self,
        engine: EngineConfig,
        image_path: Path | str,
        *,
        model: str | None = None,
        priority: Literal["interactive", "background"] = "interactive",
        timeout: float = 25.0,
    ) -> dict[str, Any]:
        """Run OCR on a panel image using a resident Tiiny PP-OCR model without evicting LLMs."""
        urls = self._urls_for_engine(engine)
        api_key = self._api_key_for_engine(engine)
        caller = self._caller_for_engine(engine)

        info = discover_tiiny(
            urls=urls,
            timeout=3.0,
            include_catalog=False,
            api_key=api_key,
            npu_cap=engine.npu_cap_pct,
            caller=caller,
        )
        if not info.get("up") or not info.get("url"):
            raise RuntimeError(
                f"Tiiny NPU unreachable for OCR: {info.get('reason') or engine.endpoint}"
            )

        base_url = str(info["url"])
        running = list(info.get("running_models") or [])
        target_model = str(model or "").strip()
        if not target_model:
            ocr_running = [
                m for m in running if any(tok in m.lower() for tok in ("ocr", "paddle"))
            ]
            if not ocr_running:
                raise RuntimeError("No resident OCR model running on Tiiny NPU.")
            target_model = ocr_running[0]

        return ocr_tiiny_image(
            base_url,
            image_path,
            model=target_model,
            priority=priority,
            timeout=timeout,
            api_key=api_key,
            caller=caller,
        )
