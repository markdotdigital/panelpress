"""Writer Brain adapters for LM Studio, Ollama, OpenAI-compatible, and OpenRouter endpoints."""

from __future__ import annotations

import base64
import concurrent.futures
import copy
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

from panelpress.adapters.base import EngineProbeResult, WriterEngineAdapter
from panelpress.models import EngineConfig

VLM_HEURISTIC_TOKENS: tuple[str, ...] = (
    "vl",
    "vision",
    "llava",
    "minicpm",
    "pixtral",
    "gemma3",
    "gemma-3",
    "moondream",
    "bakllava",
    "qwen3.5",
    "qwen2.5-vl",
    "qwen3-vl",
    "internvl",
    "molmo",
    "gpt-4o",
    "gemini",
    "claude",
    "llama-4",
    "llama-3.2-vision",
)


def strip_llm_thinking(raw_text: str) -> tuple[str, str]:
    """
    Separate `<think>...</think>` (or `◁think▷...◁/think▷`) reasoning blocks
    from final assistant output — including orphan closing `</think>` prefixes
    and unclosed `<think>` tails. Returns `(clean_content, extracted_thinking)`.
    """
    text = raw_text or ""
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = (match.group(1) or "").strip()
        if inner:
            thoughts.append(inner)
        return ""

    cleaned = re.sub(r"<think>([\s\S]*?)</think>", _collect, text, flags=re.IGNORECASE)
    cleaned = re.sub(r"◁think▷([\s\S]*?)◁/think▷", _collect, cleaned)

    for close_pat in (r"</think>", r"◁/think▷"):
        m_close = None
        for m in re.finditer(close_pat, cleaned, flags=re.IGNORECASE):
            m_close = m
        if m_close is not None:
            prefix_thought = cleaned[: m_close.start()].strip()
            if prefix_thought:
                thoughts.append(prefix_thought)
            cleaned = cleaned[m_close.end() :].strip()

    for open_tag in ("<think>", "◁think▷"):
        lower_cleaned = cleaned.lower()
        think_idx = lower_cleaned.find(open_tag.lower())
        if think_idx != -1:
            fence_idx = cleaned.find("```", think_idx + len(open_tag))
            if fence_idx != -1:
                unclosed = cleaned[think_idx + len(open_tag) : fence_idx].strip()
                if unclosed:
                    thoughts.append(unclosed)
                cleaned = (cleaned[:think_idx] + cleaned[fence_idx:]).strip()
            else:
                unclosed = cleaned[think_idx + len(open_tag) :].strip()
                if unclosed:
                    thoughts.append(unclosed)
                cleaned = cleaned[:think_idx].strip()

    return cleaned.strip(), "\n\n".join(thoughts).strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """
    Extract a JSON object from LLM output even if preceded by `<think>...</think>` blocks,
    wrapped in ```json fences, or surrounded by prose containing braces.
    """
    cleaned, thinking = strip_llm_thinking(raw_text or "")
    candidates_text = [t for t in (cleaned, (raw_text or "").strip(), thinking) if t]

    for candidate in candidates_text:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        fenced_blocks = re.findall(
            r"```(?:json)?\s*([\s\S]*?)```", candidate, flags=re.IGNORECASE
        )
        for block in reversed(fenced_blocks):
            try:
                parsed = json.loads(block.strip())
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue

        decoder = json.JSONDecoder()
        top_level_dicts: list[dict[str, Any]] = []
        pos = 0
        n = len(candidate)
        while pos < n:
            brace_idx = candidate.find("{", pos)
            if brace_idx == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(candidate, brace_idx)
                if isinstance(obj, dict):
                    top_level_dicts.append(obj)
                pos = max(brace_idx + 1, end_idx)
            except Exception:
                pos = brace_idx + 1
        if top_level_dicts:
            return top_level_dicts[-1]

    raise ValueError("No valid JSON object found in LLM response")


def is_embedding_model_id(model_id: str, model_type: str | None = None) -> bool:
    if (model_type or "").strip().lower() in ("embeddings", "embedding"):
        return True
    low = (model_id or "").lower()
    return "embed" in low or "bge-" in low


def _probe_port(host: str, port: int, timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except Exception:
        return False


def _probe_url_port(base_url: str, default_port: int, timeout: float = 0.6) -> bool:
    if not base_url:
        return False
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else default_port)
    return _probe_port(host, port, timeout=timeout)


def _normalize_message_content(raw_content: Any) -> str:
    if isinstance(raw_content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text", None)
        )
    return str(raw_content or "")


def _sniff_image_mime(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "image/png"


def _encode_image_to_b64_and_data_url(item: str | bytes | Path) -> tuple[str, str]:
    if isinstance(item, Path):
        raw_bytes = item.read_bytes()
        mime = _sniff_image_mime(raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return b64, f"data:{mime};base64,{b64}"

    if isinstance(item, (bytes, bytearray)):
        raw_bytes = bytes(item)
        mime = _sniff_image_mime(raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return b64, f"data:{mime};base64,{b64}"

    stripped = str(item or "").strip()
    if stripped[:5].lower() == "data:" and "," in stripped:
        header, b64_part = stripped.split(",", 1)
        if ";base64" in header.lower():
            b64_clean = b64_part.strip()
            mime_raw = header[5:].split(";", 1)[0].strip().lower()
            mime = mime_raw or "image/png"
            return b64_clean, f"data:{mime};base64,{b64_clean}"

    if len(stripped) < 512 and "\n" not in stripped and "\r" not in stripped:
        try:
            cand = Path(stripped)
            if cand.is_file():
                raw_bytes = cand.read_bytes()
                mime = _sniff_image_mime(raw_bytes)
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                return b64, f"data:{mime};base64,{b64}"
        except OSError:
            pass

    mime = "image/png"
    try:
        prefix = base64.b64decode(stripped[:32] + "===", validate=False)
        mime = _sniff_image_mime(prefix)
    except Exception:
        pass
    return stripped, f"data:{mime};base64,{stripped}"


def prepare_openai_multimodal_messages(
    messages: list[dict[str, Any]],
    images: Sequence[str | bytes | Path] | None = None,
) -> list[dict[str, Any]]:
    prepared = copy.deepcopy(messages)
    if not images:
        return prepared

    img_parts = [
        {"type": "image_url", "image_url": {"url": data_url}}
        for _, data_url in (_encode_image_to_b64_and_data_url(img) for img in images)
    ]
    for msg in reversed(prepared):
        if msg.get("role") == "user":
            cur_content = msg.get("content")
            if isinstance(cur_content, list):
                msg["content"] = list(cur_content) + img_parts
            else:
                text_str = str(cur_content or "")
                msg["content"] = [{"type": "text", "text": text_str}, *img_parts]
            return prepared

    prepared.append({"role": "user", "content": img_parts})
    return prepared


def prepare_ollama_messages(
    messages: list[dict[str, Any]],
    images: Sequence[str | bytes | Path] | None = None,
) -> list[dict[str, Any]]:
    prepared = copy.deepcopy(messages)
    for msg in prepared:
        raw_content = msg.get("content")
        msg_images: list[str] = []
        existing_images = msg.get("images")
        if isinstance(existing_images, list):
            for im in existing_images:
                b64, _ = _encode_image_to_b64_and_data_url(im)
                if b64:
                    msg_images.append(b64)

        if isinstance(raw_content, list):
            text_parts: list[str] = []
            for part in raw_content:
                if isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype in ("text", "output_text", None) and "text" in part:
                        text_parts.append(str(part.get("text") or ""))
                    elif ptype == "image_url":
                        iu = part.get("image_url")
                        url = iu.get("url") if isinstance(iu, dict) else str(iu or "")
                        if url:
                            b64, _ = _encode_image_to_b64_and_data_url(url)
                            if b64:
                                msg_images.append(b64)
                elif isinstance(part, str):
                    text_parts.append(part)
            msg["content"] = "\n".join(text_parts)
        else:
            msg["content"] = str(raw_content or "")

        if msg_images:
            msg["images"] = msg_images

    if images:
        extra_b64 = [_encode_image_to_b64_and_data_url(img)[0] for img in images]
        attached = False
        for msg in reversed(prepared):
            if msg.get("role") == "user":
                msg["images"] = list(msg.get("images") or []) + extra_b64
                attached = True
                break
        if not attached:
            prepared.append({"role": "user", "content": "", "images": extra_b64})

    return prepared


# ---------------------------------------------------------------------------
# LM Studio Discovery, Load Verification & Adapter
# ---------------------------------------------------------------------------


def _get_lmstudio_context_length(default: int = 16384) -> int:
    try:
        ctx_len = int(os.environ.get("LMSTUDIO_CONTEXT_LENGTH", str(default)))
    except ValueError:
        ctx_len = default
    return max(2048, ctx_len)


def _expand_lmstudio_candidate_urls(
    candidate_urls: list[str],
    *,
    match_tokens: tuple[str, ...] = (),
    os_match: str | None = None,
    allow_tailscale: bool = True,
) -> list[str]:
    """
    Expand `.ts.net` or explicit Tailscale-discovered LM Studio URLs with live Tailscale
    MagicDNS + private LAN endpoints while keeping hermetic localhost URLs untouched.
    """
    expanded: list[str] = []
    remote_anchor_scheme = "http"
    remote_anchor_port = 1234
    remote_anchor_host: str | None = None

    for raw_url in candidate_urls:
        cand = (raw_url or "").strip().rstrip("/")
        if not cand:
            continue
        if cand not in expanded:
            expanded.append(cand)
        parsed = urllib.parse.urlparse(cand)
        host = (parsed.hostname or "").strip().lower()
        if host and host not in ("127.0.0.1", "localhost", "::1"):
            if host.endswith(".ts.net") or match_tokens:
                remote_anchor_host = host
                remote_anchor_scheme = parsed.scheme or "http"
                remote_anchor_port = parsed.port or (
                    443 if remote_anchor_scheme == "https" else 1234
                )

    if allow_tailscale and (remote_anchor_host or match_tokens):
        try:
            from panelpress.adapters.drawthings_client import discover_tailscale_peer_hosts

            peer_hosts = discover_tailscale_peer_hosts(
                match_tokens=match_tokens,
                os_match=os_match,
                primary_hostname=remote_anchor_host,
            )
            for ph in peer_hosts:
                ph_clean = (ph or "").strip().rstrip(".")
                if not ph_clean:
                    continue
                peer_url = f"{remote_anchor_scheme}://{ph_clean}:{remote_anchor_port}"
                if peer_url not in expanded:
                    expanded.append(peer_url)
        except Exception:
            pass

    return expanded


def fetch_lmstudio_models_payload(
    cand_url: str,
    http_timeout: float = 2.5,
) -> list[Any] | None:
    """
    Query LM Studio's model catalog on `cand_url`:
    `/api/v1/models` -> `/api/v0/models` -> `/v1/models`.
    Socket timeouts or non-HTTP errors abort immediately.
    """
    base = cand_url.rstrip("/")
    for api_path in ("/api/v1/models", "/api/v0/models", "/v1/models"):
        try:
            with urllib.request.urlopen(f"{base}{api_path}", timeout=http_timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                if isinstance(payload, dict):
                    if isinstance(payload.get("models"), list):
                        return payload["models"]
                    if isinstance(payload.get("data"), list):
                        return payload["data"]
                elif isinstance(payload, list):
                    return payload
                return None
        except urllib.error.HTTPError as http_err:
            http_err.close()
            continue
        except Exception:
            break
    return None


def parse_lmstudio_models(cand_url: str, model_entries: list[Any]) -> dict[str, Any]:
    parsed_rows: list[dict[str, Any]] = []
    loaded_instance_ids: dict[str, list[str]] = {}
    for idx, item in enumerate(model_entries):
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or item.get("key") or "").strip()
        if not mid:
            continue
        mtype = str(item.get("type") or "").strip().lower()
        if is_embedding_model_id(mid, mtype):
            continue

        mstate = str(item.get("state") or "").strip().lower()
        raw_insts = item.get("loaded_instances")
        inst_ids: list[str] = []
        if isinstance(raw_insts, list):
            for inst in raw_insts:
                if isinstance(inst, dict) and inst.get("id"):
                    inst_ids.append(str(inst["id"]))
                elif isinstance(inst, str) and inst.strip():
                    inst_ids.append(inst.strip())

        is_loaded = (mstate == "loaded") or (len(inst_ids) > 0) or bool(item.get("loaded"))
        if is_loaded:
            loaded_instance_ids[mid] = inst_ids or [mid]

        raw_caps = item.get("capabilities")
        if isinstance(raw_caps, dict):
            cap_vision = bool(raw_caps.get("vision"))
        elif isinstance(raw_caps, list):
            cap_vision = any(str(c).lower() == "vision" for c in raw_caps if c)
        else:
            cap_vision = False

        if mtype == "vlm" or cap_vision:
            is_vlm = True
        elif isinstance(raw_caps, dict):
            is_vlm = cap_vision
        elif mtype == "llm":
            is_vlm = False
        else:
            is_vlm = any(tok in mid.lower() for tok in VLM_HEURISTIC_TOKENS)

        parsed_rows.append(
            {
                "id": mid,
                "loaded": is_loaded,
                "is_vlm": is_vlm,
                "idx": idx,
            }
        )

    parsed_rows.sort(key=lambda r: (0 if r["loaded"] else 1, r["idx"]))
    return {
        "up": True,
        "url": cand_url,
        "models": [r["id"] for r in parsed_rows],
        "vlm_models": [r["id"] for r in parsed_rows if r["is_vlm"]],
        "loaded_models": [r["id"] for r in parsed_rows if r["loaded"]],
        "loaded_instance_ids": loaded_instance_ids,
    }


def discover_lmstudio(
    timeout: float = 1.5,
    urls: list[str] | None = None,
    *,
    match_tokens: tuple[str, ...] = (),
    os_match: str | None = None,
    allow_tailscale: bool = True,
) -> dict[str, Any]:
    empty: dict[str, Any] = {
        "up": False,
        "url": None,
        "models": [],
        "vlm_models": [],
        "loaded_models": [],
        "loaded_instance_ids": {},
    }
    raw_candidates = list(urls or [])
    if not raw_candidates:
        return empty

    expanded_urls = _expand_lmstudio_candidate_urls(
        raw_candidates,
        match_tokens=match_tokens,
        os_match=os_match,
        allow_tailscale=allow_tailscale,
    )
    if not expanded_urls:
        return empty

    local_urls: list[str] = []
    remote_urls: list[str] = []
    for cand_url in expanded_urls:
        host = (urllib.parse.urlparse(cand_url).hostname or "").strip().lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            local_urls.append(cand_url)
        else:
            remote_urls.append(cand_url)

    http_timeout = max(1.8, timeout + 0.6)
    local_timeout = min(max(timeout, 0.1), 0.25)
    for loc_url in local_urls:
        if not _probe_url_port(loc_url, 1234, timeout=local_timeout):
            continue
        model_entries = fetch_lmstudio_models_payload(loc_url, http_timeout=http_timeout)
        if model_entries is not None:
            return parse_lmstudio_models(loc_url, model_entries)

    if not remote_urls:
        return empty

    remote_timeout = max(timeout, 0.8)
    if len(remote_urls) == 1:
        if _probe_url_port(remote_urls[0], 1234, timeout=remote_timeout):
            model_entries = fetch_lmstudio_models_payload(
                remote_urls[0], http_timeout=http_timeout
            )
            if model_entries is not None:
                return parse_lmstudio_models(remote_urls[0], model_entries)
        return empty

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(remote_urls)))
    try:
        futs = {
            u: pool.submit(_probe_url_port, u, 1234, remote_timeout) for u in remote_urls
        }
        tried: set[str] = set()
        deadline = time.monotonic() + remote_timeout
        primary_url = remote_urls[0]
        try:
            if futs[primary_url].result(timeout=min(0.25, remote_timeout)):
                tried.add(primary_url)
                model_entries = fetch_lmstudio_models_payload(
                    primary_url, http_timeout=http_timeout
                )
                if model_entries is not None:
                    return parse_lmstudio_models(primary_url, model_entries)
        except Exception:
            pass

        while True:
            for u in remote_urls:
                if u in tried:
                    continue
                f = futs[u]
                if f.done():
                    tried.add(u)
                    try:
                        if f.result():
                            model_entries = fetch_lmstudio_models_payload(
                                u, http_timeout=http_timeout
                            )
                            if model_entries is not None:
                                return parse_lmstudio_models(u, model_entries)
                    except Exception:
                        pass
            if any(f.done() for u, f in futs.items() if u not in tried):
                continue
            pending = [f for u, f in futs.items() if u not in tried and not f.done()]
            rem = deadline - time.monotonic()
            if not pending or rem <= 0:
                break
            concurrent.futures.wait(
                pending,
                timeout=min(0.15, rem),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return empty


def ensure_lmstudio_model_loaded(
    lmstudio_url: str,
    target_model: str,
    loaded_models: list[str] | set[str] | None = None,
    *,
    context_length: int | None = None,
    force_reload: bool = False,
) -> bool:
    """
    Ensure `target_model` is loaded in LM Studio with bounded `context_length`
    (default `16384`), evicting competing non-embedding models when enabled, and
    re-discovering via `discover_lmstudio` to verify the load actually succeeded.
    """
    clean_target = (target_model or "").strip()
    if clean_target.startswith("lmstudio:"):
        clean_target = clean_target.split(":", 1)[1].strip()
    if not clean_target:
        return False

    live_info: dict[str, Any] | None = None
    if loaded_models is not None and not force_reload:
        currently_loaded = set(loaded_models)
    else:
        live_info = discover_lmstudio(urls=[lmstudio_url])
        currently_loaded = set(live_info.get("loaded_models") or [])

    if clean_target in currently_loaded and not force_reload:
        return True

    if live_info is None:
        live_info = discover_lmstudio(urls=[lmstudio_url])
    live_loaded = set(live_info.get("loaded_models") or [])
    if clean_target in live_loaded and not force_reload:
        if isinstance(loaded_models, set):
            loaded_models.add(clean_target)
        elif isinstance(loaded_models, list) and clean_target not in loaded_models:
            loaded_models.append(clean_target)
        return True

    base = lmstudio_url.rstrip("/")
    auto_evict = os.environ.get("LMSTUDIO_AUTO_EVICT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    if auto_evict or force_reload:
        inst_map: dict[str, list[str]] = dict(live_info.get("loaded_instance_ids") or {})
        evict_ids: list[str] = []
        for loaded_mid, inst_list in inst_map.items():
            if (force_reload or loaded_mid != clean_target) and not is_embedding_model_id(loaded_mid):
                for inst_id in inst_list:
                    if inst_id and inst_id not in evict_ids:
                        evict_ids.append(inst_id)
        for loaded_mid in currently_loaded:
            if (
                (force_reload or loaded_mid != clean_target)
                and not is_embedding_model_id(loaded_mid)
                and loaded_mid not in evict_ids
            ):
                if loaded_mid not in inst_map:
                    evict_ids.append(loaded_mid)

        for inst_id in evict_ids:
            unload_req = urllib.request.Request(
                f"{base}/api/v1/models/unload",
                data=json.dumps({"instance_id": inst_id}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(unload_req, timeout=45) as resp:
                    resp.read()
            except urllib.error.HTTPError as http_err:
                http_err.close()
            except Exception:
                pass

    ctx_len = context_length if context_length is not None else _get_lmstudio_context_length()
    load_payload = {"model": clean_target, "context_length": int(ctx_len)}
    req = urllib.request.Request(
        f"{base}/api/v1/models/load",
        data=json.dumps(load_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            resp.read()
    except urllib.error.HTTPError as http_err:
        http_err.close()
        return False
    except Exception:
        return False

    post_info = discover_lmstudio(urls=[lmstudio_url])
    post_loaded = set(post_info.get("loaded_models") or [])
    if clean_target not in post_loaded:
        return False
    if isinstance(loaded_models, set):
        if auto_evict:
            loaded_models.clear()
        loaded_models.update(post_loaded)
    elif isinstance(loaded_models, list):
        if auto_evict:
            loaded_models.clear()
        for mid in post_info.get("loaded_models") or []:
            if mid not in loaded_models:
                loaded_models.append(mid)
    return True


class LMStudioAdapter(WriterEngineAdapter):
    adapter_type: ClassVar[str] = "lm_studio"

    def _discover_for_engine(self, engine: EngineConfig, timeout: float = 1.5) -> dict[str, Any]:
        extra = engine.extra or {}
        urls = [str(engine.endpoint or "").strip()]
        raw_extra_urls = extra.get("urls")
        if isinstance(raw_extra_urls, list):
            for u in raw_extra_urls:
                if str(u or "").strip():
                    urls.append(str(u).strip())
        match_tokens = tuple(str(t) for t in (extra.get("match_tokens") or ()) if t)
        os_match = str(extra.get("os_match") or "").strip() or None
        allow_ts = bool(extra.get("tailscale_discover", True))
        return discover_lmstudio(
            timeout=timeout,
            urls=urls,
            match_tokens=match_tokens,
            os_match=os_match,
            allow_tailscale=allow_ts,
        )

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        info = self._discover_for_engine(engine, timeout=1.5)
        up = bool(info.get("up"))
        models = list(info.get("models") or [])
        loaded_models = list(info.get("loaded_models") or [])
        vlm_models = list(info.get("vlm_models") or [])
        active_model = (
            loaded_models[0]
            if loaded_models
            else (models[0] if models else engine.default_model)
        )
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online" if up else "offline",
            online=up,
            url=info.get("url") or engine.endpoint,
            protocol="http",
            active_model=active_model,
            models=models,
            vlm_models=vlm_models,
            loaded_models=loaded_models,
            details={"loaded_instance_ids": info.get("loaded_instance_ids") or {}},
            error=None if up else f"LM Studio unreachable at {engine.endpoint}",
        )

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
        del priority
        info = self._discover_for_engine(engine, timeout=1.5)
        if not info.get("up") or not info.get("url"):
            raise RuntimeError(f"LM Studio unreachable at {engine.endpoint}")

        lmstudio_url = str(info["url"]).rstrip("/")
        models = list(info.get("models") or [])
        resolved_loaded = list(info.get("loaded_models") or [])
        requested = str(model or "").strip()
        if requested.startswith("lmstudio:"):
            requested = requested.split(":", 1)[1].strip()

        if requested and (not models or requested in models):
            target_model = requested
        elif resolved_loaded:
            target_model = resolved_loaded[0]
        elif engine.default_model and (not models or engine.default_model in models):
            target_model = engine.default_model
        elif models:
            target_model = models[0]
        else:
            target_model = requested or engine.default_model or "default"

        ctx_len = int(
            (engine.extra or {}).get("context_length") or _get_lmstudio_context_length()
        )
        if not ensure_lmstudio_model_loaded(
            lmstudio_url,
            target_model,
            loaded_models=resolved_loaded,
            context_length=ctx_len,
        ):
            raise RuntimeError(
                f"LM Studio failed to load/verify model {target_model}"
            )

        json_mode = bool(kwargs.get("json_mode", False))
        eff_max_tokens = min(
            int(max_tokens),
            max(1024, ctx_len - (1536 if json_mode else 2048)),
        )
        prepared_messages = prepare_openai_multimodal_messages(messages, images=images)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": prepared_messages,
            "temperature": float(temperature),
            "max_tokens": eff_max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = kwargs.get("tool_choice", "auto")
        # NOTE: NEVER send `response_format` to LM Studio (rejected with HTTP 400).
        sent_thinking_control = False
        raw_effort = str(kwargs.get("reasoning_effort") or "").strip().lower()
        if raw_effort in {"none", "minimal", "low", "medium", "high", "xhigh"}:
            payload["reasoning_effort"] = raw_effort
            sent_thinking_control = True
        elif "enable_thinking" in kwargs and kwargs.get("enable_thinking") is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": bool(kwargs.get("enable_thinking"))
            }
            sent_thinking_control = True

        def _post_chat(req_payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{lmstudio_url}/v1/chat/completions",
                data=json.dumps(req_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=float(kwargs.get("timeout", 240.0))) as resp:
                return json.loads(resp.read().decode("utf-8"))

        active_payload = payload
        effective_ctx = ctx_len
        try:
            data = _post_chat(payload)
        except urllib.error.HTTPError as http_err:
            try:
                detail = http_err.read().decode("utf-8", errors="replace").strip()
            finally:
                http_err.close()

            retried_data: dict[str, Any] | None = None
            active_err_code = http_err.code
            active_err_reason = http_err.reason
            if (
                http_err.code in (400, 422)
                and sent_thinking_control
                and "exceed_context_size_error" not in detail
            ):
                fallback_payload = dict(payload)
                fallback_payload.pop("chat_template_kwargs", None)
                fallback_payload.pop("reasoning_effort", None)
                active_payload = fallback_payload
                try:
                    retried_data = _post_chat(fallback_payload)
                except urllib.error.HTTPError as retry_err:
                    try:
                        detail = retry_err.read().decode("utf-8", errors="replace").strip()
                    finally:
                        retry_err.close()
                    active_err_code = retry_err.code
                    active_err_reason = retry_err.reason
                    if retry_err.code != 400 or "exceed_context_size_error" not in detail:
                        raise RuntimeError(
                            f"LM Studio HTTP {retry_err.code}: {detail[:300] or retry_err.reason}"
                        ) from retry_err
            if retried_data is None and active_err_code == 400 and "exceed_context_size_error" in detail:
                m_prompt = re.search(r'"n_prompt_tokens"\\?\s*:\s*(\d+)', detail)
                m_ctx = re.search(r'"n_ctx"\\?\s*:\s*(\d+)', detail)
                needed = int(m_prompt.group(1)) if m_prompt else (ctx_len + 2048)
                cur_ctx = int(m_ctx.group(1)) if m_ctx else ctx_len
                expanded_ctx = min(32768, max(ctx_len, cur_ctx * 2, needed + 4096))
                if expanded_ctx > cur_ctx and ensure_lmstudio_model_loaded(
                    lmstudio_url,
                    target_model,
                    context_length=expanded_ctx,
                    force_reload=True,
                ):
                    effective_ctx = expanded_ctx
                    retry_payload = dict(active_payload)
                    retry_payload["max_tokens"] = min(
                        int(max_tokens),
                        max(1024, expanded_ctx - needed - 256),
                    )
                    active_payload = retry_payload
                    try:
                        retried_data = _post_chat(retry_payload)
                    except urllib.error.HTTPError as retry_err:
                        try:
                            detail = retry_err.read().decode("utf-8", errors="replace").strip()
                        finally:
                            retry_err.close()
                        raise RuntimeError(
                            f"LM Studio HTTP {retry_err.code}: {detail[:300] or retry_err.reason}"
                        ) from retry_err
            if retried_data is None:
                raise RuntimeError(
                    f"LM Studio HTTP {active_err_code}: {detail[:300] or active_err_reason}"
                ) from http_err
            data = retried_data

        def _extract_choice_fields(
            resp_data: dict[str, Any],
        ) -> tuple[dict[str, Any], str, str, str]:
            ch = resp_data.get("choices") or []
            choice0 = ch[0] if ch and isinstance(ch[0], dict) else {}
            m = choice0.get("message") if isinstance(choice0.get("message"), dict) else {}
            raw_c = _normalize_message_content(m.get("content"))
            reas_f = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            clean_c, inline_t = strip_llm_thinking(raw_c)
            comb_r = "\n\n".join(p for p in (reas_f, inline_t) if p).strip()
            return m, raw_c, clean_c, comb_r

        msg, raw_content_str, clean_content, combined_reasoning = _extract_choice_fields(data)
        has_tool_calls = isinstance(msg.get("tool_calls"), list) and bool(msg.get("tool_calls"))

        # Reasoning GGUFs in LM Studio sometimes ignore `chat_template_kwargs.enable_thinking=False`
        # and exhaust `max_tokens` inside `reasoning_content`, leaving `content` empty.
        # Automatically retry once with `reasoning_effort="low"` and a safely boosted token cap.
        if not clean_content and combined_reasoning and not has_tool_calls:
            cur_max = int(active_payload.get("max_tokens") or eff_max_tokens)
            ctx_cap = max(1024, effective_ctx - (1536 if json_mode else 2048))
            boosted_max = min(ctx_cap, max(cur_max, min(max(cur_max * 2, 3584), 8192)))
            if active_payload.get("reasoning_effort") != "low" or boosted_max > cur_max:
                retry_reasoning_payload = dict(active_payload)
                retry_reasoning_payload.pop("chat_template_kwargs", None)
                retry_reasoning_payload["reasoning_effort"] = "low"
                retry_reasoning_payload["max_tokens"] = boosted_max
                retry_resp: dict[str, Any] | None = None
                try:
                    retry_resp = _post_chat(retry_reasoning_payload)
                except urllib.error.HTTPError as retry_err:
                    try:
                        retry_detail = retry_err.read().decode("utf-8", errors="replace").strip()
                    finally:
                        retry_err.close()
                    if retry_err.code == 400 and "exceed_context_size_error" in retry_detail:
                        m_p = re.search(r'"n_prompt_tokens"\\?\s*:\s*(\d+)', retry_detail)
                        m_c = re.search(r'"n_ctx"\\?\s*:\s*(\d+)', retry_detail)
                        p_toks = int(m_p.group(1)) if m_p else 0
                        c_toks = int(m_c.group(1)) if m_c else effective_ctx
                        safe_remaining = (
                            max(512, c_toks - p_toks - 128) if p_toks > 0 else cur_max
                        )
                        clamped_max = min(boosted_max, safe_remaining)
                        clamped_payload = dict(retry_reasoning_payload)
                        clamped_payload["max_tokens"] = clamped_max
                        try:
                            retry_resp = _post_chat(clamped_payload)
                        except urllib.error.HTTPError as retry_err2:
                            try:
                                retry_err2.read()
                            finally:
                                retry_err2.close()
                        except Exception:
                            retry_resp = None
                    elif retry_err.code in (400, 422):
                        no_effort_payload = dict(retry_reasoning_payload)
                        no_effort_payload.pop("reasoning_effort", None)
                        try:
                            retry_resp = _post_chat(no_effort_payload)
                        except urllib.error.HTTPError as retry_err2:
                            try:
                                retry_err2.read()
                            finally:
                                retry_err2.close()
                        except Exception:
                            retry_resp = None
                except Exception:
                    retry_resp = None

                if retry_resp is not None:
                    r_msg, r_raw, r_clean, r_reasoning = _extract_choice_fields(retry_resp)
                    r_has_tools = isinstance(r_msg.get("tool_calls"), list) and bool(
                        r_msg.get("tool_calls")
                    )
                    if r_clean or r_has_tools:
                        data = retry_resp
                        msg = r_msg
                        raw_content_str = r_raw
                        clean_content = r_clean
                        combined_reasoning = r_reasoning

        if not clean_content and combined_reasoning:
            clean_content = combined_reasoning

        return {
            "model": str(data.get("model") or target_model),
            "content": clean_content,
            "raw_content": raw_content_str,
            "reasoning": combined_reasoning or None,
            "tool_calls": msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else [],
            "mode": "lm_studio",
        }


# ---------------------------------------------------------------------------
# Ollama Adapter
# ---------------------------------------------------------------------------


class OllamaAdapter(WriterEngineAdapter):
    adapter_type: ClassVar[str] = "ollama"

    def _base_url(self, engine: EngineConfig) -> str:
        return str(engine.endpoint or "").strip().rstrip("/")

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        base = self._base_url(engine)
        if not base or not _probe_url_port(base, 11434, timeout=0.8):
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base or None,
                protocol="http",
                active_model=engine.default_model,
                error=f"Ollama unreachable at {base or engine.endpoint}",
            )

        models: list[str] = []
        vlm_models: list[str] = []
        try:
            with urllib.request.urlopen(f"{base}/api/tags", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for m in data.get("models") or []:
                    if not isinstance(m, dict):
                        continue
                    name = str(m.get("name") or "").strip()
                    if not name or is_embedding_model_id(name):
                        continue
                    models.append(name)
                    if any(tok in name.lower() for tok in VLM_HEURISTIC_TOKENS):
                        vlm_models.append(name)
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="http",
                active_model=engine.default_model,
                error=str(exc),
            )

        active = (
            engine.default_model
            if (engine.default_model and engine.default_model in models)
            else (models[0] if models else engine.default_model)
        )
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            url=base,
            protocol="http",
            active_model=active,
            models=models,
            vlm_models=vlm_models,
            loaded_models=models[:1] if models else [],
        )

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
        del priority
        base = self._base_url(engine)
        if not base:
            raise RuntimeError("Ollama endpoint is not configured")

        probe_res = self.probe(engine)
        if not probe_res.online:
            raise RuntimeError(probe_res.error or f"Ollama unreachable at {base}")

        models = probe_res.models
        requested = str(model or "").strip()
        if requested.startswith("ollama:"):
            requested = requested.split(":", 1)[1].strip()

        if requested and (not models or requested in models):
            target_model = requested
        elif engine.default_model and (not models or engine.default_model in models):
            target_model = engine.default_model
        elif models:
            target_model = models[0]
        else:
            target_model = requested or engine.default_model or "llama3.1:8b"

        json_mode = bool(kwargs.get("json_mode", False))
        num_ctx = int((engine.extra or {}).get("num_ctx") or 32768)
        prepared_messages = prepare_ollama_messages(messages, images=images)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": prepared_messages,
            "stream": False,
            "keep_alive": -1,
            "options": {
                "temperature": float(temperature),
                "num_ctx": num_ctx,
                "num_predict": int(max_tokens),
            },
        }
        if json_mode:
            payload["format"] = "json"
        if tools:
            payload["tools"] = tools
        sent_ollama_think = False
        if "enable_thinking" in kwargs and kwargs.get("enable_thinking") is not None:
            payload["think"] = bool(kwargs.get("enable_thinking"))
            sent_ollama_think = True

        def _post_ollama(req_payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps(req_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=float(kwargs.get("timeout", 180.0))) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            data = _post_ollama(payload)
        except urllib.error.HTTPError as http_err:
            if http_err.code in (400, 422) and sent_ollama_think:
                http_err.close()
                fallback_payload = dict(payload)
                fallback_payload.pop("think", None)
                data = _post_ollama(fallback_payload)
            else:
                raise

        msg = data.get("message") or {}
        raw_content_str = _normalize_message_content(msg.get("content"))
        reasoning_field = str(msg.get("thinking") or msg.get("reasoning") or "").strip()
        clean_content, inline_thinking = strip_llm_thinking(raw_content_str)
        combined_reasoning = "\n\n".join(
            p for p in (reasoning_field, inline_thinking) if p
        ).strip()
        if not clean_content and combined_reasoning:
            clean_content = combined_reasoning

        return {
            "model": str(data.get("model") or target_model),
            "content": clean_content,
            "raw_content": raw_content_str,
            "reasoning": combined_reasoning or None,
            "tool_calls": msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else [],
            "mode": "ollama",
        }


# ---------------------------------------------------------------------------
# Generic OpenAI-Compatible & OpenRouter Adapters
# ---------------------------------------------------------------------------

_VALID_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
_OPENROUTER_DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1"


def _v1_base_url(endpoint: str) -> str:
    base = str(endpoint or "").strip().rstrip("/")
    if not base:
        return ""
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


def _v1_url(endpoint: str, path: str) -> str:
    base = _v1_base_url(endpoint)
    clean_path = path if path.startswith("/") else f"/{path}"
    return f"{base}{clean_path}"


def _parse_openai_model_vision(item: Any, mid: str) -> bool:
    if isinstance(item, dict):
        arch = item.get("architecture")
        if isinstance(arch, dict):
            input_mods = arch.get("input_modalities")
            if isinstance(input_mods, list) and len(input_mods) > 0:
                return any(
                    str(m).strip().lower() in {"image", "vision"}
                    for m in input_mods
                    if m is not None
                )
            modality = str(arch.get("modality") or "").strip().lower()
            if modality:
                return (
                    "image" in modality
                    or "vision" in modality
                    or "multimodal" in modality
                )
        caps = item.get("capabilities")
        if isinstance(caps, dict) and "vision" in caps:
            return bool(caps.get("vision"))
        if isinstance(caps, list) and any(
            str(c).strip().lower() == "vision" for c in caps if c
        ):
            return True
    low = mid.lower()
    return any(tok in low for tok in VLM_HEURISTIC_TOKENS)


def _normalize_openai_tool_calls(raw_tool_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tool_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls, start=1):
        if not isinstance(tc, dict):
            continue
        tc_id = str(tc.get("id") or f"call_{idx}")
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name") or "").strip()
            args = fn.get("arguments")
        else:
            name = str(tc.get("name") or "").strip()
            args = tc.get("arguments")
        if not name:
            continue
        if args is None:
            norm_args: str | dict[str, Any] = "{}"
        elif isinstance(args, (str, dict)):
            norm_args = args
        else:
            norm_args = json.dumps(args)
        out.append(
            {
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": norm_args},
            }
        )
    return out


def _is_response_format_rejection(detail: str) -> bool:
    low = (detail or "").lower()
    return any(
        tok in low
        for tok in (
            "response_format",
            "json_object",
            "json mode",
            "structured output",
            "structured_outputs",
        )
    )


def _format_http_error_detail(detail: str, reason: Any) -> str:
    stripped = (detail or "").strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                err = parsed["error"]
                code = err.get("code") or err.get("type")
                msg = err.get("message") or stripped
                if code is not None and str(code).strip():
                    return f"({code}) {str(msg)[:280]}"
                return str(msg)[:300]
        except Exception:
            pass
        return stripped[:300]
    return str(reason or "Unknown HTTP error")


class OpenAICompatAdapter(WriterEngineAdapter):
    adapter_type: ClassVar[str] = "openai_compat"

    def _is_openrouter(self, engine: EngineConfig) -> bool:
        return engine.adapter == "openrouter" or self.adapter_type == "openrouter"

    def _effective_endpoint(self, engine: EngineConfig) -> str:
        ep = str(engine.endpoint or "").strip().rstrip("/")
        if not ep and self._is_openrouter(engine):
            return _OPENROUTER_DEFAULT_ENDPOINT
        return ep

    def _resolve_auth_env(self, engine: EngineConfig) -> tuple[str | None, str, bool]:
        configured_env = str(engine.api_key_env or engine.secret_env or "").strip() or None
        if configured_env is not None:
            token = (os.getenv(configured_env) or "").strip()
            return configured_env, token, True
        if self._is_openrouter(engine):
            token = (os.getenv("OPENROUTER_API_KEY") or "").strip()
            return "OPENROUTER_API_KEY", token, True
        token = (os.getenv("OPENAI_API_KEY") or "").strip()
        return ("OPENAI_API_KEY" if token else None), token, False

    def _build_headers(self, engine: EngineConfig) -> dict[str, str]:
        hdrs: dict[str, str] = {"Content-Type": "application/json"}
        _, token, _ = self._resolve_auth_env(engine)
        if token:
            hdrs["Authorization"] = f"Bearer {token}"

        extra = engine.extra or {}
        raw_referer = str(extra.get("http_referer") or "").strip()
        raw_title = str(extra.get("x_title") or "").strip()
        if self._is_openrouter(engine):
            hdrs["HTTP-Referer"] = raw_referer or "https://panelpress.dev"
            hdrs["X-Title"] = raw_title or "PanelPress"
        else:
            if raw_referer:
                hdrs["HTTP-Referer"] = raw_referer
            if raw_title:
                hdrs["X-Title"] = raw_title

        extra_headers = extra.get("extra_headers")
        if isinstance(extra_headers, dict):
            for raw_k, raw_v in extra_headers.items():
                if not isinstance(raw_k, str) or raw_v is None:
                    continue
                k = raw_k.strip()
                if not k or not _VALID_HEADER_NAME_RE.fullmatch(k):
                    continue
                if isinstance(raw_v, (dict, list)):
                    continue
                v = str(raw_v).strip()
                if not v or "\r" in v or "\n" in v:
                    continue
                if k.lower() == "authorization" and token:
                    continue
                hdrs[k] = v
        return hdrs

    def _headers(self, engine: EngineConfig) -> dict[str, str]:
        return self._build_headers(engine)

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        endpoint = self._effective_endpoint(engine)
        env_var_name, token, secret_required = self._resolve_auth_env(engine)
        if secret_required and not token:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=endpoint or None,
                protocol="http",
                active_model=engine.default_model,
                shared_secret_missing=True,
                error=f"Missing API key environment variable {env_var_name!r} for {engine.adapter}",
            )
        if not endpoint:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=None,
                protocol="http",
                active_model=engine.default_model,
                error="OpenAI-compatible endpoint is not configured",
            )
        url = _v1_url(endpoint, "/models")
        req = urllib.request.Request(url, headers=self._build_headers(engine), method="GET")
        probe_timeout = 6.0 if endpoint.lower().startswith("https://") else 2.5
        try:
            with urllib.request.urlopen(req, timeout=probe_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as http_err:
            try:
                detail = http_err.read().decode("utf-8", errors="replace")
            finally:
                http_err.close()
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=endpoint,
                protocol="http",
                active_model=engine.default_model,
                error=f"HTTP {http_err.code}: {_format_http_error_detail(detail, http_err.reason)}",
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=endpoint,
                protocol="http",
                active_model=engine.default_model,
                error=str(exc),
            )

        rows = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        models: list[str] = []
        vlm_models: list[str] = []
        model_capabilities: dict[str, dict[str, Any]] = {}
        for item in rows or []:
            if isinstance(item, dict):
                mid = str(item.get("id") or item.get("name") or "").strip()
            elif isinstance(item, str):
                mid = item.strip()
            else:
                mid = ""
            if mid and not is_embedding_model_id(mid) and mid not in models:
                models.append(mid)
                is_vlm = _parse_openai_model_vision(item, mid)
                if is_vlm:
                    vlm_models.append(mid)
                model_capabilities[mid] = {"supports_vision": is_vlm}

        active = (
            engine.default_model
            if (engine.default_model and (not models or engine.default_model in models))
            else (models[0] if models else engine.default_model)
        )
        loaded_models: list[str] = []
        if active:
            loaded_models.append(active)
        elif models:
            loaded_models.append(models[0])
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            url=endpoint,
            protocol="http",
            active_model=active,
            models=models,
            vlm_models=vlm_models,
            loaded_models=loaded_models,
            details={
                "supports_vision": bool(vlm_models),
                "model_capabilities": model_capabilities,
                "base_url": _v1_base_url(endpoint),
            },
        )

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
        del priority
        is_or = self._is_openrouter(engine)
        label = "OpenRouter" if is_or else "OpenAI-compatible"
        env_var_name, token, secret_required = self._resolve_auth_env(engine)
        if secret_required and not token:
            raise RuntimeError(
                f"Missing API key environment variable {env_var_name!r} for {engine.adapter}"
            )
        endpoint = self._effective_endpoint(engine)
        if not endpoint:
            raise RuntimeError(f"{label} endpoint is not configured")

        target_model = str(model or engine.default_model or "").strip()
        if is_or and target_model.lower().startswith("openrouter:"):
            target_model = target_model.split(":", 1)[1].strip()
        if not target_model:
            pr = self.probe(engine)
            target_model = pr.active_model or (pr.models[0] if pr.models else "default")

        prepared_messages = prepare_openai_multimodal_messages(messages, images=images)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": prepared_messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = kwargs.get("tool_choice", "auto")
        if kwargs.get("json_mode"):
            payload["response_format"] = {"type": "json_object"}

        url = _v1_url(endpoint, "/chat/completions")
        headers = self._build_headers(engine)
        timeout_sec = float(kwargs.get("timeout", 240.0))

        def _post(req_payload: dict[str, Any]) -> Any:
            req = urllib.request.Request(
                url,
                data=json.dumps(req_payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            data = _post(payload)
        except urllib.error.HTTPError as http_err:
            try:
                detail = http_err.read().decode("utf-8", errors="replace")
            finally:
                http_err.close()
            if (
                http_err.code in (400, 422)
                and "response_format" in payload
                and _is_response_format_rejection(detail)
            ):
                retry_payload = dict(payload)
                retry_payload.pop("response_format", None)
                try:
                    data = _post(retry_payload)
                except urllib.error.HTTPError as retry_err:
                    try:
                        retry_detail = retry_err.read().decode("utf-8", errors="replace")
                    finally:
                        retry_err.close()
                    raise RuntimeError(
                        f"{label} HTTP {retry_err.code}: "
                        f"{_format_http_error_detail(retry_detail, retry_err.reason)}"
                    ) from retry_err
            else:
                raise RuntimeError(
                    f"{label} HTTP {http_err.code}: "
                    f"{_format_http_error_detail(detail, http_err.reason)}"
                ) from http_err

        if not isinstance(data, dict):
            raise RuntimeError(f"{label} returned invalid JSON payload")

        choices = data.get("choices")
        if data.get("error") and not (isinstance(choices, list) and len(choices) > 0):
            err_raw = data["error"]
            if isinstance(err_raw, dict):
                err_code = err_raw.get("code") or err_raw.get("type") or "upstream_error"
                err_msg = err_raw.get("message") or json.dumps(err_raw)
            else:
                err_code = "upstream_error"
                err_msg = str(err_raw)
            raise RuntimeError(
                f"{label} HTTP 200 error ({err_code}): {str(err_msg)[:300]}"
            )

        msg = (
            choices[0].get("message")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else None
        ) or {}
        raw_content_str = _normalize_message_content(msg.get("content"))
        reasoning_field = str(
            msg.get("reasoning_content") or msg.get("reasoning") or ""
        ).strip()
        clean_content, inline_thinking = strip_llm_thinking(raw_content_str)
        combined_reasoning = "\n\n".join(
            p for p in (reasoning_field, inline_thinking) if p
        ).strip()
        if not clean_content and combined_reasoning:
            clean_content = combined_reasoning

        return {
            "mode": engine.adapter or self.adapter_type,
            "model": str(data.get("model") or target_model),
            "content": clean_content,
            "raw_content": raw_content_str,
            "reasoning": combined_reasoning or None,
            "tool_calls": _normalize_openai_tool_calls(msg.get("tool_calls")),
            "usage": data.get("usage") if isinstance(data.get("usage"), dict) else {},
        }


class OpenRouterAdapter(OpenAICompatAdapter):
    adapter_type: ClassVar[str] = "openrouter"
