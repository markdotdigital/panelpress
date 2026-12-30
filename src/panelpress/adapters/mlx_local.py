"""Native Apple Silicon MLX (mlx_lm / mlx_vlm) and MLX HTTP server Writer + VLM adapter."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import re
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

from panelpress.adapters.base import (
    EngineProbeResult,
    release_accelerator_cache,
    resolve_max_cached_models,
)
from panelpress.adapters.cloud_image import redact_secret
from panelpress.adapters.writer import (
    OpenAICompatAdapter,
    _encode_image_to_b64_and_data_url,
    _normalize_message_content,
    _parse_openai_model_vision,
    is_embedding_model_id,
    strip_llm_thinking,
)
from panelpress.models import EngineConfig

MLX_LOCAL_ENDPOINT = "local://mlx"
MLX_DEFAULT_BRAIN_MODEL = "mlx-community/Qwen3-8B-4bit"
MLX_DEFAULT_VLM_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"

MLX_RECOMMENDED_MODELS: tuple[str, ...] = (
    MLX_DEFAULT_VLM_MODEL,
    MLX_DEFAULT_BRAIN_MODEL,
    "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "mlx-community/gemma-3-12b-it-4bit",
)


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def _is_module_available(module_name: str) -> bool:
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def is_mlx_lm_available() -> bool:
    return _is_module_available("mlx_lm")


def is_mlx_vlm_available() -> bool:
    return _is_module_available("mlx_vlm")


def is_mlx_local_runtime_available() -> bool:
    return is_apple_silicon() and (is_mlx_lm_available() or is_mlx_vlm_available())


def _is_http_endpoint(endpoint: str | None) -> bool:
    ep = (endpoint or "").strip().lower()
    return ep.startswith("http://") or ep.startswith("https://")


def _materialize_temp_images(images: Sequence[str | bytes | Path]) -> tuple[list[str], list[Path]]:
    """Return file paths suitable for mlx_vlm plus any temporary paths to clean up."""
    paths: list[str] = []
    temp_files: list[Path] = []
    for item in images:
        if isinstance(item, Path) and item.is_file():
            paths.append(str(item))
            continue
        if isinstance(item, str):
            stripped = item.strip()
            if len(stripped) < 512 and "\n" not in stripped and "\r" not in stripped:
                cand = Path(stripped)
                if cand.is_file():
                    paths.append(str(cand))
                    continue
        b64, _ = _encode_image_to_b64_and_data_url(item)
        import base64

        raw = base64.b64decode(b64)
        fd, tmp_name = tempfile.mkstemp(prefix="panelpress_mlx_", suffix=".png")
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_bytes(raw)
        paths.append(str(tmp_path))
        temp_files.append(tmp_path)
    return paths, temp_files


_MLX_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_MLX_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _format_tools_system_instruction(tools: Sequence[dict[str, Any]]) -> str:
    """Render OpenAI tool schemas into a deterministic system prompt block for chat templates without tools=."""
    lines = [
        "Available tools (invoke any tool by emitting <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>):"
    ]
    for item in tools:
        fn = item.get("function") if isinstance(item, dict) and item.get("type") == "function" else item
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        desc = str(fn.get("description") or "").strip()
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        lines.append(f"- {name}: {desc} | parameters={json.dumps(params, ensure_ascii=False)}")
    return "\n".join(lines)


def _inject_tools_into_messages(
    norm_msgs: list[dict[str, str]],
    tools: Sequence[dict[str, Any]] | None,
) -> list[dict[str, str]]:
    if not tools:
        return norm_msgs
    tool_block = _format_tools_system_instruction(tools)
    out = [dict(m) for m in norm_msgs]
    if out and out[0].get("role") == "system":
        out[0]["content"] = f"{out[0]['content'].rstrip()}\n\n{tool_block}".strip()
    else:
        out.insert(0, {"role": "system", "content": tool_block})
    return out


def _extract_inline_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract <tool_call> or fenced JSON tool invocations into OpenAI tool_calls format."""
    if not text:
        return "", []
    calls: list[dict[str, Any]] = []
    matched_spans: list[tuple[int, int]] = []

    def _parse_candidate(raw_json: str, span: tuple[int, int]) -> None:
        try:
            parsed = json.loads(raw_json.strip())
        except Exception:
            return
        if not isinstance(parsed, dict):
            return
        name = parsed.get("name")
        if not isinstance(name, str) or not name.strip():
            return
        args_val = parsed.get("arguments", {})
        if isinstance(args_val, str):
            try:
                args_obj = json.loads(args_val)
            except Exception:
                return
        elif isinstance(args_val, dict):
            args_obj = args_val
        elif args_val is None:
            args_obj = {}
        else:
            return
        if not isinstance(args_obj, dict):
            return
        matched_spans.append(span)
        calls.append(
            {
                "id": f"mlx_call_{len(calls) + 1}_{uuid4().hex[:6]}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": json.dumps(args_obj, ensure_ascii=False, allow_nan=False),
                },
            }
        )

    for m in _MLX_TOOL_CALL_TAG_RE.finditer(text):
        _parse_candidate(m.group(1) or "", m.span())

    if not calls:
        for m in _MLX_FENCED_JSON_RE.finditer(text):
            _parse_candidate(m.group(1) or "", m.span())

    if not matched_spans:
        return text, []

    pieces: list[str] = []
    cursor = 0
    for start, end in sorted(matched_spans):
        if start > cursor:
            pieces.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        pieces.append(text[cursor:])
    cleaned = "\n".join(p.strip() for p in pieces if p.strip()).strip()
    return cleaned, calls


def _normalize_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    norm_msgs: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role") or "user").strip() or "user"
        content = _normalize_message_content(msg.get("content"))
        norm_msgs.append({"role": role, "content": content})
    return norm_msgs


def _format_messages_as_prompt(
    messages: list[dict[str, Any]],
    tokenizer: Any = None,
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    enable_thinking: bool | None = None,
) -> str:
    """Apply tokenizer chat template (with optional tools), else synthesize a clean transcript."""
    norm_msgs = _normalize_chat_messages(messages)
    thinking_kwargs = (
        {"enable_thinking": bool(enable_thinking)} if enable_thinking is not None else {}
    )

    apply_fn = getattr(tokenizer, "apply_chat_template", None) if tokenizer is not None else None
    if callable(apply_fn):
        if tools:
            for extra_kw in ([thinking_kwargs, {}] if thinking_kwargs else [{}]):
                try:
                    rendered = apply_fn(
                        norm_msgs,
                        tools=list(tools),
                        tokenize=False,
                        add_generation_prompt=True,
                        **extra_kw,
                    )
                    if isinstance(rendered, str) and rendered.strip():
                        return rendered
                except TypeError:
                    continue
                except Exception:
                    break

        msgs_for_tpl = _inject_tools_into_messages(norm_msgs, tools)
        for extra_kw in ([thinking_kwargs, {}] if thinking_kwargs else [{}]):
            try:
                rendered = apply_fn(
                    msgs_for_tpl,
                    tokenize=False,
                    add_generation_prompt=True,
                    **extra_kw,
                )
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except TypeError:
                continue
            except Exception:
                break
    else:
        msgs_for_tpl = _inject_tools_into_messages(norm_msgs, tools)

    lines: list[str] = []
    for m in msgs_for_tpl:
        lines.append(f"{m['role'].upper()}: {m['content']}")
    lines.append("ASSISTANT:")
    return "\n\n".join(lines)


def _format_vlm_prompt(
    messages: list[dict[str, Any]],
    mlx_vlm: Any,
    vlm_model: Any,
    processor: Any,
    *,
    num_images: int,
    tools: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Apply mlx_vlm chat template once (avoiding double-templating with processor)."""
    norm_msgs = _inject_tools_into_messages(_normalize_chat_messages(messages), tools)
    apply_vlm_tpl = getattr(mlx_vlm, "apply_chat_template", None)
    if not callable(apply_vlm_tpl):
        try:
            prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
            apply_vlm_tpl = getattr(prompt_utils, "apply_chat_template", None)
        except Exception:
            apply_vlm_tpl = None

    if callable(apply_vlm_tpl):
        config = getattr(vlm_model, "config", None)
        raw_text = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}" if m["role"] != "user" else m["content"]
            for m in norm_msgs
        )
        for candidate_input in (norm_msgs, raw_text):
            try:
                rendered = apply_vlm_tpl(
                    processor,
                    config,
                    candidate_input,
                    num_images=int(num_images),
                )
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except Exception:
                continue

    return _format_messages_as_prompt(messages, processor, tools=tools)


class MLXLocalAdapter:
    """
    Writer & VLM Critic adapter for Apple Silicon MLX (`mlx_lm` / `mlx_vlm`) or
    OpenAI-compatible `mlx_lm.server` / `mlx_vlm.server` HTTP servers.
    """

    adapter_type: ClassVar[str] = "mlx_local"

    def __init__(self, max_cached_models: int = 1) -> None:
        self._lock = threading.RLock()
        self._max_cached_models = max(1, int(max_cached_models))
        self._lm_cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        self._vlm_cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        self._http_compat = OpenAICompatAdapter()

    def clear_cache(self) -> None:
        with self._lock:
            self._lm_cache.clear()
            self._vlm_cache.clear()
        release_accelerator_cache()

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        endpoint = (engine.endpoint or MLX_LOCAL_ENDPOINT).strip() or MLX_LOCAL_ENDPOINT
        if _is_http_endpoint(endpoint):
            return self._probe_http(engine, endpoint)
        return self._probe_local(engine, endpoint)

    def _probe_http(self, engine: EngineConfig, endpoint: str) -> EngineProbeResult:
        base = endpoint.rstrip("/")
        url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
        headers: dict[str, str] = {"Accept": "application/json"}
        secret_val: str | None = None
        env_key = (engine.api_key_env or engine.secret_env or "").strip()
        if env_key:
            secret_val = (os.environ.get(env_key) or "").strip() or None
            if secret_val:
                headers["Authorization"] = f"Bearer {secret_val}"

        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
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
                active_model=engine.default_model or MLX_DEFAULT_VLM_MODEL,
                error=redact_secret(f"MLX server HTTP {http_err.code}: {detail[:240]}", secret_val),
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=endpoint,
                protocol="http",
                active_model=engine.default_model or MLX_DEFAULT_VLM_MODEL,
                error=redact_secret(str(exc), secret_val),
            )

        rows = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        models: list[str] = []
        vlm_models: list[str] = []
        for item in rows or []:
            mid = str(item.get("id") or item.get("name") or "").strip() if isinstance(item, dict) else str(item or "").strip()
            if mid and not is_embedding_model_id(mid) and mid not in models:
                models.append(mid)
                if _parse_openai_model_vision(item, mid):
                    vlm_models.append(mid)
        active = (
            engine.default_model
            if (engine.default_model and (not models or engine.default_model in models))
            else (models[0] if models else (engine.default_model or MLX_DEFAULT_VLM_MODEL))
        )
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            url=endpoint,
            protocol="http",
            active_model=active,
            models=models or list(MLX_RECOMMENDED_MODELS),
            vlm_models=vlm_models,
            loaded_models=models[:1] if models else [],
            details={
                "mode": "mlx_http_server",
                "apple_silicon": is_apple_silicon(),
                "supports_vision": bool(vlm_models) or _parse_openai_model_vision(None, active),
            },
        )

    def _probe_local(self, engine: EngineConfig, endpoint: str) -> EngineProbeResult:
        apple = is_apple_silicon()
        has_lm = is_mlx_lm_available()
        has_vlm = is_mlx_vlm_available()
        available = apple and (has_lm or has_vlm)

        configured_models: list[str] = []
        if engine.default_model:
            configured_models.append(engine.default_model)
        for cand in MLX_RECOMMENDED_MODELS:
            if cand not in configured_models:
                configured_models.append(cand)

        vlm_models = [m for m in configured_models if _parse_openai_model_vision(None, m)] if has_vlm else []
        active_model = engine.default_model or (
            MLX_DEFAULT_VLM_MODEL if has_vlm else MLX_DEFAULT_BRAIN_MODEL
        )
        if not available:
            if not apple:
                err = "Apple MLX local runtime requires Apple Silicon (macOS arm64) or an MLX HTTP endpoint"
            else:
                err = "Install Apple MLX runtimes with: pip install mlx-lm mlx-vlm"
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=endpoint,
                protocol="local",
                active_model=active_model,
                models=configured_models,
                vlm_models=vlm_models,
                error=err,
                details={
                    "mode": "mlx_in_process",
                    "apple_silicon": apple,
                    "mlx_lm_installed": has_lm,
                    "mlx_vlm_installed": has_vlm,
                    "install_hint": "pip install mlx-lm mlx-vlm",
                    "supports_vision": has_vlm,
                },
            )

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online" if engine.enabled else "offline",
            online=bool(engine.enabled),
            url=endpoint,
            protocol="local",
            active_model=active_model,
            models=configured_models,
            vlm_models=vlm_models,
            loaded_models=list(self._lm_cache.keys()) + list(self._vlm_cache.keys()),
            details={
                "mode": "mlx_in_process",
                "apple_silicon": apple,
                "mlx_lm_installed": has_lm,
                "mlx_vlm_installed": has_vlm,
                "supports_vision": has_vlm,
            },
        )

    def _load_cached_pair(
        self,
        cache: OrderedDict[str, tuple[Any, Any]],
        peer_cache: OrderedDict[str, tuple[Any, Any]],
        model_id: str,
        loader: Callable[[str], tuple[Any, Any]],
        *,
        max_cached_models: int | None = None,
    ) -> tuple[Any, Any]:
        """Load or promote an MLX model pair while evicting LRU entries across LM/VLM caches."""
        limit = max(
            1,
            int(max_cached_models if max_cached_models is not None else self._max_cached_models),
        )
        evicted = False
        with self._lock:
            if model_id in cache:
                cache.move_to_end(model_id)
                return cache[model_id]
            while len(self._lm_cache) + len(self._vlm_cache) >= limit:
                if peer_cache:
                    peer_cache.popitem(last=False)
                elif cache:
                    cache.popitem(last=False)
                else:
                    break
                evicted = True
        if evicted:
            release_accelerator_cache()

        pair = loader(model_id)

        trimmed = False
        with self._lock:
            cache[model_id] = pair
            cache.move_to_end(model_id)
            while len(self._lm_cache) + len(self._vlm_cache) > limit:
                if peer_cache:
                    peer_cache.popitem(last=False)
                    trimmed = True
                elif len(cache) > 1:
                    cache.popitem(last=False)
                    trimmed = True
                else:
                    break
        if trimmed:
            release_accelerator_cache()
        return pair

    def _load_lm(
        self, model_id: str, *, max_cached_models: int | None = None
    ) -> tuple[Any, Any]:
        def _load(mid: str) -> tuple[Any, Any]:
            mlx_lm = importlib.import_module("mlx_lm")
            loaded = mlx_lm.load(mid)
            if not isinstance(loaded, tuple) or len(loaded) < 2:
                raise RuntimeError(f"mlx_lm.load({mid!r}) did not return (model, tokenizer)")
            return (loaded[0], loaded[1])

        return self._load_cached_pair(
            self._lm_cache,
            self._vlm_cache,
            model_id,
            _load,
            max_cached_models=max_cached_models,
        )

    def _load_vlm(
        self, model_id: str, *, max_cached_models: int | None = None
    ) -> tuple[Any, Any]:
        def _load(mid: str) -> tuple[Any, Any]:
            mlx_vlm = importlib.import_module("mlx_vlm")
            loaded = mlx_vlm.load(mid)
            if not isinstance(loaded, tuple) or len(loaded) < 2:
                raise RuntimeError(f"mlx_vlm.load({mid!r}) did not return (model, processor)")
            return (loaded[0], loaded[1])

        return self._load_cached_pair(
            self._vlm_cache,
            self._lm_cache,
            model_id,
            _load,
            max_cached_models=max_cached_models,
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
        endpoint = (engine.endpoint or MLX_LOCAL_ENDPOINT).strip() or MLX_LOCAL_ENDPOINT
        if _is_http_endpoint(endpoint):
            res = self._http_compat.chat(
                engine,
                messages,
                model=model,
                tools=tools,
                images=images,
                temperature=temperature,
                max_tokens=max_tokens,
                priority=priority,
                **kwargs,
            )
            res["mode"] = "mlx_local"
            return res

        if not is_apple_silicon():
            raise RuntimeError(
                "Apple MLX in-process inference requires Apple Silicon (macOS arm64); "
                "configure an http:// MLX server endpoint on non-Mac hosts."
            )

        has_images = bool(images)
        has_lm = is_mlx_lm_available()
        has_vlm = is_mlx_vlm_available()
        candidate_model = str(
            model
            or engine.default_model
            or (MLX_DEFAULT_VLM_MODEL if (has_images or not has_lm) else MLX_DEFAULT_BRAIN_MODEL)
        ).strip()
        use_vlm_runtime = has_images or (
            has_vlm and (not has_lm or _parse_openai_model_vision(None, candidate_model))
        )

        max_cached = resolve_max_cached_models(
            self._max_cached_models,
            engine,
            env_var="PANELPRESS_MLX_MAX_CACHED_MODELS",
        )

        if use_vlm_runtime:
            if not has_vlm:
                raise RuntimeError(
                    "mlx_vlm is not installed. Install with: pip install mlx-vlm"
                )
            target_model = str(model or engine.default_model or MLX_DEFAULT_VLM_MODEL).strip()
            vlm_model, processor = self._load_vlm(target_model, max_cached_models=max_cached)
            mlx_vlm = importlib.import_module("mlx_vlm")
            img_paths, tmp_files = _materialize_temp_images(images or []) if has_images else ([], [])
            try:
                prompt_text = _format_vlm_prompt(
                    messages,
                    mlx_vlm,
                    vlm_model,
                    processor,
                    num_images=len(img_paths),
                    tools=tools,
                )
                vlm_kwargs: dict[str, Any] = {
                    "max_tokens": int(max_tokens),
                    "verbose": False,
                }
                if img_paths:
                    vlm_kwargs["image"] = img_paths if len(img_paths) > 1 else img_paths[0]
                try:
                    raw_out = mlx_vlm.generate(
                        vlm_model,
                        processor,
                        prompt_text,
                        temperature=float(temperature),
                        **vlm_kwargs,
                    )
                except TypeError:
                    try:
                        raw_out = mlx_vlm.generate(
                            vlm_model,
                            processor,
                            prompt_text,
                            temp=float(temperature),
                            **vlm_kwargs,
                        )
                    except TypeError:
                        raw_out = mlx_vlm.generate(
                            vlm_model,
                            processor,
                            prompt_text,
                            **vlm_kwargs,
                        )
            finally:
                for p in tmp_files:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            raw_str = str(getattr(raw_out, "text", raw_out) or "")
            clean_content, thinking = strip_llm_thinking(raw_str)
            visible_text = clean_content or thinking
            extracted_calls: list[dict[str, Any]] = []
            if tools:
                visible_text, extracted_calls = _extract_inline_tool_calls(visible_text)
            return {
                "mode": "mlx_vlm" if has_images else "mlx_local",
                "model": target_model,
                "content": visible_text,
                "raw_content": raw_str,
                "reasoning": thinking or None,
                "tool_calls": extracted_calls,
                "usage": {},
            }

        if not has_lm:
            raise RuntimeError("mlx_lm is not installed. Install with: pip install mlx-lm")
        target_model = candidate_model or MLX_DEFAULT_BRAIN_MODEL
        lm_model, tokenizer = self._load_lm(target_model, max_cached_models=max_cached)
        mlx_lm = importlib.import_module("mlx_lm")
        prompt_text = _format_messages_as_prompt(
            messages,
            tokenizer,
            tools=tools,
            enable_thinking=kwargs.get("enable_thinking"),
        )
        gen_kwargs: dict[str, Any] = {
            "prompt": prompt_text,
            "max_tokens": int(max_tokens),
            "verbose": False,
        }
        sampler_obj: Any = None
        try:
            sample_utils = importlib.import_module("mlx_lm.sample_utils")
            make_sampler = getattr(sample_utils, "make_sampler", None)
            if callable(make_sampler):
                sampler_obj = make_sampler(temp=float(temperature))
        except Exception:
            sampler_obj = None

        if sampler_obj is not None:
            try:
                raw_out = mlx_lm.generate(lm_model, tokenizer, sampler=sampler_obj, **gen_kwargs)
            except TypeError:
                sampler_obj = None
        if sampler_obj is None:
            try:
                raw_out = mlx_lm.generate(
                    lm_model, tokenizer, temp=float(temperature), **gen_kwargs
                )
            except TypeError:
                raw_out = mlx_lm.generate(lm_model, tokenizer, **gen_kwargs)
        raw_str = str(getattr(raw_out, "text", raw_out) or "")
        clean_content, thinking = strip_llm_thinking(raw_str)
        visible_text = clean_content or thinking
        extracted_calls = []
        if tools:
            visible_text, extracted_calls = _extract_inline_tool_calls(visible_text)
        return {
            "mode": "mlx_local",
            "model": target_model,
            "content": visible_text,
            "raw_content": raw_str,
            "reasoning": thinking or None,
            "tool_calls": extracted_calls,
            "usage": {},
        }
