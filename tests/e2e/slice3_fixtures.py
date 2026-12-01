"""Opaque-box Slice 3 E2E fixtures, OpenAPI route gates, and scripted 127.0.0.1 mock servers."""

from __future__ import annotations

import base64
import io
import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
import numpy as np
import pytest
from PIL import Image
from tests.e2e.conftest import PanelPressServer, is_strict_e2e
from tests.e2e.mocks import get_free_tcp_port

SHOWRUNNER_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("POST", "/api/projects/{slug}/showrunner/turn"),
    ("GET", "/api/projects/{slug}/plans"),
    ("POST", "/api/projects/{slug}/plans/{plan_id}/approve"),
    ("POST", "/api/projects/{slug}/plans/{plan_id}/reject"),
    ("POST", "/api/projects/{slug}/director/chat"),
)

QA_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("POST", "/api/projects/{slug}/slots/{slot_id}/qa"),
    ("POST", "/api/projects/{slug}/slots/{slot_id}/render"),
)

SLICE3_ENDPOINTS: tuple[tuple[str, str], ...] = SHOWRUNNER_ENDPOINTS + QA_ENDPOINTS


def uid(prefix: str = "s3") -> str:
    return f"{prefix}-{uuid4().hex[:8]}"


def require_slice3_endpoint(server: PanelPressServer, method: str, path: str) -> None:
    """Gate a Slice 3 route: fail in strict E2E mode, skip cleanly pre-cutover."""
    if server.has_endpoint(method, path):
        return
    if is_strict_e2e():
        pytest.fail(
            f"STRICT MODE: Required Slice 3 endpoint {method.upper()} {path} "
            "is not mounted in OpenAPI schema!"
        )
    pytest.skip(f"Slice 3 endpoint {method.upper()} {path} not mounted yet")


def require_slice3_ready(
    server: PanelPressServer,
    *,
    include_qa: bool = True,
    include_showrunner: bool = True,
) -> None:
    """Gate Slice 3 QA and/or Showrunner endpoints via OpenAPI schema inspection."""
    targets: list[tuple[str, str]] = []
    if include_showrunner:
        targets.extend(SHOWRUNNER_ENDPOINTS)
    if include_qa:
        targets.extend(QA_ENDPOINTS)
    for method, path in targets:
        require_slice3_endpoint(server, method, path)


# ---------------------------------------------------------------------------
# Request Parsing & Shared Image Utilities
# ---------------------------------------------------------------------------


def make_test_png_bytes(
    width: int = 768,
    height: int = 768,
    *,
    flat: bool = False,
    color: tuple[int, int, int] = (54, 102, 158),
) -> bytes:
    """Generate a valid RGB PNG via Pillow. Non-flat by default so std_luma & edge_energy pass."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, :] = color
    if not flat:
        arr[: max(1, height // 3), :, 0] = 220
        arr[max(1, height // 2) :, : max(1, width // 3), 1] = 205
        arr[max(1, height // 4) : max(2, (3 * height) // 4), max(1, width // 4) :, 2] = 215
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_test_png_b64(width: int = 768, height: int = 768) -> str:
    return base64.b64encode(make_test_png_bytes(width, height)).decode("ascii")


def _extract_tool_names(tools: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(tools, list):
        return names
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
        elif item.get("name"):
            names.append(str(item["name"]))
    return names


def _analyze_chat_body(
    method: str,
    path: str,
    headers: dict[str, str],
    body: dict[str, Any] | None,
) -> dict[str, Any]:
    raw_body = body if isinstance(body, dict) else {}
    messages = raw_body.get("messages") if isinstance(raw_body.get("messages"), list) else []
    tools = raw_body.get("tools") if isinstance(raw_body.get("tools"), list) else []

    image_url_count = 0
    ollama_images_count = 0
    has_tool_role = False

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool":
            has_tool_role = True
        imgs = msg.get("images")
        if isinstance(imgs, list):
            ollama_images_count += len(imgs)
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("image_url", "input_image") or "image_url" in part:
                    image_url_count += 1

    return {
        "method": method,
        "path": path,
        "headers": headers,
        "json": body,
        "messages": messages,
        "tools": tools,
        "tool_names_offered": _extract_tool_names(tools),
        "had_response_format": "response_format" in raw_body,
        "has_image_url": image_url_count > 0,
        "image_url_count": image_url_count,
        "ollama_images_count": ollama_images_count,
        "has_tool_role": has_tool_role,
        "chat_template_kwargs": raw_body.get("chat_template_kwargs"),
        "x_tiiny_caller": headers.get("x-tiiny-caller"),
        "x_tiiny_priority": headers.get("x-tiiny-priority"),
    }


# ---------------------------------------------------------------------------
# 1. Scripted Slice 3 Writer / VLM Server
# ---------------------------------------------------------------------------


@dataclass
class ScriptedChatStep:
    content: str = ""
    reasoning_content: str | None = None
    reasoning: str | None = None
    thinking: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    http_status: int = 200
    drop_connection: bool = False
    delay_sec: float = 0.0
    model: str | None = None


def _default_writer_models() -> list[dict[str, Any]]:
    return [
        {
            "id": "qwen2.5-14b-instruct",
            "type": "llm",
            "capabilities": {},
            "loaded": True,
        },
        {
            "id": "qwen2.5-vl-7b-instruct",
            "type": "vlm",
            "capabilities": {"vision": True},
            "loaded": True,
        },
    ]


@dataclass
class Slice3WriterState:
    models: list[dict[str, Any] | str] = field(default_factory=_default_writer_models)
    scripted_steps: list[ScriptedChatStep] = field(default_factory=list)
    default_step: ScriptedChatStep = field(
        default_factory=lambda: ScriptedChatStep(
            content="Mock Slice 3 writer reply: scene reviewed."
        )
    )
    responder: Callable[[dict[str, Any]], ScriptedChatStep] | None = None
    http_status: int = 200
    drop_connection: bool = False
    requests: list[dict[str, Any]] = field(default_factory=list)


def _normalize_writer_model_entry(entry: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(entry, str):
        mid = entry
        low = mid.lower()
        is_vlm = any(tok in low for tok in ("vl", "vision", "llava"))
        return {
            "id": mid,
            "key": mid,
            "type": "vlm" if is_vlm else "llm",
            "capabilities": {"vision": True} if is_vlm else {},
            "loaded": True,
            "state": "loaded",
            "loaded_instances": [{"id": mid}],
        }
    mid = str(entry.get("id") or entry.get("key") or "mock-model")
    loaded = bool(entry.get("loaded", True))
    mtype = str(entry.get("type") or "llm")
    caps = entry.get("capabilities")
    if caps is None:
        caps = {"vision": True} if mtype == "vlm" else {}
    return {
        "id": mid,
        "key": str(entry.get("key") or mid),
        "type": mtype,
        "capabilities": caps,
        "loaded": loaded,
        "state": "loaded" if loaded else "not-loaded",
        "loaded_instances": ([{"id": mid}] if loaded else []),
    }


def _build_vlm_critique_content(
    *,
    score: int = 92,
    passed: bool = True,
    finger_anatomy_ok: bool = True,
    facial_coherence_ok: bool = True,
    prompt_adherence_ok: bool = True,
    identity_match_ok: bool = True,
    defects: list[str] | None = None,
    reroll_recommended: bool = False,
    notes: str = "Mock VLM critique.",
    face_bbox: list[float] | tuple[float, float, float, float] | None = None,
    eye_band_bbox: list[float] | tuple[float, float, float, float] | None = None,
    wrap_in_think: bool = False,
    wrap_in_fence: bool = True,
) -> str:
    payload: dict[str, Any] = {
        "pass": bool(passed),
        "score": int(score),
        "finger_anatomy_ok": bool(finger_anatomy_ok),
        "facial_coherence_ok": bool(facial_coherence_ok),
        "prompt_adherence_ok": bool(prompt_adherence_ok),
        "identity_match_ok": bool(identity_match_ok),
        "defects": list(defects or []),
        "reroll_recommended": bool(reroll_recommended),
        "notes": notes,
    }
    if face_bbox is not None:
        payload["face_bbox"] = list(face_bbox)
    if eye_band_bbox is not None:
        payload["eye_band_bbox"] = list(eye_band_bbox)
    raw_json = json.dumps(payload)
    body = f"```json\n{raw_json}\n```" if wrap_in_fence else raw_json
    if wrap_in_think:
        return f"<think>Inspecting panel anatomy and identity.</think>\n{body}"
    return body


class MockSlice3WriterServer:
    """Scripted ephemeral 127.0.0.1 HTTP server for OpenAI-compat, LM Studio, and Ollama."""

    def __init__(self, port: int | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = port or get_free_tcp_port()
        self.state = Slice3WriterState()
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def clear_requests(self) -> None:
        with self._lock:
            self.state.requests.clear()

    def clear_steps(self) -> None:
        with self._lock:
            self.state.scripted_steps.clear()

    def enqueue_step(self, step: ScriptedChatStep) -> None:
        with self._lock:
            self.state.scripted_steps.append(step)

    def enqueue_tool_loop(
        self,
        tool_calls_sequence: list[tuple[str, dict[str, Any]]],
        final_text: str,
        *,
        style: Literal["openai", "xml", "ollama"] = "openai",
        think_prefix: str = "",
        reasoning_content: str | None = None,
    ) -> None:
        steps: list[ScriptedChatStep] = []
        for idx, (tool_name, tool_args) in enumerate(tool_calls_sequence, start=1):
            if style == "openai":
                steps.append(
                    ScriptedChatStep(
                        content=think_prefix,
                        reasoning_content=reasoning_content,
                        tool_calls=[
                            {
                                "id": f"call_s3_{idx}",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps(tool_args),
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                    )
                )
            elif style == "ollama":
                steps.append(
                    ScriptedChatStep(
                        content=think_prefix,
                        thinking=reasoning_content,
                        tool_calls=[
                            {
                                "function": {
                                    "name": tool_name,
                                    "arguments": tool_args,
                                }
                            }
                        ],
                    )
                )
            else:
                xml_call = f"<tool_call>{json.dumps({'name': tool_name, 'arguments': tool_args})}</tool_call>"
                steps.append(
                    ScriptedChatStep(
                        content=f"{think_prefix}{xml_call}",
                        reasoning_content=reasoning_content,
                        finish_reason="stop",
                    )
                )
        steps.append(
            ScriptedChatStep(
                content=final_text,
                reasoning_content=reasoning_content if style != "ollama" else None,
                thinking=reasoning_content if style == "ollama" else None,
                finish_reason="stop",
            )
        )
        with self._lock:
            self.state.scripted_steps.extend(steps)

    def enqueue_vlm_critique(
        self,
        *,
        score: int = 92,
        passed: bool = True,
        finger_anatomy_ok: bool = True,
        facial_coherence_ok: bool = True,
        prompt_adherence_ok: bool = True,
        identity_match_ok: bool = True,
        defects: list[str] | None = None,
        reroll_recommended: bool = False,
        notes: str = "Mock VLM critique.",
        face_bbox: list[float] | tuple[float, float, float, float] | None = None,
        eye_band_bbox: list[float] | tuple[float, float, float, float] | None = None,
        wrap_in_think: bool = False,
        wrap_in_fence: bool = True,
    ) -> None:
        content = _build_vlm_critique_content(
            score=score,
            passed=passed,
            finger_anatomy_ok=finger_anatomy_ok,
            facial_coherence_ok=facial_coherence_ok,
            prompt_adherence_ok=prompt_adherence_ok,
            identity_match_ok=identity_match_ok,
            defects=defects,
            reroll_recommended=reroll_recommended,
            notes=notes,
            face_bbox=face_bbox,
            eye_band_bbox=eye_band_bbox,
            wrap_in_think=wrap_in_think,
            wrap_in_fence=wrap_in_fence,
        )
        self.enqueue_step(ScriptedChatStep(content=content))

    def enqueue_vlm_text_only(
        self,
        text: str = "Looks decent overall, no structured JSON.",
    ) -> None:
        self.enqueue_step(ScriptedChatStep(content=text))

    def enqueue_http_error(self, status: int = 500) -> None:
        self.enqueue_step(ScriptedChatStep(http_status=status))

    def enqueue_connection_drop(self) -> None:
        self.enqueue_step(ScriptedChatStep(drop_connection=True))

    def set_offline(self) -> None:
        self.stop()

    def start(self) -> MockSlice3WriterServer:
        if self._httpd is not None:
            return self
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    return parsed if isinstance(parsed, dict) else {}
                except Exception:
                    return {}

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _record(
                self,
                method: str,
                path: str,
                body: dict[str, Any] | None = None,
            ) -> tuple[Slice3WriterState, dict[str, Any]]:
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                cap = _analyze_chat_body(method, path, hdrs, body)
                with parent._lock:
                    parent.state.requests.append(cap)
                    return parent.state, cap

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                st, _ = self._record("GET", path)
                if st.drop_connection:
                    self.connection.close()
                    return
                if st.http_status >= 400:
                    self._send_json(st.http_status, {"error": f"mock writer error {st.http_status}"})
                    return

                with parent._lock:
                    norm_models = [_normalize_writer_model_entry(m) for m in st.models]

                if path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": m["id"], "object": "model"} for m in norm_models],
                        },
                    )
                    return

                if path in ("/api/v1/models", "/api/v0/models"):
                    self._send_json(200, {"models": norm_models})
                    return

                if path == "/api/tags":
                    self._send_json(
                        200,
                        {"models": [{"name": m["id"], "model": m["id"]} for m in norm_models]},
                    )
                    return

                self._send_json(404, {"error": f"Unknown path {path}"})

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                body = self._read_json()
                st, cap = self._record("POST", path, body)
                if st.drop_connection:
                    self.connection.close()
                    return
                if st.http_status >= 400:
                    self._send_json(st.http_status, {"error": f"mock writer error {st.http_status}"})
                    return

                with parent._lock:
                    norm_models = [_normalize_writer_model_entry(m) for m in st.models]
                default_mid = norm_models[0]["id"] if norm_models else "mock-model"
                req_model = str(body.get("model") or default_mid)

                if path in ("/api/v1/models/load", "/api/v1/model/load"):
                    with parent._lock:
                        found = False
                        updated: list[dict[str, Any] | str] = []
                        for item in parent.state.models:
                            norm = _normalize_writer_model_entry(item)
                            if norm["id"] == req_model:
                                norm["loaded"] = True
                                norm["state"] = "loaded"
                                norm["loaded_instances"] = [{"id": req_model}]
                                found = True
                            updated.append(norm)
                        if not found and req_model:
                            updated.append(_normalize_writer_model_entry(req_model))
                        parent.state.models = updated
                    self._send_json(200, {"ok": True, "model": req_model})
                    return

                if path == "/api/v1/models/unload":
                    target = str(body.get("instance_id") or body.get("model") or "")
                    with parent._lock:
                        updated = []
                        for item in parent.state.models:
                            norm = _normalize_writer_model_entry(item)
                            if norm["id"] == target:
                                norm["loaded"] = False
                                norm["state"] = "not-loaded"
                                norm["loaded_instances"] = []
                            updated.append(norm)
                        parent.state.models = updated
                    self._send_json(200, {"ok": True, "unloaded": target})
                    return

                if path in ("/v1/chat/completions", "/api/chat"):
                    with parent._lock:
                        if parent.state.scripted_steps:
                            step = parent.state.scripted_steps.pop(0)
                        elif parent.state.responder is not None:
                            step = parent.state.responder(cap)
                        else:
                            step = parent.state.default_step

                    if step.delay_sec > 0:
                        time.sleep(step.delay_sec)
                    if step.drop_connection:
                        self.connection.close()
                        return
                    if step.http_status >= 400:
                        self._send_json(
                            step.http_status,
                            {"error": f"mock writer step HTTP {step.http_status}"},
                        )
                        return

                    chosen_model = step.model or req_model
                    if path == "/v1/chat/completions":
                        msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": step.content,
                        }
                        if step.reasoning_content is not None:
                            msg["reasoning_content"] = step.reasoning_content
                        if step.reasoning is not None:
                            msg["reasoning"] = step.reasoning
                        if step.tool_calls:
                            msg["tool_calls"] = step.tool_calls
                        finish_reason = step.finish_reason or (
                            "tool_calls" if step.tool_calls else "stop"
                        )
                        self._send_json(
                            200,
                            {
                                "id": f"chatcmpl-s3-{len(st.requests)}",
                                "object": "chat.completion",
                                "model": chosen_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": msg,
                                        "finish_reason": finish_reason,
                                    }
                                ],
                            },
                        )
                        return

                    ollama_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": step.content,
                    }
                    if step.thinking is not None:
                        ollama_msg["thinking"] = step.thinking
                    elif step.reasoning_content is not None:
                        ollama_msg["thinking"] = step.reasoning_content
                    if step.reasoning is not None:
                        ollama_msg["reasoning"] = step.reasoning
                    if step.tool_calls:
                        ollama_msg["tool_calls"] = step.tool_calls
                    self._send_json(
                        200,
                        {
                            "model": chosen_model,
                            "message": ollama_msg,
                            "done": True,
                        },
                    )
                    return

                self._send_json(404, {"error": f"Unknown path {path}"})

        ThreadingHTTPServer.allow_reuse_address = True
        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            finally:
                self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


# ---------------------------------------------------------------------------
# 2. Scripted Slice 3 Tiiny AI NPU Server
# ---------------------------------------------------------------------------


def _default_tiiny_running() -> list[dict[str, Any]]:
    return [
        {
            "model_id": "bge-embed-v1",
            "type": "embedding",
            "output": "vector",
            "npu_usage": 10,
        },
        {
            "model_id": "Qwen/Qwen2.5-14B-Instruct",
            "type": "text-generation",
            "output": "text",
            "npu_usage": 18,
        },
    ]


def _default_tiiny_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": "bge-embed-v1",
            "type": "embedding",
            "output": "vector",
            "npu_usage": 10,
        },
        {
            "id": "Qwen/Qwen2.5-14B-Instruct",
            "type": "text-generation",
            "output": "text",
            "npu_usage": 18,
        },
        {
            "id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "type": "image-text-to-text",
            "input": "image,text",
            "output": "text",
            "capabilities": ["vision"],
            "npu_usage": 22,
        },
        {
            "id": "Tongyi-MAI/Z-Image-Turbo",
            "type": "text-to-image",
            "output": "image",
            "npu_usage": 23,
        },
        {
            "id": "YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet",
            "type": "text-to-image",
            "output": "image",
            "npu_usage": 24,
        },
        {
            "id": "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
            "type": "text-to-image",
            "output": "image",
            "npu_usage": 62,
        },
    ]


@dataclass
class Slice3TiinyState:
    http_status: int = 200
    busy_409: bool = False
    art_mode_active: bool = False
    image_delay_sec: float = 0.0
    art_mode_launch_count: int = 0
    npu_used: int = 28
    running_models: list[dict[str, Any]] = field(default_factory=_default_tiiny_running)
    catalog_models: list[dict[str, Any]] = field(default_factory=_default_tiiny_catalog)
    scripted_steps: list[ScriptedChatStep] = field(default_factory=list)
    default_step: ScriptedChatStep = field(
        default_factory=lambda: ScriptedChatStep(content="Tiiny Slice 3 mock response.")
    )
    responder: Callable[[dict[str, Any]], ScriptedChatStep] | None = None
    requests: list[dict[str, Any]] = field(default_factory=list)
    vlm_calls_during_art_mode: list[dict[str, Any]] = field(default_factory=list)
    image_started_event: threading.Event = field(default_factory=threading.Event)


class MockSlice3TiinyServer:
    """Scripted ephemeral 127.0.0.1 HTTP server mimicking Tiiny AI NPU broker with VLM support."""

    def __init__(self, port: int | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = port or get_free_tcp_port()
        self.state = Slice3TiinyState()
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def clear_requests(self) -> None:
        with self._lock:
            self.state.requests.clear()
            self.state.vlm_calls_during_art_mode.clear()
            self.state.image_started_event.clear()

    def clear_steps(self) -> None:
        with self._lock:
            self.state.scripted_steps.clear()

    def enqueue_step(self, step: ScriptedChatStep) -> None:
        with self._lock:
            self.state.scripted_steps.append(step)

    def enqueue_vlm_critique(
        self,
        *,
        score: int = 92,
        passed: bool = True,
        finger_anatomy_ok: bool = True,
        facial_coherence_ok: bool = True,
        prompt_adherence_ok: bool = True,
        identity_match_ok: bool = True,
        defects: list[str] | None = None,
        reroll_recommended: bool = False,
        notes: str = "Mock Tiiny VLM critique.",
        face_bbox: list[float] | tuple[float, float, float, float] | None = None,
        eye_band_bbox: list[float] | tuple[float, float, float, float] | None = None,
        wrap_in_think: bool = False,
        wrap_in_fence: bool = True,
    ) -> None:
        content = _build_vlm_critique_content(
            score=score,
            passed=passed,
            finger_anatomy_ok=finger_anatomy_ok,
            facial_coherence_ok=facial_coherence_ok,
            prompt_adherence_ok=prompt_adherence_ok,
            identity_match_ok=identity_match_ok,
            defects=defects,
            reroll_recommended=reroll_recommended,
            notes=notes,
            face_bbox=face_bbox,
            eye_band_bbox=eye_band_bbox,
            wrap_in_think=wrap_in_think,
            wrap_in_fence=wrap_in_fence,
        )
        self.enqueue_step(ScriptedChatStep(content=content))

    def enqueue_vlm_text_only(
        self,
        text: str = "Tiiny VLM unparseable text output.",
    ) -> None:
        self.enqueue_step(ScriptedChatStep(content=text))

    def enqueue_http_error(self, status: int = 502) -> None:
        self.enqueue_step(ScriptedChatStep(http_status=status))

    def start(self) -> MockSlice3TiinyServer:
        if self._httpd is not None:
            return self
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    return parsed if isinstance(parsed, dict) else {}
                except Exception:
                    return {}

            def _send_json(self, code: int, payload: dict[str, Any] | list[Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _record(
                self,
                method: str,
                path: str,
                body: dict[str, Any] | None = None,
            ) -> tuple[Slice3TiinyState, dict[str, Any]]:
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                cap = _analyze_chat_body(method, path, hdrs, body)
                with parent._lock:
                    cap["art_mode_active"] = parent.state.art_mode_active
                    parent.state.requests.append(cap)
                    return parent.state, cap

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                st, _ = self._record("GET", path)
                if st.http_status >= 500:
                    self._send_json(st.http_status, {"error": f"Mock Tiiny HTTP {st.http_status}"})
                    return
                if path.rstrip("/") == "/api/v1/models/running":
                    with parent._lock:
                        running = list(parent.state.running_models)
                        npu_used = sum(int(m.get("npu_usage") or 0) for m in running)
                        parent.state.npu_used = npu_used
                    self._send_json(200, {"instances": {"running": running}})
                    return
                if path.rstrip("/") == "/api/v1/models":
                    self._send_json(200, {"data": list(st.catalog_models)})
                    return
                self._send_json(404, {"error": f"Unknown path {path}"})

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                body = self._read_json()
                st, cap = self._record("POST", path, body)
                if st.http_status >= 500:
                    self._send_json(st.http_status, {"error": f"Mock Tiiny HTTP {st.http_status}"})
                    return

                if "unload_all" in path:
                    self._send_json(403, {"error": "unload_all is strictly forbidden"})
                    return

                if path.endswith("/v1/chat/completions"):
                    if cap.get("art_mode_active"):
                        with parent._lock:
                            parent.state.vlm_calls_during_art_mode.append(cap)
                    if st.busy_409:
                        self._send_json(409, {"error": "Tiiny NPU busy in Art Mode"})
                        return
                    with parent._lock:
                        if parent.state.scripted_steps:
                            step = parent.state.scripted_steps.pop(0)
                        elif parent.state.responder is not None:
                            step = parent.state.responder(cap)
                        else:
                            step = parent.state.default_step

                    if step.delay_sec > 0:
                        time.sleep(step.delay_sec)
                    if step.drop_connection:
                        self.connection.close()
                        return
                    if step.http_status >= 400:
                        self._send_json(
                            step.http_status,
                            {"error": f"Mock Tiiny step HTTP {step.http_status}"},
                        )
                        return

                    chosen_model = step.model or str(
                        body.get("model") or "Qwen/Qwen2.5-14B-Instruct"
                    )
                    msg: dict[str, Any] = {"role": "assistant", "content": step.content}
                    if step.reasoning_content is not None:
                        msg["reasoning_content"] = step.reasoning_content
                    if step.reasoning is not None:
                        msg["reasoning"] = step.reasoning
                    if step.tool_calls:
                        msg["tool_calls"] = step.tool_calls
                    finish_reason = step.finish_reason or (
                        "tool_calls" if step.tool_calls else "stop"
                    )
                    self._send_json(
                        200,
                        {
                            "id": f"tiiny-chat-{len(st.requests)}",
                            "model": chosen_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg,
                                    "finish_reason": finish_reason,
                                }
                            ],
                        },
                    )
                    return

                if path.endswith("/v1/images/generations"):
                    with parent._lock:
                        delay = parent.state.image_delay_sec
                        parent.state.image_started_event.set()
                    if delay > 0:
                        time.sleep(delay)
                    if st.busy_409:
                        self._send_json(409, {"error": "Tiiny NPU busy"})
                        return
                    size_str = str(body.get("size") or "512x512")
                    try:
                        w_s, h_s = size_str.lower().split("x", 1)
                        w, h = int(w_s), int(h_s)
                    except Exception:
                        w, h = 512, 512
                    self._send_json(200, {"data": [{"b64_json": _make_test_png_b64(w, h)}]})
                    return

                if path.endswith("/launch") or path.rstrip("/") == "/api/v1/models/launch":
                    if st.busy_409:
                        self._send_json(409, {"error": "Tiiny NPU busy"})
                        return
                    mid = str(body.get("model_id") or "")
                    with parent._lock:
                        if mid and not any(
                            m.get("model_id") == mid for m in parent.state.running_models
                        ):
                            cat = next(
                                (c for c in parent.state.catalog_models if c.get("id") == mid),
                                None,
                            )
                            mtype = (cat or {}).get("type", "text-to-image")
                            mout = (cat or {}).get("output", "image")
                            parent.state.running_models.append(
                                {
                                    "model_id": mid,
                                    "type": mtype,
                                    "output": mout,
                                    "npu_usage": int((cat or {}).get("npu_usage") or 23),
                                }
                            )
                            parent.state.npu_used = sum(
                                int(m.get("npu_usage") or 0) for m in parent.state.running_models
                            )
                            parent.state.art_mode_active = any(
                                m.get("output") == "image"
                                or (
                                    "image" in str(m.get("type", ""))
                                    and "image-text" not in str(m.get("type", ""))
                                )
                                for m in parent.state.running_models
                            )
                            if (
                                "qwen-image" in mid.lower()
                                or "qwen_image" in mid.lower()
                                or mout == "image"
                                or ("image" in str(mtype) and "image-text" not in str(mtype))
                            ):
                                parent.state.art_mode_launch_count += 1
                    self._send_json(200, {"ok": True, "status": "launched"})
                    return

                if path.endswith("/stop") or path.rstrip("/") == "/api/v1/models/stop":
                    mid = str(body.get("model_id") or "")
                    with parent._lock:
                        parent.state.running_models = [
                            m for m in parent.state.running_models if m.get("model_id") != mid
                        ]
                        parent.state.npu_used = sum(
                            int(m.get("npu_usage") or 0) for m in parent.state.running_models
                        )
                        parent.state.art_mode_active = any(
                            m.get("output") == "image"
                            or (
                                "image" in str(m.get("type", ""))
                                and "image-text" not in str(m.get("type", ""))
                            )
                            for m in parent.state.running_models
                        )
                    self._send_json(200, {"ok": True, "status": "stopped"})
                    return

                self._send_json(404, {"error": f"Unknown POST path {path}"})

        ThreadingHTTPServer.allow_reuse_address = True
        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            finally:
                self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


# ---------------------------------------------------------------------------
# 3. Pytest Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def slice3_writer() -> Iterator[MockSlice3WriterServer]:
    srv = MockSlice3WriterServer().start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def slice3_tiiny() -> Iterator[MockSlice3TiinyServer]:
    srv = MockSlice3TiinyServer().start()
    try:
        yield srv
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# 4. Opaque-Box Engine, Project & Verification Helpers
# ---------------------------------------------------------------------------


def register_writer_engine(
    client: httpx.Client,
    engine_id: str,
    adapter: str,
    base_url: str,
    *,
    default_model: str | None = "qwen2.5-14b-instruct",
    name: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": engine_id,
        "name": name or f"Mock {adapter}",
        "role": "writer",
        "adapter": adapter,
        "endpoint": base_url,
    }
    if default_model is not None:
        payload["default_model"] = default_model
    if extra is not None:
        payload["extra"] = extra
    resp = client.post("/api/engines", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()["engine"]


def register_tiiny_engine(
    client: httpx.Client,
    engine_id: str,
    base_url: str,
    *,
    npu_cap_pct: int = 88,
    default_model: str | None = "Qwen/Qwen2.5-14B-Instruct",
    role: str = "both",
    name: str = "Mock Tiiny NPU",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": engine_id,
        "name": name,
        "role": role,
        "adapter": "tiiny_ai",
        "endpoint": base_url,
        "npu_cap_pct": npu_cap_pct,
    }
    if default_model is not None:
        payload["default_model"] = default_model
    resp = client.post("/api/engines", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()["engine"]


def register_protected_node(
    client: httpx.Client,
    engine_id: str,
    grpc_endpoint: str,
    headroom_url: str,
    *,
    default_model: str = "nova_anime_xl_f16.ckpt",
    name: str = "Protected Node",
) -> dict[str, Any]:
    resp = client.post(
        "/api/engines",
        json={
            "id": engine_id,
            "name": name,
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": grpc_endpoint,
            "default_model": default_model,
            "guard_policy": {
                "headroom_url": headroom_url,
                "min_free_gb": 6.0,
                "safety_margin_gb": 6.0,
                "require_ac": True,
                "require_lid_open": True,
                "reject_large_llm_gb": 4.0,
                "require_human_approval": True,
                "max_lease_minutes": 1440,
            },
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["engine"]


def grant_human_approval(
    client: httpx.Client,
    engine_id: str,
    *,
    scope: str = "window",
    duration_minutes: float = 60.0,
    panel_id: str | None = None,
    job_id: str | None = None,
    extend: bool | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "action": "extend" if extend else "grant",
        "scope": scope,
        "duration_minutes": duration_minutes,
        "human_confirmed": True,
        "from_tool": False,
        "source": "human_ui",
        "granted_by": "human_ui",
    }
    if panel_id is not None:
        body["panel_id"] = panel_id
    if job_id is not None:
        body["job_id"] = job_id
    if extend is not None:
        body["extend"] = extend
    resp = client.post(f"/api/engines/{engine_id}/approval", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def seed_project_with_cast_and_render(
    client: httpx.Client,
    *,
    projects_dir: Path | None = None,
    slug: str | None = None,
    title: str = "Slice 3 Test Comic",
    autonomy_level: int = 2,
    default_writer_engine_id: str | None = None,
    default_image_engine_id: str | None = "blueprint-local",
    page_count: int = 1,
    include_covers: bool = False,
    initial_template: str = "escalation_hero_insets",
    render_slot: str | None = "s1",
    with_cast: bool = False,
    cast_id: str = "hero",
    cast_name: str = "Kuro",
    with_cast_sheet: bool = False,
) -> dict[str, Any]:
    resolved_slug = slug or uid("s3")
    create_payload: dict[str, Any] = {
        "slug": resolved_slug,
        "title": title,
        "autonomy_level": autonomy_level,
        "page_count": page_count,
        "include_covers": include_covers,
        "initial_template": initial_template,
    }
    if default_writer_engine_id is not None:
        create_payload["default_writer_engine_id"] = default_writer_engine_id
    if default_image_engine_id is not None:
        create_payload["default_image_engine_id"] = default_image_engine_id
    cr = client.post("/api/projects", json=create_payload)
    assert cr.status_code == 201, cr.text

    if with_cast or with_cast_sheet:
        sheet_paths: list[str] = []
        if with_cast_sheet:
            if projects_dir is None:
                raise ValueError("projects_dir is required when with_cast_sheet=True")
            cast_rel = f"cast/{cast_id}_sheet.png"
            cast_file = projects_dir / resolved_slug / cast_rel
            cast_file.parent.mkdir(parents=True, exist_ok=True)
            cast_file.write_bytes(make_test_png_bytes(512, 512, color=(90, 45, 130)))
            sheet_paths.append(cast_rel)
        patch_cast = client.patch(
            f"/api/projects/{resolved_slug}",
            json={
                "cast": {
                    cast_id: {
                        "id": cast_id,
                        "name": cast_name,
                        "canonical_hair_lock": "short silver hair, amber eyes",
                        "negative_hair_bans": ["blonde hair", "pink hair"],
                        "default_wardrobe": "dark tactical trench coat",
                        "accessories": "brass pocket watch",
                        "lora_name": None,
                        "lora_strength": 0.0,
                        "sheet_paths": sheet_paths,
                    }
                }
            },
        )
        assert patch_cast.status_code == 200, patch_cast.text

    if render_slot is not None:
        target_page = 2 if include_covers else 1
        chunk_patch = client.patch(
            f"/api/projects/{resolved_slug}/pages/{target_page}",
            json={
                "slots": {
                    render_slot: {
                        "chunks": [
                            cast_name if (with_cast or with_cast_sheet) else "1girl, silver hair",
                            "dark trench coat",
                            "medium_shot, dramatic angle",
                            "rainy neon alley at dusk",
                        ],
                        "character_profile_ids": [cast_id] if (with_cast or with_cast_sheet) else [],
                    }
                }
            },
        )
        assert chunk_patch.status_code == 200, chunk_patch.text
        ren = client.post(
            f"/api/projects/{resolved_slug}/slots/{render_slot}/render",
            json={
                "page_number": target_page,
                "engine_id": default_image_engine_id or "blueprint-local",
            },
        )
        assert ren.status_code in (200, 201), ren.text

    proj_resp = client.get(f"/api/projects/{resolved_slug}")
    assert proj_resp.status_code == 200, proj_resp.text
    return proj_resp.json()["project"]


def assert_valid_vlm_qa_report(report: dict[str, Any]) -> None:
    """Validate all VlmQaReport fields and enforce_qa_invariants without requiring created_at."""
    if not isinstance(report, dict):
        raise AssertionError(f"Expected VlmQaReport dict, got {type(report).__name__}")
    if "passed" not in report and "pass" not in report:
        raise AssertionError(f"VlmQaReport missing 'passed'/'pass' key: {sorted(report.keys())}")
    passed = report.get("passed", report.get("pass"))
    if not isinstance(passed, bool):
        raise AssertionError(f"VlmQaReport passed must be bool, got {passed!r}")

    score = report.get("score")
    if not isinstance(score, int) or isinstance(score, bool) or not (0 <= score <= 100):
        raise AssertionError(f"VlmQaReport score must be int in 0..100, got {score!r}")

    for bool_key in (
        "finger_anatomy_ok",
        "facial_coherence_ok",
        "prompt_adherence_ok",
        "identity_match_ok",
        "latent_aligned_64px",
        "reroll_recommended",
    ):
        if not isinstance(report.get(bool_key), bool):
            raise AssertionError(f"VlmQaReport.{bool_key} must be bool, got {report.get(bool_key)!r}")

    if not isinstance(report.get("vlm_mode"), str) or not report["vlm_mode"]:
        raise AssertionError(f"VlmQaReport.vlm_mode must be non-empty str, got {report.get('vlm_mode')!r}")

    for dim_key in ("width", "height"):
        val = report.get(dim_key)
        if not isinstance(val, int) or isinstance(val, bool) or val < 64:
            raise AssertionError(f"VlmQaReport.{dim_key} must be int >= 64, got {val!r}")

    for num_key in ("mean_luma", "std_luma", "edge_energy"):
        val = report.get(num_key)
        if (
            not isinstance(val, (int, float))
            or isinstance(val, bool)
            or not math.isfinite(float(val))
        ):
            raise AssertionError(f"VlmQaReport.{num_key} must be finite numeric, got {val!r}")

    defects = report.get("defects")
    if not isinstance(defects, list):
        raise AssertionError(f"VlmQaReport.defects must be list, got {defects!r}")
    if not isinstance(report.get("notes"), str):
        raise AssertionError(f"VlmQaReport.notes must be str, got {report.get('notes')!r}")

    rcc = report.get("recommended_crop_center")
    if not isinstance(rcc, (list, tuple)) or len(rcc) != 2:
        raise AssertionError(f"VlmQaReport.recommended_crop_center must be 2-seq, got {rcc!r}")
    for coord in rcc:
        if (
            not isinstance(coord, (int, float))
            or isinstance(coord, bool)
            or not math.isfinite(float(coord))
        ):
            raise AssertionError(
                f"VlmQaReport.recommended_crop_center elements must be finite numbers, got {rcc!r}"
            )
    if not (0.0 <= float(rcc[0]) <= 1.0 and 0.0 <= float(rcc[1]) <= 1.0):
        raise AssertionError(f"recommended_crop_center out of [0,1]: {rcc!r}")

    # Enforce VlmQaReport.enforce_qa_invariants consistency
    if not report["finger_anatomy_ok"]:
        if passed:
            raise AssertionError("finger_anatomy_ok=False must force passed=False")
        if "finger_anatomy_defect" not in defects:
            raise AssertionError("finger_anatomy_ok=False must include 'finger_anatomy_defect'")
    if not report["facial_coherence_ok"]:
        if passed:
            raise AssertionError("facial_coherence_ok=False must force passed=False")
        if "facial_coherence_defect" not in defects:
            raise AssertionError("facial_coherence_ok=False must include 'facial_coherence_defect'")
    if not report["prompt_adherence_ok"]:
        if passed or score > 45:
            raise AssertionError(f"prompt_adherence_ok=False must force passed=False and score<=45, got passed={passed}, score={score}")
    if not report["identity_match_ok"]:
        if passed or score > 55:
            raise AssertionError(f"identity_match_ok=False must force passed=False and score<=55, got passed={passed}, score={score}")
    if not report["latent_aligned_64px"] and passed:
        raise AssertionError("latent_aligned_64px=False must force passed=False")


VALID_ACTION_KINDS: frozenset[str] = frozenset(
    {
        "edit_metadata",
        "edit_cast",
        "edit_text_prompt",
        "edit_layout",
        "render_empty_or_draft",
        "reroll_render",
        "batch_multi_page",
        "vlm_auto_reroll",
    }
)


def assert_valid_action_plan(plan: dict[str, Any]) -> None:
    """Validate ActionPlan wire schema using plan_id."""
    if not isinstance(plan, dict):
        raise AssertionError(f"Expected ActionPlan dict, got {type(plan).__name__}")
    plan_id = plan.get("plan_id")
    if not isinstance(plan_id, str) or not plan_id:
        raise AssertionError(f"ActionPlan missing non-empty plan_id: {plan!r}")
    if not isinstance(plan.get("summary"), str):
        raise AssertionError(f"ActionPlan.summary must be str: {plan!r}")
    if plan.get("status") not in {"proposed", "approved", "applied", "rejected", "expired"}:
        raise AssertionError(f"Invalid ActionPlan.status: {plan.get('status')!r}")
    actions = plan.get("actions")
    if not isinstance(actions, list):
        raise AssertionError(f"ActionPlan.actions must be list: {actions!r}")
    for idx, act in enumerate(actions):
        if not isinstance(act, dict):
            raise AssertionError(f"ActionPlan.actions[{idx}] must be dict, got {act!r}")
        if not isinstance(act.get("action_id"), str) or not act["action_id"]:
            raise AssertionError(f"ActionPlan.actions[{idx}] missing non-empty action_id: {act!r}")
        if act.get("kind") not in VALID_ACTION_KINDS:
            raise AssertionError(f"ActionPlan.actions[{idx}] invalid kind: {act.get('kind')!r}")
        if not isinstance(act.get("summary"), str):
            raise AssertionError(f"ActionPlan.actions[{idx}].summary must be str: {act!r}")
        if not isinstance(act.get("tool_name"), str) or not act["tool_name"]:
            raise AssertionError(f"ActionPlan.actions[{idx}] missing non-empty tool_name: {act!r}")
    autonomy = plan.get("autonomy_level")
    if isinstance(autonomy, bool) or autonomy not in {1, 2, 3, 4, 5}:
        raise AssertionError(f"Invalid ActionPlan.autonomy_level: {autonomy!r}")
    if not isinstance(plan.get("requires_approval"), bool):
        raise AssertionError(f"ActionPlan.requires_approval must be bool: {plan.get('requires_approval')!r}")
    if not isinstance(plan.get("approval_reasons"), list):
        raise AssertionError(f"ActionPlan.approval_reasons must be list: {plan.get('approval_reasons')!r}")
