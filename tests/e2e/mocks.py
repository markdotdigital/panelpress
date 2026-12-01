"""Ephemeral 127.0.0.1 mock servers for opaque-box PanelPress E2E testing."""

from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os

os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "0")

import socket
import struct
import threading
import time
from typing import Any

import grpc
import numpy as np
from PIL import Image


def get_free_tcp_port() -> int:
    """Bind an ephemeral socket on 127.0.0.1 and return an available port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# 1. Mock Protected Node Headroom Server (/status, /health)
# ---------------------------------------------------------------------------


@dataclass
class HeadroomState:
    ok: bool = True
    host: str = "mock-protected-node"
    total_ram_gb: float = 64.0
    memory_free_pct: float = 60.0
    memory_available_gb: float = 38.4
    power_source: str = "ac"
    battery_pct: int = 100
    lid_closed: bool = False
    lmstudio_loaded_models: list[dict[str, Any]] = field(default_factory=list)
    drawthings_running: bool = True
    drawthings_port_open: bool = True
    http_status: int = 200
    request_count: int = 0


class MockHeadroomServer:
    """Ephemeral HTTP server mimicking scripts/node_headroom_service.py."""

    def __init__(self, port: int | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = port or get_free_tcp_port()
        self.state = HeadroomState()
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def status_url(self) -> str:
        return f"{self.base_url}/status"

    def start(self) -> MockHeadroomServer:
        if self._httpd is not None:
            return self
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0].rstrip("/") or "/"
                if path not in {"/", "/status", "/health"}:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()
                    return
                with parent._lock:
                    parent.state.request_count += 1
                    st = parent.state
                    status_code = st.http_status
                    payload = {
                        "ok": st.ok if status_code == 200 else False,
                        "host": st.host,
                        "timestamp": round(time.time(), 3),
                        "total_ram_gb": st.total_ram_gb,
                        "memory_free_pct": st.memory_free_pct,
                        "memory_available_gb": st.memory_available_gb,
                        "power_source": st.power_source,
                        "battery_pct": st.battery_pct,
                        "lid_closed": st.lid_closed,
                        "lmstudio_loaded_models": list(st.lmstudio_loaded_models),
                        "lmstudio_loaded": len(st.lmstudio_loaded_models) > 0,
                        "drawthings_running": st.drawthings_running,
                        "drawthings_port_open": st.drawthings_port_open,
                    }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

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
# 2. Mock Writer Server (LM Studio, Ollama, OpenAI-Compat)
# ---------------------------------------------------------------------------


@dataclass
class WriterState:
    models: list[str] = field(default_factory=lambda: ["qwen2.5-14b-instruct"])
    loaded_models: list[str] = field(default_factory=lambda: ["qwen2.5-14b-instruct"])
    reply_text: str = "Mock writer brain reply: scene composition looks solid."
    reasoning_text: str | None = None
    http_status: int = 200
    drop_connection: bool = False
    requests: list[dict[str, Any]] = field(default_factory=list)


class MockWriterServer:
    """Ephemeral HTTP server serving OpenAI-compat, LM Studio, and Ollama endpoints."""

    def __init__(self, port: int | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = port or get_free_tcp_port()
        self.state = WriterState()
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def clear_requests(self) -> None:
        with self._lock:
            self.state.requests.clear()

    def start(self) -> MockWriterServer:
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

            def _record(self, method: str, path: str, body: dict[str, Any] | None = None) -> WriterState:
                with parent._lock:
                    parent.state.requests.append(
                        {
                            "method": method,
                            "path": path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "json": body,
                        }
                    )
                    return parent.state

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                st = self._record("GET", path)
                if st.drop_connection:
                    self.connection.close()
                    return
                if st.http_status >= 500:
                    self._send_json(st.http_status, {"error": "mock writer error"})
                    return
                if path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": m, "object": "model"} for m in st.models],
                        },
                    )
                    return
                if path == "/api/v1/models":
                    self._send_json(
                        200,
                        {
                            "models": [
                                {
                                    "key": m,
                                    "id": m,
                                    "loaded": m in st.loaded_models,
                                    "loaded_instances": ([{"id": m}] if m in st.loaded_models else []),
                                }
                                for m in st.models
                            ]
                        },
                    )
                    return
                if path == "/api/tags":
                    self._send_json(
                        200,
                        {"models": [{"name": m, "model": m} for m in st.models]},
                    )
                    return
                self._send_json(404, {"error": f"Unknown path {path}"})

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                body = self._read_json()
                st = self._record("POST", path, body)
                if st.drop_connection:
                    self.connection.close()
                    return
                if st.http_status >= 500:
                    self._send_json(st.http_status, {"error": "mock writer error"})
                    return

                req_model = str(body.get("model") or (st.models[0] if st.models else "mock-model"))
                if path == "/api/v1/model/load":
                    with parent._lock:
                        if req_model and req_model not in parent.state.loaded_models:
                            parent.state.loaded_models.append(req_model)
                    self._send_json(200, {"ok": True, "model": req_model})
                    return

                if path == "/v1/chat/completions":
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": st.reply_text,
                    }
                    if st.reasoning_text:
                        msg["reasoning_content"] = st.reasoning_text
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-mock-1",
                            "object": "chat.completion",
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg,
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                    )
                    return

                if path == "/api/chat":
                    self._send_json(
                        200,
                        {
                            "model": req_model,
                            "message": {"role": "assistant", "content": st.reply_text},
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
# 3. Mock Tiiny AI NPU Server
# ---------------------------------------------------------------------------


def _make_png_b64(width: int, height: int, color: tuple[int, int, int] = (34, 88, 142)) -> str:
    import base64

    im = Image.new("RGB", (width, height), color)
    arr = np.asarray(im, dtype=np.uint8).copy()
    # Add non-uniform gradient band so pixels are clearly structured
    arr[: max(1, height // 4), :, 0] = 210
    arr[max(1, height // 2) :, : max(1, width // 3), 1] = 190
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class TiinyState:
    http_status: int = 200
    busy_409: bool = False
    npu_used: int = 28
    running_models: list[dict[str, Any]] = field(
        default_factory=lambda: [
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
    )
    catalog_models: list[dict[str, Any]] = field(
        default_factory=lambda: [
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
                "id": "Tongyi-MAI/Z-Image-Turbo",
                "type": "text-to-image",
                "output": "image",
                "npu_usage": 23,
            },
            {
                "id": "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
                "type": "text-to-image",
                "output": "image",
                "npu_usage": 62,
            },
        ]
    )
    requests: list[dict[str, Any]] = field(default_factory=list)


class MockTiinyServer:
    """Ephemeral HTTP server mimicking Tiiny AI Pocket Lab broker endpoints."""

    def __init__(self, port: int | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = port or get_free_tcp_port()
        self.state = TiinyState()
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def clear_requests(self) -> None:
        with self._lock:
            self.state.requests.clear()

    def start(self) -> MockTiinyServer:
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

            def _record(self, method: str, path: str, body: dict[str, Any] | None = None) -> TiinyState:
                with parent._lock:
                    parent.state.requests.append(
                        {
                            "method": method,
                            "path": path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "json": body,
                        }
                    )
                    return parent.state

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                st = self._record("GET", path)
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
                st = self._record("POST", path, body)
                if st.http_status >= 500:
                    self._send_json(st.http_status, {"error": f"Mock Tiiny HTTP {st.http_status}"})
                    return

                if path.endswith("/v1/chat/completions"):
                    if st.busy_409:
                        self._send_json(409, {"error": "Tiiny NPU busy in Art Mode"})
                        return
                    self._send_json(
                        200,
                        {
                            "id": "tiiny-chat-1",
                            "model": str(body.get("model") or "Qwen/Qwen2.5-14B-Instruct"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "Tiiny mock writer response."},
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                    )
                    return

                if path.endswith("/v1/images/generations"):
                    size_str = str(body.get("size") or "512x512")
                    try:
                        w_s, h_s = size_str.lower().split("x", 1)
                        w, h = int(w_s), int(h_s)
                    except Exception:
                        w, h = 512, 512
                    self._send_json(200, {"data": [{"b64_json": _make_png_b64(w, h)}]})
                    return

                if path.endswith("/launch") or path.rstrip("/") == "/api/v1/models/launch":
                    if st.busy_409:
                        self._send_json(409, {"error": "Tiiny NPU busy"})
                        return
                    mid = str(body.get("model_id") or "")
                    with parent._lock:
                        if mid and not any(m.get("model_id") == mid for m in parent.state.running_models):
                            cat = next((c for c in parent.state.catalog_models if c.get("id") == mid), None)
                            parent.state.running_models.append(
                                {
                                    "model_id": mid,
                                    "type": (cat or {}).get("type", "text-to-image"),
                                    "output": (cat or {}).get("output", "image"),
                                    "npu_usage": int((cat or {}).get("npu_usage") or 23),
                                }
                            )
                            parent.state.npu_used = sum(
                                int(m.get("npu_usage") or 0) for m in parent.state.running_models
                            )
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
                    self._send_json(200, {"ok": True, "status": "stopped"})
                    return

                if "unload_all" in path:
                    self._send_json(403, {"error": "unload_all is strictly forbidden"})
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
# 4. Mock Draw Things gRPC Server (/ImageGenerationService/{Echo,FilesExist,GenerateImage})
# ---------------------------------------------------------------------------


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val) & ((1 << 64) - 1)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(data)) + data


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _pb_int(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(val)


def _pb_decode(buf: bytes) -> list[tuple[int, int, Any]]:
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag = 0
        shift = 0
        while pos < n:
            b = buf[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fnum = tag >> 3
        wtype = tag & 0x07
        if wtype == 0:
            v = 0
            shift = 0
            while pos < n:
                b = buf[pos]
                pos += 1
                v |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fields.append((fnum, wtype, v))
        elif wtype == 1:
            fields.append((fnum, wtype, buf[pos : pos + 8]))
            pos += 8
        elif wtype == 2:
            ln = 0
            shift = 0
            while pos < n:
                b = buf[pos]
                pos += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fields.append((fnum, wtype, buf[pos : pos + ln]))
            pos += ln
        elif wtype == 5:
            fields.append((fnum, wtype, buf[pos : pos + 4]))
            pos += 4
        else:
            break
    return fields


def _extract_fbs_dims(fbs_bytes: bytes) -> tuple[int, int]:
    """Read start_width (slot 1) and start_height (slot 2) in 64px units from GenerationConfiguration."""
    try:
        root_off = struct.unpack_from("<I", fbs_bytes, 0)[0]
        vtable_rel = struct.unpack_from("<i", fbs_bytes, root_off)[0]
        vtable_off = root_off - vtable_rel
        vtable_len = struct.unpack_from("<H", fbs_bytes, vtable_off)[0]

        def _u16(slot_idx: int, default: int) -> int:
            off_pos = vtable_off + 4 + 2 * slot_idx
            if off_pos + 2 > vtable_off + vtable_len:
                return default
            rel = struct.unpack_from("<H", fbs_bytes, off_pos)[0]
            if rel == 0:
                return default
            return int(struct.unpack_from("<H", fbs_bytes, root_off + rel)[0])

        w_units = _u16(1, 8)
        h_units = _u16(2, 8)
        return max(64, w_units * 64), max(64, h_units * 64)
    except Exception:
        return 512, 512


def _build_ccv_rgb_tensor(width: int, height: int) -> bytes:
    header = bytearray(68)
    struct.pack_into("<9I", header, 0, 0, 0x1, 0x2, 0x20000, 0, 1, height, width, 3)
    # Construct non-flat gradient RGB image so zero-tensor check passes
    xs = np.linspace(20, 230, width, dtype=np.float32)
    ys = np.linspace(30, 220, height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    r = np.clip(grid_x, 0, 255)
    g = np.clip(grid_y, 0, 255)
    b = np.clip((grid_x + grid_y) * 0.5, 0, 255)
    arr = np.stack([r, g, b], axis=-1)
    fp16 = ((arr / 127.5) - 1.0).astype("<f2")
    return bytes(header) + fp16.tobytes()


@dataclass
class DrawThingsGrpcState:
    models: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "name": "Nova Anime XL",
                "file": "nova_anime_xl_f16.ckpt",
                "version": "sdxl_base_v0.9",
            }
        ]
    )
    files: list[str] = field(
        default_factory=lambda: [
            "nova_anime_xl_f16.ckpt",
            "nova_anime_xl_clip_vit_l14_f16.ckpt",
            "nova_anime_xl_open_clip_vit_bigg14_f16.ckpt",
            "sdxl_vae_v1.0_f16.ckpt",
        ]
    )
    step_delay_sec: float = 0.0
    total_steps: int = 2
    echo_calls: int = 0
    generate_calls: int = 0
    aborted_calls: int = 0
    last_request: dict[str, Any] | None = None


class MockDrawThingsGrpcServer:
    """Real gRPC wire-compatible mock for Draw Things ImageGenerationService."""

    def __init__(self, port: int | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = port or get_free_tcp_port()
        self.state = DrawThingsGrpcState()
        self._lock = threading.Lock()
        self._server: grpc.Server | None = None

    @property
    def endpoint(self) -> str:
        return f"{self.host}:{self.port}"

    def start(self) -> MockDrawThingsGrpcServer:
        if self._server is not None:
            return self
        parent = self

        def _handle_echo(req_bytes: bytes, context: grpc.ServicerContext) -> bytes:
            with parent._lock:
                parent.state.echo_calls += 1
                models = list(parent.state.models)
                files = list(parent.state.files)
            override_bytes = _pb_bytes(1, json.dumps(models).encode("utf-8"))
            parts = [_pb_str(1, "OK")]
            for fname in files:
                parts.append(_pb_str(2, fname))
            parts.append(_pb_bytes(3, override_bytes))
            parts.append(_pb_int(4, 0))
            parts.append(_pb_int(6, 1))
            return b"".join(parts)

        def _handle_files_exist(req_bytes: bytes, context: grpc.ServicerContext) -> bytes:
            req_files = [
                val.decode("utf-8", errors="replace")
                for fnum, wtype, val in _pb_decode(req_bytes)
                if fnum == 1 and wtype == 2
            ]
            with parent._lock:
                existing = set(parent.state.files)
            parts: list[bytes] = []
            for fname in req_files:
                parts.append(_pb_str(1, fname))
            for fname in req_files:
                parts.append(_pb_int(2, 1 if fname in existing else 0))
            return b"".join(parts)

        def _handle_generate(req_bytes: bytes, context: grpc.ServicerContext):
            fields = _pb_decode(req_bytes)
            width, height = 512, 512
            has_mask = False
            has_image = False
            prompt = ""
            for fnum, wtype, val in fields:
                if fnum == 1 and wtype == 2:
                    has_image = True
                elif fnum == 3 and wtype == 2:
                    has_mask = True
                elif fnum == 5 and wtype == 2:
                    prompt = val.decode("utf-8", errors="replace")
                elif fnum == 7 and wtype == 2:
                    width, height = _extract_fbs_dims(val)

            with parent._lock:
                parent.state.generate_calls += 1
                parent.state.last_request = {
                    "width": width,
                    "height": height,
                    "has_image": has_image,
                    "has_mask": has_mask,
                    "prompt": prompt,
                }
                delay = float(parent.state.step_delay_sec)
                steps = max(1, int(parent.state.total_steps))

            # Signpost 1: text_encoded
            yield _pb_bytes(2, _pb_int(1, 1))

            for step in range(1, steps + 1):
                if delay > 0:
                    deadline = time.monotonic() + delay
                    while time.monotonic() < deadline:
                        if not context.is_active():
                            with parent._lock:
                                parent.state.aborted_calls += 1
                            return
                        time.sleep(min(0.01, max(0.001, deadline - time.monotonic())))
                if not context.is_active():
                    with parent._lock:
                        parent.state.aborted_calls += 1
                    return
                step_sub = _pb_int(1, step)
                yield _pb_bytes(2, _pb_bytes(3, step_sub))

            # Preview image (tiny JPEG)
            prev_im = Image.new("RGB", (64, 64), (50, 90, 140))
            pbuf = io.BytesIO()
            prev_im.save(pbuf, format="JPEG", quality=75)
            yield _pb_bytes(4, pbuf.getvalue())

            # Signpost: image_decoded
            yield _pb_bytes(2, _pb_int(4, 1))

            # Final CCV_16F tensor
            tensor = _build_ccv_rgb_tensor(width, height)
            yield _pb_bytes(1, tensor) + _pb_int(8, 0)

        handler = grpc.method_handlers_generic_handler(
            "ImageGenerationService",
            {
                "Echo": grpc.unary_unary_rpc_method_handler(
                    _handle_echo,
                    request_deserializer=lambda x: x,
                    response_serializer=lambda x: x,
                ),
                "FilesExist": grpc.unary_unary_rpc_method_handler(
                    _handle_files_exist,
                    request_deserializer=lambda x: x,
                    response_serializer=lambda x: x,
                ),
                "GenerateImage": grpc.unary_stream_rpc_method_handler(
                    _handle_generate,
                    request_deserializer=lambda x: x,
                    response_serializer=lambda x: x,
                ),
            },
        )
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=8),
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )
        server.add_generic_rpc_handlers((handler,))
        server.add_insecure_port(self.endpoint)
        server.start()
        self._server = server
        return self

    def stop(self) -> None:
        if self._server is not None:
            ev = self._server.stop(grace=0.5)
            ev.wait(timeout=2.0)
            self._server = None
