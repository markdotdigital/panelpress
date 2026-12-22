"""Black-box integrated acceptance tests for Wave 1 via FastAPI TestClient & ephemeral 127.0.0.1 servers."""

from __future__ import annotations

import asyncio
import base64
import http.server
import io
import json
import re
import socket
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.app import create_app


def _make_png_bytes(
    width: int = 512,
    height: int = 512,
    color: tuple[int, int, int] = (32, 48, 72),
) -> bytes:
    im = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(im)
    draw.ellipse(
        [width // 4, height // 5, (3 * width) // 4, (4 * height) // 5],
        fill=(220, 185, 165),
        outline=(15, 15, 20),
        width=3,
    )
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    im.close()
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 128, height: int = 128) -> bytes:
    im = Image.new("RGB", (width, height), (140, 80, 50))
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    im.close()
    return buf.getvalue()


def _make_wav_bytes(duration_sec: float = 0.25, sr: int = 24000) -> bytes:
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    pcm = np.clip(0.4 * np.sin(2.0 * np.pi * 360.0 * t), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class _HeadroomMockServer:
    """Ephemeral 127.0.0.1 Protected Node headroom server."""

    def __init__(self) -> None:
        self.request_count = 0
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def do_GET(self) -> None:
                parent.request_count += 1
                payload = json.dumps(
                    {
                        "ok": True,
                        "power_source": "ac",
                        "battery_pct": 100.0,
                        "lid_closed": False,
                        "memory_available_gb": 32.0,
                        "memory_free_pct": 70.0,
                        "total_ram_gb": 64.0,
                        "lmstudio_loaded_models": [],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/status"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class _ComfyAcceptanceServer:
    """Ephemeral 127.0.0.1 ComfyUI HTTP + WebSocket mock server."""

    def __init__(self) -> None:
        self.ws_mode = "normal"
        self.requests: list[tuple[str, str]] = []
        self.submitted_prompts: list[dict[str, Any]] = []
        self.uploaded_files: dict[str, bytes] = {}
        self.interrupt_calls: list[dict[str, Any]] = []
        self._ws_queues: dict[str, asyncio.Queue[tuple[str, Any]]] = {}
        self._history: dict[str, dict[str, Any]] = {}
        self._prompt_seq = 0
        self._output_png = _make_png_bytes(512, 512)
        self._sock: socket.socket | None = None
        self._srv: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> _ComfyAcceptanceServer:
        app = FastAPI()

        @app.get("/system_stats")
        async def system_stats(request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            return {
                "system": {"comfyui_version": "0.3.18"},
                "devices": [
                    {
                        "name": "Acceptance Mock GPU 12GB",
                        "type": "cuda",
                        "vram_total": 12 * (1024**3),
                        "vram_free": 10 * (1024**3),
                    }
                ],
            }

        @app.get("/object_info")
        async def object_info(request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            return {
                "CheckpointLoaderSimple": {
                    "input": {
                        "required": {
                            "ckpt_name": [
                                [
                                    "juggernaut_xl_v9.safetensors",
                                    "illustrious_xl_v1.safetensors",
                                    "flux1-dev.safetensors",
                                    "z_image_turbo_1.0.safetensors",
                                ]
                            ]
                        }
                    }
                },
                "LoraLoader": {
                    "input": {"required": {"lora_name": [["manga_linework.safetensors"]]}}
                },
                "LoraLoaderModelOnly": {
                    "input": {"required": {"lora_name": [["flux_ink.safetensors"]]}}
                },
                "KSampler": {
                    "input": {
                        "required": {
                            "sampler_name": [["euler", "euler_ancestral", "dpmpp_2m"]],
                            "scheduler": [["normal", "karras", "simple"]],
                        }
                    }
                },
                "FluxGuidance": {"input": {"required": {"guidance": ["FLOAT"]}}},
                "EmptySD3LatentImage": {"input": {"required": {}}},
                "CLIPSetLastLayer": {"input": {"required": {}}},
                "IPAdapterUnifiedLoader": {"input": {"required": {}}},
                "IPAdapterAdvanced": {"input": {"required": {}}},
            }

        @app.get("/queue")
        async def queue_info(request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            return {"queue_running": [], "queue_pending": []}

        @app.post("/upload/image")
        async def upload_image(request: Request) -> dict[str, Any]:
            self.requests.append(("POST", request.url.path))
            form = await request.form()
            up = form.get("image")
            if up is None:
                raise HTTPException(status_code=400, detail="Missing image")
            raw = await up.read()
            fname = getattr(up, "filename", None) or "uploaded.png"
            self.uploaded_files[fname] = raw
            return {"name": fname, "subfolder": "", "type": "input"}

        @app.post("/interrupt")
        async def interrupt(request: Request) -> dict[str, Any]:
            self.requests.append(("POST", request.url.path))
            try:
                body = await request.json()
            except Exception:
                body = {}
            self.interrupt_calls.append(body if isinstance(body, dict) else {})
            return {"ok": True}

        @app.post("/prompt")
        async def submit_prompt(request: Request) -> Response:
            self.requests.append(("POST", request.url.path))
            body = await request.json()
            self.submitted_prompts.append(body)
            self._prompt_seq += 1
            pid = f"pid_{self._prompt_seq}"
            cid = str(body.get("client_id") or "")
            q = self._ws_queues.get(cid)

            async def _drive() -> None:
                await asyncio.sleep(0.01)
                if q is not None:
                    await q.put(("json", {"type": "execution_start", "data": {"prompt_id": pid}}))
                if self.ws_mode == "hang":
                    return
                if q is not None:
                    jpeg_frame = struct.pack(">II", 1, 1) + _make_jpeg_bytes()
                    await q.put(("bytes", jpeg_frame))
                    await q.put(
                        (
                            "json",
                            {
                                "type": "progress",
                                "data": {"prompt_id": pid, "value": 4, "max": 4},
                            },
                        )
                    )
                self._history[pid] = {
                    "status": {"status_str": "success"},
                    "outputs": {
                        "8": {
                            "images": [
                                {"filename": f"{pid}.png", "subfolder": "", "type": "output"}
                            ]
                        }
                    },
                }
                if q is not None:
                    await q.put(
                        (
                            "json",
                            {
                                "type": "executed",
                                "data": {
                                    "prompt_id": pid,
                                    "output": {
                                        "images": [
                                            {
                                                "filename": f"{pid}.png",
                                                "subfolder": "",
                                                "type": "output",
                                            }
                                        ]
                                    },
                                },
                            },
                        )
                    )

            asyncio.create_task(_drive())
            return JSONResponse(
                status_code=200,
                content={"prompt_id": pid, "number": self._prompt_seq},
            )

        @app.get("/history/{prompt_id}")
        async def get_history(prompt_id: str, request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            if prompt_id in self._history:
                return {prompt_id: self._history[prompt_id]}
            return {}

        @app.get("/view")
        async def view_image(request: Request) -> Response:
            self.requests.append(("GET", request.url.path))
            return Response(content=self._output_png, media_type="image/png")

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            cid = ws.query_params.get("clientId", "")
            q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            self._ws_queues[cid] = q
            try:
                while True:
                    kind, val = await q.get()
                    if kind == "json":
                        await ws.send_json(val)
                    elif kind == "bytes":
                        await ws.send_bytes(val)
            except WebSocketDisconnect:
                pass
            finally:
                self._ws_queues.pop(cid, None)

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.listen(32)
        self._sock = sock
        cfg = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self._srv = uvicorn.Server(cfg)

        def _run() -> None:
            assert self._srv is not None
            asyncio.run(self._srv.serve(sockets=[sock]))

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while not self._srv.started and time.monotonic() < deadline:
            time.sleep(0.01)
        return self

    def stop(self) -> None:
        if self._srv is not None:
            self._srv.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass


class _KokoroSidecarMockServer:
    """Ephemeral 127.0.0.1 OpenAI-compatible Kokoro HTTP TTS sidecar."""

    def __init__(self) -> None:
        self.speech_calls: list[dict[str, Any]] = []
        wav_bytes = _make_wav_bytes(0.25, 24000)
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/audio/voices":
                    body = json.dumps({"voices": ["af_heart", "am_adam", "bf_emma"]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                if self.path != "/v1/audio/speech":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.speech_calls.append(payload)
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class _OpenRouterAcceptanceServer:
    """Ephemeral 127.0.0.1 OpenRouter mock supporting /models, Showrunner chat, and VLM QA."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                headers = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append({"method": "GET", "path": self.path, "headers": headers})
                if self.path.endswith("/models"):
                    self._send_json(
                        200,
                        {
                            "data": [
                                {
                                    "id": "anthropic/claude-3.5-sonnet",
                                    "architecture": {
                                        "modality": "text+image->text",
                                        "input_modalities": ["text", "image"],
                                    },
                                },
                                {
                                    "id": "openai/gpt-4o",
                                    "architecture": {
                                        "modality": "text+image->text",
                                        "input_modalities": ["text", "image"],
                                    },
                                },
                            ]
                        },
                    )
                    return
                self._send_json(404, {"error": {"message": "Not found", "code": 404}})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                headers = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append(
                    {"method": "POST", "path": self.path, "headers": headers, "payload": payload}
                )
                messages = payload.get("messages") or []
                sys_txt = str(messages[0].get("content") or "") if messages else ""

                # VLM QA Audit response
                if "Panel QA" in sys_txt or "finger_anatomy_ok" in sys_txt or payload.get("response_format"):
                    self._send_json(
                        200,
                        {
                            "model": payload.get("model", "anthropic/claude-3.5-sonnet"),
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": json.dumps(
                                            {
                                                "pass": True,
                                                "score": 95,
                                                "subject_count": 1,
                                                "twin_clone_detected": False,
                                                "finger_anatomy_ok": True,
                                                "facial_coherence_ok": True,
                                                "prompt_adherence_ok": True,
                                                "identity_match_ok": True,
                                                "face_bbox": [0.25, 0.15, 0.72, 0.58],
                                                "face_bboxes": [[0.25, 0.15, 0.72, 0.58]],
                                                "speaker_faces": {"Hero": [0.25, 0.15, 0.72, 0.58]},
                                                "defects": [],
                                                "reroll_recommended": False,
                                                "notes": "OpenRouter VLM QA passed cleanly.",
                                            }
                                        ),
                                    }
                                }
                            ],
                        },
                    )
                    return

                # Showrunner turn with OpenAI nested tool call -> final summary
                has_tool_result = any(m.get("role") == "tool" for m in messages)
                if payload.get("tools") and not has_tool_result:
                    self._send_json(
                        200,
                        {
                            "model": payload.get("model", "anthropic/claude-3.5-sonnet"),
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "call_or_acc_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "get_project_state",
                                                    "arguments": json.dumps({"include_pages": True}),
                                                },
                                            }
                                        ],
                                    }
                                }
                            ],
                        },
                    )
                    return

                self._send_json(
                    200,
                    {
                        "model": payload.get("model", "anthropic/claude-3.5-sonnet"),
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "OpenRouter Showrunner inspected project state cleanly.",
                                }
                            }
                        ],
                    },
                )

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _create_isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("PANELPRESS_DISABLE_REMOTE_CATALOG", "1")
    studio_cfg = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    studio_cfg.write_text(
        yaml.safe_dump(
            {
                "server": {"host": "127.0.0.1", "port": 8090, "projects_dir": str(projects_dir)},
                "engines": [
                    {
                        "id": "blueprint-local",
                        "name": "Blueprint Local",
                        "role": "image",
                        "adapter": "blueprint",
                        "enabled": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    local_cfg.write_text("{}", encoding="utf-8")
    app = create_app(
        config_path=studio_cfg,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    return TestClient(app)


def test_wave1_registry_and_genre_ranked_engine_models_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comfy = _ComfyAcceptanceServer().start()
    try:
        client = _create_isolated_client(tmp_path, monkeypatch)

        # 1. GET /api/models/registry covers all 5 required Wave 1 model families
        reg_resp = client.get("/api/models/registry")
        assert reg_resp.status_code == 200
        reg_json = reg_resp.json()
        assert reg_json["ok"] is True
        families = {m["family"] for m in reg_json["models"]}
        spec_ids = {m["id"] for m in reg_json["models"]}
        assert any(f.startswith("flux") for f in families)
        assert {"sdxl", "illustrious", "pony"}.issubset(families)
        assert "qwen_image" in families
        assert "z_image" in families
        assert {"cloud_flux_kontext", "cloud_gemini_image", "cloud_gpt_image"}.issubset(spec_ids)

        # 2. GET /api/models/recommend?genre=bw_noir_manga&vram_gb=8 returns non-alphabetical ranked list
        rec_resp = client.get("/api/models/recommend?genre=bw_noir_manga&vram_gb=8")
        assert rec_resp.status_code == 200
        recs = rec_resp.json()["recommendations"]
        assert len(recs) >= 5
        rec_spec_ids = [r["spec_id"] for r in recs]
        assert rec_spec_ids != sorted(rec_spec_ids)
        # Anime/manga 7GB checkpoints fit 8GB and rank ahead of >8GB FLUX.1 dev
        assert recs[0]["vram_fit"] in {"fits", "tight"}
        assert recs[0]["min_vram_gb"] <= 8.0
        if "flux_1_dev" in rec_spec_ids:
            assert rec_spec_ids.index("illustrious_xl") < rec_spec_ids.index("flux_1_dev")

        # 3. Create ComfyUI engine and check GET /api/engines/{id}/models?genre=color_shonen
        create_resp = client.post(
            "/api/engines",
            json={
                "id": "comfy-acc",
                "name": "Comfy Acceptance",
                "role": "image",
                "adapter": "comfyui",
                "endpoint": comfy.base_url,
                "default_model": "illustrious_xl_v1.safetensors",
            },
        )
        assert create_resp.status_code == 201

        models_resp = client.get(
            "/api/engines/comfy-acc/models?genre=color_shonen&include_catalog=false"
        )
        assert models_resp.status_code == 200
        models_body = models_resp.json()
        entries = [m for m in models_body["models"] if m.get("installed")]
        files = [m["file"] for m in entries]
        assert files == [m["file"] for m in sorted(entries, key=lambda x: -x["recommendation_score"])]
        assert files != sorted(files)
        assert files.index("illustrious_xl_v1.safetensors") < files.index("juggernaut_xl_v9.safetensors")
        for entry in entries:
            assert "min_vram_gb" in entry
            assert "max_refs" in entry
            assert "lora_format" in entry
            assert "prompt_syntax" in entry
            assert "recommendation_score" in entry
    finally:
        comfy.stop()


def test_wave1_comfyui_http_lifecycle_directive5_and_human_only_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comfy = _ComfyAcceptanceServer().start()
    headroom = _HeadroomMockServer()
    try:
        client = _create_isolated_client(tmp_path, monkeypatch)

        # 1. Create ComfyUI engine with Protected Node GuardPolicy
        eng_resp = client.post(
            "/api/engines",
            json={
                "id": "comfy-guarded",
                "name": "Guarded ComfyUI",
                "role": "image",
                "adapter": "comfyui",
                "endpoint": comfy.base_url,
                "default_model": "illustrious_xl_v1.safetensors",
                "guard_policy": {
                    "headroom_url": headroom.url,
                    "require_human_approval": True,
                    "min_free_gb": 6.0,
                    "safety_margin_gb": 6.0,
                },
            },
        )
        assert eng_resp.status_code == 201

        # 2. Probe engine via POST /api/engines/{id}/probe
        probe_resp = client.post("/api/engines/comfy-guarded/probe")
        assert probe_resp.status_code == 200
        probe_data = probe_resp.json()["probe"]
        assert probe_data["online"] is True
        assert probe_data["status"] == "approval_needed"
        assert "illustrious_xl_v1.safetensors" in probe_data["models"]

        # 3. Create project & populate slot s1 via HTTP API
        proj_resp = client.post(
            "/api/projects",
            json={
                "slug": "wave1-comfy-acc",
                "title": "Wave 1 Comfy Acceptance",
                "default_image_engine_id": "comfy-guarded",
                "initial_template": "turning_point_4panel",
                "style_preset": "color_shonen",
            },
        )
        assert proj_resp.status_code == 201
        patch_resp = client.patch(
            "/api/projects/wave1-comfy-acc/pages/1",
            json={
                "slots": {
                    "s1": {
                        "chunks": ["Hero", "rooftop duel", "dynamic slash", "night city"],
                    }
                }
            },
        )
        assert patch_resp.status_code == 200

        # 4. Human-only Protected Node boundary: agent caller gets 403, human gets 200
        for bad_kwargs in (
            {"json": {"action": "grant", "from_tool": True}},
            {"json": {"action": "grant", "human_confirmed": False}},
            {"json": {"action": "grant", "source": "showrunner"}, "headers": {"X-Agent-Caller": "showrunner"}},
            {"json": {"action": "grant"}, "headers": {"X-Tool-Caller": "mcp"}},
        ):
            r_403 = client.post("/api/engines/comfy-guarded/approval", **bad_kwargs)
            assert r_403.status_code == 403

        r_del_403 = client.delete(
            "/api/engines/comfy-guarded/approval",
            headers={"X-Agent-Caller": "showrunner"},
        )
        assert r_del_403.status_code == 403

        r_human = client.post(
            "/api/engines/comfy-guarded/approval",
            json={"action": "grant", "scope": "window", "duration_minutes": 30, "human_confirmed": True},
        )
        assert r_human.status_code == 200
        assert r_human.json()["approval"]["approved"] is True

        # 5. Render panel via HTTP API
        render_resp = client.post(
            "/api/projects/wave1-comfy-acc/slots/s1/render",
            json={"page_number": 1, "ensure_cast_sheets": False},
        )
        assert render_resp.status_code == 200
        render_body = render_resp.json()
        assert render_body["ok"] is True
        assert render_body["render"]["engine_id"] == "comfy-guarded"
        rel_img = render_body["render"]["image_path"]
        img_get = client.get(f"/api/projects/wave1-comfy-acc/files/{rel_img}")
        assert img_get.status_code == 200
        assert img_get.content.startswith(b"\x89PNG")

        # 6. Directive 5 fail-fast invalid mask -> 422 BEFORE Protected Node gate or ComfyUI
        del_rev = client.delete("/api/engines/comfy-guarded/approval?reason=pre_d5_test")
        assert del_rev.status_code == 200

        headroom_before = headroom.request_count
        comfy_reqs_before = len(comfy.requests)

        tiny_mask_b64 = base64.b64encode(_make_png_bytes(32, 32, (255, 255, 255))).decode("ascii")
        d5_resp = client.post(
            "/api/projects/wave1-comfy-acc/slots/s1/inpaint",
            json={"page_number": 1, "mask_b64": tiny_mask_b64, "prompt": "fix eyes"},
        )
        assert d5_resp.status_code == 422
        assert headroom.request_count == headroom_before
        assert len(comfy.requests) == comfy_reqs_before

        # 7. Re-approve and verify DELETE /api/engines/{id}/approval immediately cancels active render
        assert (
            client.post(
                "/api/engines/comfy-guarded/approval",
                json={"action": "grant", "scope": "window", "duration_minutes": 30},
            ).status_code
            == 200
        )
        comfy.ws_mode = "hang"
        comfy.submitted_prompts.clear()
        comfy._history.clear()
        comfy.interrupt_calls.clear()

        render_outcome: dict[str, Any] = {}
        done_ev = threading.Event()

        def _bg_render() -> None:
            try:
                bg_client = TestClient(client.app)
                resp = bg_client.post(
                    "/api/projects/wave1-comfy-acc/slots/s1/render",
                    json={"page_number": 1, "job_id": "job_acc_cancel", "ensure_cast_sheets": False},
                )
                render_outcome["status"] = resp.status_code
                render_outcome["body"] = resp.json()
            finally:
                done_ev.set()

        t = threading.Thread(target=_bg_render, daemon=True)
        t.start()

        deadline = time.monotonic() + 3.0
        while not comfy.submitted_prompts and time.monotonic() < deadline:
            time.sleep(0.01)
        assert comfy.submitted_prompts
        assert not done_ev.is_set(), f"bg_render exited before revoke: {render_outcome}"

        t0 = time.monotonic()
        cancel_resp = client.delete("/api/engines/comfy-guarded/approval?reason=emergency_stop")
        cancel_elapsed = time.monotonic() - t0
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["approval"]["cancelled_streams"] == 1
        assert cancel_elapsed < 0.25
        assert done_ev.wait(timeout=1.5)
        assert render_outcome.get("status") == 409
        assert len(comfy.interrupt_calls) >= 1
    finally:
        comfy.stop()
        headroom.stop()


def test_wave1_kokoro_tts_http_lifecycle_and_cached_playback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kokoro_srv = _KokoroSidecarMockServer()
    try:
        client = _create_isolated_client(tmp_path, monkeypatch)

        # 1. Create kokoro_tts engine (role="tts")
        create_resp = client.post(
            "/api/engines",
            json={
                "id": "kokoro-acc",
                "name": "Kokoro Acceptance",
                "role": "tts",
                "adapter": "kokoro_tts",
                "endpoint": kokoro_srv.base_url,
            },
        )
        assert create_resp.status_code == 201

        # 2. GET /api/engines lists kokoro_tts engine + POST probe succeeds
        list_resp = client.get("/api/engines")
        assert list_resp.status_code == 200
        listed_kokoro = [e for e in list_resp.json()["engines"] if e["id"] == "kokoro-acc"]
        assert len(listed_kokoro) == 1
        assert listed_kokoro[0]["role"] == "tts"
        assert listed_kokoro[0]["adapter"] == "kokoro_tts"

        probe_resp = client.post("/api/engines/kokoro-acc/probe")
        assert probe_resp.status_code == 200
        assert probe_resp.json()["probe"]["online"] is True

        # 3. Create project with dialogue balloon via HTTP API
        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "wave1-kokoro-acc",
                    "title": "Kokoro Acceptance",
                    "initial_template": "turning_point_4panel",
                },
            ).status_code
            == 201
        )
        assert (
            client.patch(
                "/api/projects/wave1-kokoro-acc/pages/1",
                json={
                    "slots": {
                        "s1": {
                            "balloons": [
                                {
                                    "speaker": "Detective",
                                    "text": "The rain never stops in this district.",
                                    "style": "speech",
                                }
                            ]
                        }
                    }
                },
            ).status_code
            == 200
        )

        # 4. Inspect script before synthesis, then synthesize, then re-fetch script
        pre_script = client.get("/api/projects/wave1-kokoro-acc/playback/script")
        assert pre_script.status_code == 200
        beats = pre_script.json()["beats"]
        speech_beats = [b for b in beats if b["kind"] != "sfx" and b.get("text")]
        assert len(speech_beats) == 1
        beat_id = speech_beats[0]["beat_id"]

        synth_resp = client.post(
            "/api/projects/wave1-kokoro-acc/playback/synthesize",
            json={"beat_id": beat_id, "engine_id": "kokoro-acc"},
        )
        assert synth_resp.status_code == 200
        synth_json = synth_resp.json()
        assert synth_json["ok"] is True
        assert synth_json["fallback_mode"] is None
        assert synth_json["engine_id"] == "kokoro-acc"
        assert synth_json["model"] == "kokoro-82m"
        assert synth_json["audio_url"] and synth_json["audio_url"].endswith(".wav")

        post_script = client.get("/api/projects/wave1-kokoro-acc/playback/script")
        assert post_script.status_code == 200
        post_beat = next(b for b in post_script.json()["beats"] if b["beat_id"] == beat_id)
        assert post_beat["cached"] is True
        assert post_beat["audio_url"] == synth_json["audio_url"]

        wav_resp = client.get(post_beat["audio_url"])
        assert wav_resp.status_code == 200
        assert wav_resp.content[:4] == b"RIFF"
    finally:
        kokoro_srv.stop()


def test_wave1_openrouter_http_lifecycle_showrunner_vlm_qa_and_static_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    or_srv = _OpenRouterAcceptanceServer()
    try:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        client = _create_isolated_client(tmp_path, monkeypatch)

        # 1. Create OpenRouter writer engine
        create_resp = client.post(
            "/api/engines",
            json={
                "id": "openrouter-acc",
                "name": "OpenRouter Acceptance",
                "role": "writer",
                "adapter": "openrouter",
                "endpoint": f"{or_srv.base_url}/api/v1",
                "api_key_env": "OPENROUTER_API_KEY",
                "default_model": "anthropic/claude-3.5-sonnet",
            },
        )
        assert create_resp.status_code == 201

        # 2. Probe without OPENROUTER_API_KEY -> offline + shared_secret_missing=True
        probe_missing = client.post("/api/engines/openrouter-acc/probe")
        assert probe_missing.status_code == 200
        pm = probe_missing.json()["probe"]
        assert pm["online"] is False
        assert pm["status"] == "offline"
        assert pm["shared_secret_missing"] is True

        # 3. Probe with OPENROUTER_API_KEY set -> online + vision models tagged
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-not-real")
        probe_ok = client.post("/api/engines/openrouter-acc/probe")
        assert probe_ok.status_code == 200
        po = probe_ok.json()["probe"]
        assert po["online"] is True
        assert po["status"] == "online"
        assert "anthropic/claude-3.5-sonnet" in po["vlm_models"]

        # 4. Create project, render a blueprint panel, run Showrunner turn & VLM QA via OpenRouter
        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "wave1-or-acc",
                    "title": "OpenRouter Acceptance",
                    "default_image_engine_id": "blueprint-local",
                    "default_writer_engine_id": "openrouter-acc",
                    "initial_template": "turning_point_4panel",
                },
            ).status_code
            == 201
        )
        assert (
            client.patch(
                "/api/projects/wave1-or-acc/pages/1",
                json={"slots": {"s1": {"chunks": ["Hero", "standing", "alley", "rain"]}}},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/projects/wave1-or-acc/slots/s1/render",
                json={"page_number": 1, "ensure_cast_sheets": False},
            ).status_code
            == 200
        )

        sr_resp = client.post(
            "/api/projects/wave1-or-acc/showrunner/turn",
            json={
                "prompt": "Inspect the project state and summarize.",
                "engine_id": "openrouter-acc",
                "autonomy_level": 3,
                "active_page_number": 1,
                "active_slot_id": "s1",
            },
        )
        assert sr_resp.status_code == 200
        sr_json = sr_resp.json()
        assert sr_json["ok"] is True
        assert sr_json["mode"] == "openrouter"
        assert "inspected project state" in sr_json["content"].lower()

        qa_resp = client.post(
            "/api/projects/wave1-or-acc/slots/s1/qa",
            json={
                "page_number": 1,
                "use_vlm": True,
                "engine_id": "openrouter-acc",
            },
        )
        assert qa_resp.status_code == 200
        qa_json = qa_resp.json()
        assert qa_json["ok"] is True
        assert qa_json["qa_report"]["vlm_mode"] == "openrouter_vlm"
        assert qa_json["qa_report"]["passed"] is True
        assert qa_json["qa_report"]["score"] == 95

        # 5. Static bundle check: GET / serves index.html and referenced JS/CSS assets return 200
        idx_resp = client.get("/")
        assert idx_resp.status_code == 200
        html = idx_resp.text
        assert '<div id="root"></div>' in html
        asset_paths = re.findall(r'(?:src|href)="(/assets/[^"]+)"', html)
        assert len(asset_paths) >= 2
        assert any(p.endswith(".js") for p in asset_paths)
        assert any(p.endswith(".css") for p in asset_paths)
        for asset_path in asset_paths:
            a_resp = client.get(asset_path)
            assert a_resp.status_code == 200, f"Static asset failed: {asset_path}"
            assert len(a_resp.content) > 0
    finally:
        or_srv.stop()
