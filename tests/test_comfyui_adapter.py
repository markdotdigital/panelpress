"""Comprehensive tests for M2 ComfyUI Adapter & Portable API Workflows."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.base import AdapterInpaintRequest, AdapterRenderRequest
from panelpress.adapters.comfyui import (
    ComfyUIAdapter,
    build_comfyui_workflow,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.model_manager import list_engine_models, unload_engine_model
from panelpress.models import EngineConfig, GuardPolicy, ProjectState
from panelpress.render_service import MaskValidationError

_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "src" / "panelpress" / "workflows" / "comfyui"


def _make_png_bytes(width: int = 512, height: int = 512, color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    im.close()
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 128, height: int = 128, color: tuple[int, int, int] = (180, 90, 40)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    im.close()
    return buf.getvalue()


class _MockComfyServer:
    """Ephemeral 127.0.0.1 HTTP + WebSocket ComfyUI mock server (supports reverse-proxy subpaths & Bearer auth)."""

    def __init__(
        self,
        *,
        prefix: str = "",
        required_token: str | None = None,
        object_info: dict[str, Any] | None = None,
        ws_mode: str = "normal",
        prompt_error: dict[str, Any] | None = None,
        output_size: tuple[int, int] = (512, 512),
    ) -> None:
        self.prefix = prefix.rstrip("/")
        self.required_token = required_token
        self.ws_mode = ws_mode
        self.prompt_error = prompt_error
        self.output_size = output_size
        self.object_info: dict[str, Any] = (
            object_info
            if object_info is not None
            else {
                "CheckpointLoaderSimple": {
                    "input": {
                        "required": {
                            "ckpt_name": [
                                [
                                    "flux1-dev.safetensors",
                                    "illustrious_xl_v1.safetensors",
                                    "qwen-image-edit-2511.safetensors",
                                    "sd_xl_base_1.0.safetensors",
                                ]
                            ]
                        }
                    }
                },
                "UNETLoader": {
                    "input": {
                        "required": {
                            "unet_name": [["flux1-dev-unet.safetensors"]]
                        }
                    }
                },
                "UnetLoaderGGUF": {
                    "input": {
                        "required": {
                            "unet_name": [["flux1-dev-Q4_K_S.gguf"]]
                        }
                    }
                },
                "DualCLIPLoader": {
                    "input": {
                        "required": {
                            "clip_name1": [["t5xxl_fp8_e4m3fn.safetensors"]],
                            "clip_name2": [["clip_l.safetensors"]],
                        }
                    }
                },
                "VAELoader": {
                    "input": {"required": {"vae_name": [["ae.safetensors"]]}}
                },
                "LoraLoader": {
                    "input": {"required": {"lora_name": [["style_ink.safetensors"]]}}
                },
                "LoraLoaderModelOnly": {
                    "input": {"required": {"lora_name": [["flux_ink.safetensors"]]}}
                },
                "KSampler": {
                    "input": {
                        "required": {
                            "sampler_name": [["euler", "euler_ancestral", "dpmpp_2m", "ddim", "lcm"]],
                            "scheduler": [["normal", "karras", "simple"]],
                        }
                    }
                },
                "FluxGuidance": {"input": {"required": {"guidance": ["FLOAT"]}}},
                "EmptySD3LatentImage": {"input": {"required": {}}},
                "CLIPSetLastLayer": {"input": {"required": {}}},
                "IPAdapterUnifiedLoader": {"input": {"required": {}}},
                "IPAdapterAdvanced": {"input": {"required": {}}},
                "ReferenceLatent": {"input": {"required": {}}},
                "TextEncodeQwenImageEdit": {"input": {"required": {}}},
                "TextEncodeQwenImageEditPlus": {"input": {"required": {}}},
            }
        )

        self.requests: list[tuple[str, str]] = []
        self.uploaded_files: dict[str, bytes] = {}
        self.submitted_prompts: list[dict[str, Any]] = []
        self.free_calls: list[dict[str, Any]] = []
        self.interrupt_calls: list[dict[str, Any]] = []
        self.ws_headers_seen: list[dict[str, str]] = []
        self.output_image_bytes = _make_png_bytes(*output_size)
        self._cancel_async: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws_queues: dict[str, asyncio.Queue[tuple[str, Any]]] = {}
        self._history: dict[str, dict[str, Any]] = {}
        self._sock: socket.socket | None = None
        self._srv: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}{self.prefix}"

    def _check_auth(self, headers: Any) -> None:
        if self.required_token:
            auth = str(headers.get("authorization") or "")
            if auth != f"Bearer {self.required_token}":
                raise HTTPException(status_code=401, detail="Unauthorized")

    def start(self) -> _MockComfyServer:
        app = FastAPI()
        pfx = self.prefix

        @app.get(f"{pfx}/system_stats")
        async def system_stats(request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            self._check_auth(request.headers)
            return {
                "system": {"comfyui_version": "0.3.14"},
                "devices": [
                    {
                        "name": "Mock GPU 16GB",
                        "type": "cuda",
                        "vram_total": 16 * (1024**3),
                        "vram_free": 14 * (1024**3),
                    }
                ],
            }

        @app.get(f"{pfx}/object_info")
        async def object_info(request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            self._check_auth(request.headers)
            return self.object_info

        @app.get(f"{pfx}/queue")
        async def queue_info(request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            self._check_auth(request.headers)
            return {"queue_running": [], "queue_pending": []}

        @app.post(f"{pfx}/upload/image")
        async def upload_image(request: Request) -> dict[str, Any]:
            self.requests.append(("POST", request.url.path))
            self._check_auth(request.headers)
            form = await request.form()
            up = form.get("image")
            assert up is not None
            raw = await up.read()
            fname = getattr(up, "filename", None) or "uploaded.png"
            self.uploaded_files[fname] = raw
            return {"name": fname, "subfolder": "", "type": "input"}

        @app.post(f"{pfx}/free")
        async def free_vram(request: Request) -> dict[str, Any]:
            self.requests.append(("POST", request.url.path))
            self._check_auth(request.headers)
            body = await request.json()
            self.free_calls.append(body)
            return {"ok": True}

        @app.post(f"{pfx}/interrupt")
        async def interrupt(request: Request) -> dict[str, Any]:
            self.requests.append(("POST", request.url.path))
            self._check_auth(request.headers)
            try:
                body = await request.json()
            except Exception:
                body = {}
            self.interrupt_calls.append(body if isinstance(body, dict) else {})
            if self._cancel_async is not None:
                self._cancel_async.set()
            return {"ok": True}

        @app.post(f"{pfx}/prompt")
        async def submit_prompt(request: Request) -> Response:
            self.requests.append(("POST", request.url.path))
            self._check_auth(request.headers)
            body = await request.json()
            if self.prompt_error is not None:
                return JSONResponse(status_code=400, content=self.prompt_error)
            self.submitted_prompts.append(body)
            pid = f"pid_{len(self.submitted_prompts)}"
            cid = str(body.get("client_id") or "")
            q = self._ws_queues.get(cid)

            async def _drive() -> None:
                await asyncio.sleep(0.01)
                if q is not None:
                    await q.put(("json", {"type": "execution_start", "data": {"prompt_id": pid}}))
                if self.ws_mode == "drop_after_start":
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
                        await q.put(("close", None))
                    return
                if self.ws_mode == "execution_error":
                    if q is not None:
                        await q.put(
                            (
                                "json",
                                {
                                    "type": "execution_error",
                                    "data": {
                                        "prompt_id": pid,
                                        "node_type": "KSampler",
                                        "exception_message": "CUDA OOM simulated",
                                    },
                                },
                            )
                        )
                    return
                if self.ws_mode == "hang":
                    return

                if q is not None:
                    # Send binary JPEG preview (event=1, fmt=1) and binary PNG preview (event=1, fmt=2)
                    jpeg_frame = struct.pack(">II", 1, 1) + _make_jpeg_bytes()
                    await q.put(("bytes", jpeg_frame))
                    await asyncio.sleep(0.12)
                    png_frame = struct.pack(">II", 1, 2) + _make_png_bytes(64, 64, (20, 200, 80))
                    await q.put(("bytes", png_frame))
                    await q.put(
                        (
                            "json",
                            {
                                "type": "progress",
                                "data": {"prompt_id": pid, "value": 2, "max": 4},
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
                                            {"filename": f"{pid}.png", "subfolder": "", "type": "output"}
                                        ]
                                    },
                                },
                            },
                        )
                    )

            asyncio.create_task(_drive())
            return JSONResponse(status_code=200, content={"prompt_id": pid, "number": len(self.submitted_prompts)})

        @app.get(f"{pfx}/history/{{prompt_id}}")
        async def get_history(prompt_id: str, request: Request) -> dict[str, Any]:
            self.requests.append(("GET", request.url.path))
            self._check_auth(request.headers)
            if prompt_id in self._history:
                return {prompt_id: self._history[prompt_id]}
            return {}

        @app.get(f"{pfx}/view")
        async def view_image(request: Request, filename: str = "") -> Response:
            del filename
            self.requests.append(("GET", request.url.path))
            self._check_auth(request.headers)
            return Response(content=self.output_image_bytes, media_type="image/png")

        @app.websocket(f"{pfx}/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            self.ws_headers_seen.append({k.lower(): v for k, v in ws.headers.items()})
            if self.required_token:
                if ws.headers.get("authorization") != f"Bearer {self.required_token}":
                    await ws.close(code=1008)
                    return
            await ws.accept()
            cid = ws.query_params.get("clientId", "")
            q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            self._ws_queues[cid] = q
            try:
                while True:
                    kind, val = await q.get()
                    if kind == "close":
                        await ws.close()
                        break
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


def _make_engine(
    endpoint: str,
    *,
    engine_id: str = "comfy-test",
    api_key_env: str | None = None,
    secret_env: str | None = None,
    guard_policy: GuardPolicy | None = None,
    extra: dict[str, Any] | None = None,
) -> EngineConfig:
    return EngineConfig(
        id=engine_id,
        name="Comfy Test",
        role="image",
        adapter="comfyui",
        endpoint=endpoint,
        api_key_env=api_key_env,
        secret_env=secret_env,
        default_model="sd_xl_base_1.0.safetensors",
        guard_policy=guard_policy,
        extra=extra or {},
    )


def _make_render_req(
    tmp_path: Path,
    *,
    model: str | None = None,
    explicit_knobs: set[str] | None = None,
    force_raw_knobs: bool = False,
    loras: list[dict[str, Any]] | None = None,
    ref_images: list[Path] | None = None,
    cancel_event: threading.Event | None = None,
) -> AdapterRenderRequest:
    return AdapterRenderRequest(
        job_id="job_test_1",
        project_slug="proj-test",
        page_number=1,
        slot_id="s1",
        panel_id="p1_s1",
        render_id="ren_test_1",
        out_path=tmp_path / "out.png",
        width=512,
        height=512,
        chunks=("heroine", "jacket", "smirk", "rooftop"),
        prompt="heroine in jacket smirking on rooftop",
        negative_prompt="bad anatomy, blurry",
        seed=424242,
        model=model,
        sampler="DPM++ 2M AYS",
        steps=24,
        cfg_scale=5.5,
        clip_skip=2,
        explicit_knobs=explicit_knobs or set(),
        force_raw_knobs=force_raw_knobs,
        loras=loras or [],
        reference_images=ref_images or [],
        cancel_event=cancel_event,
    )


def test_bundled_workflows_valid_clean_room_and_optional_node_rewiring(tmp_path: Path) -> None:
    expected_files = (
        "flux_lora_gguf.json",
        "sdxl_illustrious_lora_ipa.json",
        "qwen_image_edit_multiref.json",
        "inpaint_mask.json",
    )
    for fname in expected_files:
        path = _WORKFLOWS_DIR / fname
        assert path.is_file(), f"Missing bundled workflow {fname}"
        raw_txt = path.read_text(encoding="utf-8")
        # Clean-room hygiene assertions
        assert "100." not in raw_txt
        assert ".ts.net" not in raw_txt
        assert "/Users/" not in raw_txt
        assert "sk-" not in raw_txt
        data = json.loads(raw_txt)
        assert isinstance(data, dict) and data
        for nid, node in data.items():
            assert isinstance(nid, str)
            assert isinstance(node, dict) and "class_type" in node and "inputs" in node

    eng = _make_engine("http://127.0.0.1:8188")
    ref_img = tmp_path / "ref.png"
    ref_img.write_bytes(_make_png_bytes(128, 128))

    # 1. Core-only object_info (lacks GGUF, IPAdapter, ReferenceLatent, QwenEdit, FluxGuidance, CLIPSetLastLayer, EmptySD3LatentImage)
    core_only_info = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sd_xl_base_1.0.safetensors", "flux1-dev.safetensors"]]}}},
        "CLIPTextEncode": {"input": {"required": {}}},
        "EmptyLatentImage": {"input": {"required": {}}},
        "KSampler": {"input": {"required": {"sampler_name": [["euler", "dpmpp_2m"]]}}},
        "VAEDecode": {"input": {"required": {}}},
        "SaveImage": {"input": {"required": {}}},
    }

    for model_name in (
        "flux1-dev-Q4_K_S.gguf",
        "illustrious_xl_v1.safetensors",
        "qwen-image-edit-2511.safetensors",
    ):
        req = _make_render_req(
            tmp_path,
            model=model_name,
            loras=[{"file": "style.safetensors", "weight": 0.7}],
            ref_images=[ref_img],
        )
        graph, _ = build_comfyui_workflow(
            req=req,
            engine=eng,
            chosen_model=model_name,
            object_info=core_only_info,
            uploaded_refs=["ref_0.png"],
        )
        classes = {n["class_type"] for n in graph.values()}
        assert "UnetLoaderGGUF" not in classes
        assert "IPAdapterUnifiedLoader" not in classes
        assert "IPAdapterAdvanced" not in classes
        assert "ReferenceLatent" not in classes
        assert "TextEncodeQwenImageEdit" not in classes
        assert "TextEncodeQwenImageEditPlus" not in classes
        assert "FluxGuidance" not in classes
        assert "CLIPSetLastLayer" not in classes
        assert "EmptySD3LatentImage" not in classes
        assert "CheckpointLoaderSimple" in classes
        assert "KSampler" in classes

    # 2. Full object_info with optional custom nodes present
    full_info = {
        **core_only_info,
        "UnetLoaderGGUF": {"input": {"required": {"unet_name": [["flux1-dev-Q4_K_S.gguf"]]}}},
        "DualCLIPLoader": {"input": {"required": {"clip_name1": [["t5xxl.safetensors"]], "clip_name2": [["clip_l.safetensors"]]}}},
        "VAELoader": {"input": {"required": {"vae_name": [["ae.safetensors"]]}}},
        "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["f.safetensors"]]}}},
        "FluxGuidance": {"input": {"required": {}}},
        "EmptySD3LatentImage": {"input": {"required": {}}},
        "CLIPSetLastLayer": {"input": {"required": {}}},
        "IPAdapterUnifiedLoader": {"input": {"required": {}}},
        "IPAdapterAdvanced": {"input": {"required": {}}},
        "TextEncodeQwenImageEditPlus": {"input": {"required": {}}},
    }

    g_gguf, _ = build_comfyui_workflow(
        req=_make_render_req(tmp_path, model="flux1-dev-Q4_K_S.gguf", loras=[{"file": "f.safetensors", "weight": 0.8}]),
        engine=eng,
        chosen_model="flux1-dev-Q4_K_S.gguf",
        object_info=full_info,
    )
    assert any(n["class_type"] == "UnetLoaderGGUF" for n in g_gguf.values())
    assert any(n["class_type"] == "DualCLIPLoader" for n in g_gguf.values())
    assert any(n["class_type"] == "LoraLoaderModelOnly" for n in g_gguf.values())
    assert any(n["class_type"] == "FluxGuidance" for n in g_gguf.values())

    g_ipa, _ = build_comfyui_workflow(
        req=_make_render_req(tmp_path, model="illustrious_xl_v1.safetensors"),
        engine=eng,
        chosen_model="illustrious_xl_v1.safetensors",
        object_info=full_info,
        uploaded_refs=["ref_0.png"],
    )
    assert any(n["class_type"] == "IPAdapterUnifiedLoader" for n in g_ipa.values())
    assert any(n["class_type"] == "IPAdapterAdvanced" for n in g_ipa.values())
    assert any(n["class_type"] == "CLIPSetLastLayer" for n in g_ipa.values())

    g_qwen, _ = build_comfyui_workflow(
        req=_make_render_req(tmp_path, model="qwen-image-edit-2511.safetensors"),
        engine=eng,
        chosen_model="qwen-image-edit-2511.safetensors",
        object_info=full_info,
        uploaded_refs=["ref_0.png", "ref_1.png"],
    )
    assert any(n["class_type"] == "TextEncodeQwenImageEditPlus" for n in g_qwen.values())

    # 3. Custom workflow override via engine.extra["workflows"]
    custom_tpl = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "orig.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 1,
                "steps": 10,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": "custom", "images": ["6", 0]}},
    }
    eng_custom = _make_engine("http://127.0.0.1:8188", extra={"workflows": {"default": custom_tpl}})
    g_custom, _ = build_comfyui_workflow(
        req=_make_render_req(tmp_path, model="custom_ckpt.safetensors"),
        engine=eng_custom,
        chosen_model="custom_ckpt.safetensors",
        object_info=core_only_info,
    )
    assert g_custom["1"]["inputs"]["ckpt_name"] == "custom_ckpt.safetensors"
    assert g_custom["7"]["inputs"]["filename_prefix"] == "custom"


def test_comfyui_explicit_knobs_vs_registry_defaults(tmp_path: Path) -> None:
    eng = _make_engine("http://127.0.0.1:8188")

    # 1. Registry defaults win when explicit_knobs is empty (FLUX.1 dev: steps=28, cfg=1.0, euler/simple, guidance=3.5, neg="")
    g_def, knobs_def = build_comfyui_workflow(
        req=_make_render_req(tmp_path, model="flux1-dev.safetensors", explicit_knobs=set()),
        engine=eng,
        chosen_model="flux1-dev.safetensors",
        object_info={},
    )
    assert knobs_def["steps"] == 28
    assert knobs_def["cfg_scale"] == 1.0
    assert knobs_def["comfy_sampler"] == "euler"
    assert knobs_def["comfy_scheduler"] == "simple"
    assert g_def["4"]["inputs"]["guidance"] == 3.5
    assert g_def["3"]["inputs"]["text"] == ""
    assert g_def["6"]["inputs"]["steps"] == 28
    assert g_def["6"]["inputs"]["cfg"] == 1.0

    # 2. Explicit knobs override only those knobs
    g_exp, knobs_exp = build_comfyui_workflow(
        req=_make_render_req(
            tmp_path,
            model="flux1-dev.safetensors",
            explicit_knobs={"steps", "cfg_scale", "sampler"},
        ),
        engine=eng,
        chosen_model="flux1-dev.safetensors",
        object_info={},
    )
    assert knobs_exp["steps"] == 24
    assert knobs_exp["cfg_scale"] == 5.5
    assert knobs_exp["comfy_sampler"] == "dpmpp_2m"
    assert knobs_exp["comfy_scheduler"] == "karras"
    assert g_exp["6"]["inputs"]["steps"] == 24
    assert g_exp["6"]["inputs"]["cfg"] == 5.5

    # 3. force_raw_knobs bypasses registry defaults and keeps negative prompt
    g_raw, _ = build_comfyui_workflow(
        req=_make_render_req(
            tmp_path,
            model="flux1-dev.safetensors",
            force_raw_knobs=True,
        ),
        engine=eng,
        chosen_model="flux1-dev.safetensors",
        object_info={},
    )
    assert g_raw["3"]["inputs"]["text"] == "bad anatomy, blurry"
    assert g_raw["6"]["inputs"]["steps"] == 24


def test_comfyui_probe_auth_subpath_list_and_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv = _MockComfyServer(prefix="/proxy/comfy", required_token="secret-comfy-token").start()
    try:
        monkeypatch.setenv("TEST_COMFY_TOKEN", "secret-comfy-token")
        adapter = ComfyUIAdapter()
        eng = _make_engine(
            f"{srv.base_url}/",
            api_key_env="TEST_COMFY_TOKEN",
            guard_policy=GuardPolicy(headroom_url=None, require_human_approval=True),
        )
        probe_res = adapter.probe(eng)
        assert probe_res.online is True
        assert probe_res.status == "online"
        assert probe_res.url == srv.base_url
        assert "flux1-dev.safetensors" in probe_res.models
        assert "flux1-dev-Q4_K_S.gguf" in probe_res.models
        assert probe_res.inventory["flags"]["has_gguf"] is True
        assert probe_res.inventory["flags"]["has_ipadapter"] is True
        assert probe_res.inventory["flags"]["has_qwen_edit"] is True
        assert probe_res.details["vram_total_gb"] == 16.0
        # Guard policy evaluation is owned by EngineRegistry.probe (single authority)
        assert probe_res.headroom is None

        reg = EngineRegistry(approval_state_path=tmp_path / "approvals.json")
        reg.register_image_adapter("comfyui", adapter)
        reg_probe = reg.probe(eng)
        assert reg_probe.status == "degraded"
        assert reg_probe.headroom is not None and reg_probe.headroom.eligible is False

        # Test secret_env fallback & list_engine_models integration
        monkeypatch.setenv("TEST_COMFY_SECRET_FALLBACK", "secret-comfy-token")
        eng_clean = _make_engine(srv.base_url, secret_env="TEST_COMFY_SECRET_FALLBACK")

        listed = list_engine_models(eng_clean, registry=reg, genre="bw_noir_manga")
        assert listed["ok"] is True
        assert listed["installed_count"] >= 4
        # Illustrious model ranked top for bw_noir_manga
        assert listed["models"][0]["file"] == "illustrious_xl_v1.safetensors"
        assert listed["models"][0]["prompt_syntax"] == "booru_tags"

        # Unload via model_manager -> POST /proxy/comfy/free
        from panelpress.config import ConfigManager
        from panelpress.models import EngineModelUnloadRequest
        from panelpress.sse import SSEBus

        cfg_mgr = ConfigManager(
            config_path=tmp_path / "studio.yaml",
            local_config_path=tmp_path / "studio.local.yaml",
        )
        cfg_mgr.upsert_engine(eng_clean)

        unload_res = unload_engine_model(
            eng_clean,
            EngineModelUnloadRequest(clear_default=False),
            config_manager=cfg_mgr,
            registry=reg,
            sse_bus=SSEBus(),
        )
        assert unload_res["unload_mode"] == "comfyui_freed"
        assert srv.free_calls == [{"unload_models": True, "free_memory": True}]
    finally:
        srv.stop()


def test_comfyui_render_ws_streaming_preview_fallback_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv = _MockComfyServer(prefix="/proxy/comfy", required_token="tok-ws").start()
    try:
        monkeypatch.setenv("COMFY_WS_TOK", "tok-ws")
        adapter = ComfyUIAdapter()
        eng = _make_engine(srv.base_url, api_key_env="COMFY_WS_TOK")
        ref_path = tmp_path / "char_ref.png"
        ref_path.write_bytes(_make_png_bytes(128, 128, (200, 50, 50)))

        events: list[tuple[str, dict[str, Any]]] = []
        req = _make_render_req(
            tmp_path,
            model="qwen-image-edit-2511.safetensors",
            ref_images=[ref_path],
        )
        res = adapter.render_panel(eng, req, emit_event=lambda et, p: events.append((et, p)))
        assert res.image_path.is_file()
        assert (res.width, res.height) == (512, 512)
        assert res.is_inpaint is False
        assert srv.uploaded_files  # ref image uploaded via /upload/image
        assert any(
            h.get("authorization") == "Bearer tok-ws" for h in srv.ws_headers_seen
        )
        assert any(path.endswith("/history/pid_1") for _, path in srv.requests)
        assert any(path.endswith("/view") for _, path in srv.requests)

        signposts = [p for et, p in events if et == "render.signpost"]
        previews = [p for et, p in events if et == "render.preview"]
        assert any(s["stage"] == "generating" and s["pct"] == 5 for s in signposts)
        assert any(s["stage"] == "sampling" for s in signposts)
        assert any(s["stage"] == "image_decoded" and s["pct"] == 100 for s in signposts)
        assert len(previews) >= 1
        for prev in previews:
            decoded = base64.b64decode(prev["preview_b64_jpeg"])
            assert decoded.startswith(b"\xff\xd8")

        # WS-drop fallback: WS closes after execution_start -> /history/{pid} recovers result
        srv.ws_mode = "drop_after_start"
        req_drop = _make_render_req(tmp_path, model="sd_xl_base_1.0.safetensors")
        req_drop = req_drop.model_copy(update={"job_id": "job_drop", "out_path": tmp_path / "drop.png"})
        res_drop = adapter.render_panel(eng, req_drop)
        assert res_drop.image_path.is_file()

        # WS execution_error raises RuntimeError with node_type & exception_message
        srv.ws_mode = "execution_error"
        req_err = req_drop.model_copy(update={"job_id": "job_err", "out_path": tmp_path / "err.png"})
        with pytest.raises(RuntimeError, match="KSampler.*CUDA OOM"):
            adapter.render_panel(eng, req_err)

        # HTTP 400 node_errors parsed clearly
        srv.ws_mode = "normal"
        srv.prompt_error = {
            "error": {"message": "Invalid prompt"},
            "node_errors": {"1": {"errors": [{"message": "Missing ckpt"}]}},
        }
        req_400 = req_drop.model_copy(update={"job_id": "job_400", "out_path": tmp_path / "400.png"})
        with pytest.raises(RuntimeError, match="node_errors.*Missing ckpt"):
            adapter.render_panel(eng, req_400)
    finally:
        srv.stop()


def test_comfyui_inpaint_masked_polarity_and_unmasked_img2img(tmp_path: Path) -> None:
    srv = _MockComfyServer().start()
    try:
        adapter = ComfyUIAdapter()
        eng = _make_engine(srv.base_url)
        init_path = tmp_path / "init.png"
        init_path.write_bytes(_make_png_bytes(512, 512, (20, 30, 40)))

        # RGBA mask: transparent everywhere except central 64x64 patch (alpha=255)
        mask_rgba = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
        arr = np.zeros((512, 512, 4), dtype=np.uint8)
        arr[100:180, 100:180, :] = [0, 0, 0, 255]
        mask_rgba = Image.fromarray(arr, mode="RGBA")
        mask_path = tmp_path / "mask.png"
        mask_rgba.save(mask_path, format="PNG")
        mask_rgba.close()

        req_masked = AdapterInpaintRequest(
            job_id="job_inp_1",
            project_slug="proj-test",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_inp_1",
            out_path=tmp_path / "inp_masked.png",
            width=512,
            height=512,
            chunks=("face", "", "", ""),
            prompt="fix eyes",
            init_image_path=init_path,
            mask_path=mask_path,
            strength=0.45,
            is_masked=True,
        )
        res_m = adapter.inpaint_panel(eng, req_masked)
        assert res_m.is_inpaint is True
        assert res_m.image_path.is_file()

        # Verify uploaded mask PNG was normalized to RGB with R==255 inside active area & R==0 outside
        up_mask_bytes = srv.uploaded_files["pp_mask_ren_inp_1.png"]
        with Image.open(io.BytesIO(up_mask_bytes)) as up_im:
            assert up_im.mode == "RGB"
            up_arr = np.asarray(up_im)
            assert up_arr[120, 120, 0] == 255
            assert up_arr[10, 10, 0] == 0

        submitted_m = srv.submitted_prompts[-1]["prompt"]
        classes_m = {n["class_type"] for n in submitted_m.values()}
        assert "ImageToMask" in classes_m
        assert "VAEEncodeForInpaint" in classes_m

        # Unmasked full-image img2img rewires cleanly to VAEEncode without mask nodes
        req_unmasked = AdapterInpaintRequest(
            job_id="job_inp_2",
            project_slug="proj-test",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_inp_2",
            out_path=tmp_path / "inp_unmasked.png",
            width=512,
            height=512,
            chunks=("scene", "", "", ""),
            prompt="relight scene",
            init_image_path=init_path,
            mask_path=None,
            strength=0.35,
            is_masked=False,
        )
        res_u = adapter.inpaint_panel(eng, req_unmasked)
        assert res_u.is_inpaint is True
        submitted_u = srv.submitted_prompts[-1]["prompt"]
        classes_u = {n["class_type"] for n in submitted_u.values()}
        assert "VAEEncode" in classes_u
        assert "VAEEncodeForInpaint" not in classes_u
        assert "ImageToMask" not in classes_u
    finally:
        srv.stop()


def test_comfyui_directive5_fail_fast_mask_validation_and_http_422(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv = _MockComfyServer().start()
    try:
        adapter = ComfyUIAdapter()
        eng = _make_engine(srv.base_url)
        init_path = tmp_path / "init.png"
        init_path.write_bytes(_make_png_bytes(512, 512))

        small_mask = tmp_path / "small.png"
        small_mask.write_bytes(_make_png_bytes(32, 32, (255, 255, 255)))

        unaligned_mask = tmp_path / "unaligned.png"
        unaligned_mask.write_bytes(_make_png_bytes(100, 100, (255, 255, 255)))

        sparse_arr = np.zeros((512, 512), dtype=np.uint8)
        sparse_arr[0:5, 0:5] = 255  # 25 active pixels (< 100)
        sparse_mask = tmp_path / "sparse.png"
        Image.fromarray(sparse_arr, mode="L").save(sparse_mask, format="PNG")

        for bad_kwargs in (
            {"mask_path": None},
            {"mask_path": small_mask},
            {"mask_path": unaligned_mask, "auto_align": False},
            {"mask_path": sparse_mask},
        ):
            req = AdapterInpaintRequest(
                job_id="job_bad",
                project_slug="proj-test",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="ren_bad",
                out_path=tmp_path / "bad.png",
                width=512,
                height=512,
                chunks=("hero", "", "", ""),
                prompt="fix",
                init_image_path=init_path,
                is_masked=True,
                **bad_kwargs,
            )
            with pytest.raises((MaskValidationError, ValueError)):
                adapter.inpaint_panel(eng, req)

        # Zero ComfyUI HTTP/WS requests touched
        assert srv.requests == []

        # auto_align=True accepts 100x100 valid mask
        req_aligned = AdapterInpaintRequest(
            job_id="job_aligned",
            project_slug="proj-test",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_aligned",
            out_path=tmp_path / "aligned.png",
            width=512,
            height=512,
            chunks=("hero", "", "", ""),
            prompt="fix",
            init_image_path=init_path,
            mask_path=unaligned_mask,
            is_masked=True,
            auto_align=True,
        )
        res_al = adapter.inpaint_panel(eng, req_aligned)
        assert res_al.is_inpaint is True

        # End-to-end FastAPI /inpaint route returns HTTP 422 before ProtectedNodeGate or ComfyUI
        srv.requests.clear()
        app = create_app(
            config_path=tmp_path / "studio.yaml",
            local_config_path=tmp_path / "studio.local.yaml",
            projects_dir=tmp_path / "projects",
        )
        client = TestClient(app)
        app.state.config_manager.upsert_engine(
            _make_engine(
                srv.base_url,
                engine_id="comfy-guarded",
                guard_policy=GuardPolicy(headroom_url="http://127.0.0.1:9999/status", require_human_approval=True),
            )
        )
        ps = app.state.project_store
        pdir = ps.project_dir("d5-proj")
        (pdir / "panels").mkdir(parents=True, exist_ok=True)
        (pdir / "panels" / "p1_s1_init.png").write_bytes(_make_png_bytes(512, 512))
        (pdir / "panels" / "bad_mask.png").write_bytes(_make_png_bytes(32, 32, (255, 255, 255)))
        proj = ProjectState(
            slug="d5-proj",
            title="D5 Project",
            default_image_engine_id="comfy-guarded",
            pages=[
                {
                    "page_number": 1,
                    "template_id": "turning_point_4panel",
                    "slots": {
                        "s1": {
                            "slot_id": "s1",
                            "panel_id": "p1_s1",
                            "chunks": ["hero", "", "", ""],
                            "active_render_id": "ren_init",
                            "renders": [
                                {
                                    "render_id": "ren_init",
                                    "image_path": "panels/p1_s1_init.png",
                                    "width": 512,
                                    "height": 512,
                                    "seed": 1,
                                    "engine_id": "comfy-guarded",
                                }
                            ],
                        },
                        "s2": {"slot_id": "s2", "panel_id": "p1_s2"},
                        "s3": {"slot_id": "s3", "panel_id": "p1_s3"},
                        "s4": {"slot_id": "s4", "panel_id": "p1_s4"},
                    },
                }
            ],
        )
        ps.save_project(proj)

        gate_calls = 0
        orig_eval = app.state.engine_registry.approval_gate.evaluate_node_eligibility

        def _spy_eval(*args: Any, **kwargs: Any) -> Any:
            nonlocal gate_calls
            gate_calls += 1
            return orig_eval(*args, **kwargs)

        monkeypatch.setattr(
            app.state.engine_registry.approval_gate,
            "evaluate_node_eligibility",
            _spy_eval,
        )

        resp = client.post(
            "/api/projects/d5-proj/slots/s1/inpaint",
            json={"page_number": 1, "mask_path": "panels/bad_mask.png", "prompt": "fix"},
        )
        assert resp.status_code == 422
        assert gate_calls == 0
        assert srv.requests == []
    finally:
        srv.stop()


def test_comfyui_cancellation_under_50ms_and_approval_revocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv = _MockComfyServer(ws_mode="hang").start()
    try:
        adapter = ComfyUIAdapter()
        eng = _make_engine(srv.base_url, engine_id="comfy-cancel")

        # 1. Direct adapter.cancel() unblocks WS render in < 50ms and sends /interrupt
        err_holder: list[BaseException] = []
        done_ev = threading.Event()

        def _worker() -> None:
            try:
                adapter.render_panel(
                    eng,
                    _make_render_req(tmp_path, model="sd_xl_base_1.0.safetensors"),
                )
            except BaseException as exc:
                err_holder.append(exc)
            finally:
                done_ev.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        deadline = time.monotonic() + 3.0
        while not srv.submitted_prompts and time.monotonic() < deadline:
            time.sleep(0.01)
        assert srv.submitted_prompts

        t_cancel0 = time.monotonic()
        cancelled_count = adapter.cancel("comfy-cancel", "job_test_1")
        cancel_elapsed = time.monotonic() - t_cancel0
        assert cancelled_count == 1
        assert cancel_elapsed < 0.05
        assert done_ev.wait(timeout=0.5)
        assert err_holder and "cancelled" in str(err_holder[0]).lower()
        assert len(srv.interrupt_calls) >= 1

        # 2. DELETE /api/engines/{id}/approval revokes and cancels active ComfyUI render < 50ms
        srv.submitted_prompts.clear()
        srv.interrupt_calls.clear()

        app = create_app(
            config_path=tmp_path / "studio.yaml",
            local_config_path=tmp_path / "studio.local.yaml",
            projects_dir=tmp_path / "projects",
        )
        client = TestClient(app)
        app.state.engine_registry.register_image_adapter("comfyui", adapter)

        guarded_eng = _make_engine(
            srv.base_url,
            engine_id="comfy-guarded",
            guard_policy=GuardPolicy(headroom_url="http://127.0.0.1:9999/status", require_human_approval=True),
        )
        app.state.config_manager.upsert_engine(guarded_eng)
        monkeypatch.setattr(
            "panelpress.approval_gate.probe_node_headroom",
            lambda *a, **kw: {
                "reachable": True,
                "power_source": "ac",
                "lid_closed": False,
                "memory_available_gb": 32.0,
                "lmstudio_loaded_models": [],
            },
        )
        app.state.engine_registry.approval_gate.grant_approval(
            guarded_eng, scope="window", duration_minutes=30, granted_by="human"
        )

        err_holder2: list[BaseException] = []
        done_ev2 = threading.Event()

        def _worker2() -> None:
            try:
                adapter.render_panel(
                    guarded_eng,
                    _make_render_req(tmp_path, model="sd_xl_base_1.0.safetensors").model_copy(
                        update={"job_id": "job_revoke_1", "out_path": tmp_path / "out2.png"}
                    ),
                )
            except BaseException as exc:
                err_holder2.append(exc)
            finally:
                done_ev2.set()

        t2 = threading.Thread(target=_worker2, daemon=True)
        t2.start()
        deadline2 = time.monotonic() + 3.0
        while not srv.submitted_prompts and time.monotonic() < deadline2:
            time.sleep(0.01)
        assert srv.submitted_prompts

        t_rev0 = time.monotonic()
        del_resp = client.delete("/api/engines/comfy-guarded/approval?reason=emergency_stop")
        rev_elapsed = time.monotonic() - t_rev0
        assert del_resp.status_code == 200
        assert del_resp.json()["approval"]["cancelled_streams"] == 1
        assert rev_elapsed < 0.25
        assert done_ev2.wait(timeout=0.5)
        assert err_holder2 and "cancelled" in str(err_holder2[0]).lower()
        assert len(srv.interrupt_calls) >= 1
    finally:
        srv.stop()


def test_comfyui_inpaint_clip_skip_flux_guidance_negative_seed_and_job_key_isolation(
    tmp_path: Path,
) -> None:
    eng = _make_engine("http://127.0.0.1:8188")
    init_path = tmp_path / "init.png"
    init_path.write_bytes(_make_png_bytes(512, 512))
    mask_path = tmp_path / "mask.png"
    mask_path.write_bytes(_make_png_bytes(512, 512, (255, 255, 255)))

    full_info = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["illustrious_xl_v1.safetensors", "flux1-dev.safetensors"]]}}},
        "CLIPTextEncode": {"input": {"required": {}}},
        "CLIPSetLastLayer": {"input": {"required": {}}},
        "FluxGuidance": {"input": {"required": {}}},
        "KSampler": {"input": {"required": {"sampler_name": [["euler", "dpmpp_2m"]]}}},
    }

    # 1. Illustrious inpaint dynamically inserts CLIPSetLastLayer(-2) and rewires CLIPTextEncode
    req_il = AdapterInpaintRequest(
        job_id="job_il",
        project_slug="proj-test",
        page_number=1,
        slot_id="s1",
        panel_id="p1_s1",
        render_id="ren_il",
        out_path=tmp_path / "out_il.png",
        width=512,
        height=512,
        chunks=("hero", "", "", ""),
        prompt="fix face",
        model="illustrious_xl_v1.safetensors",
        seed=-1,
        init_image_path=init_path,
        mask_path=mask_path,
        is_masked=True,
    )
    g_il, knobs_il = build_comfyui_workflow(
        req=req_il,
        engine=eng,
        chosen_model="illustrious_xl_v1.safetensors",
        object_info=full_info,
        uploaded_init="init.png",
        uploaded_mask="mask.png",
    )
    cl_nodes = [nid for nid, n in g_il.items() if n["class_type"] == "CLIPSetLastLayer"]
    assert len(cl_nodes) == 1
    cl_id = cl_nodes[0]
    assert g_il[cl_id]["inputs"]["stop_at_clip_layer"] == -2
    assert g_il["2"]["inputs"]["clip"] == [cl_id, 0]
    assert g_il["3"]["inputs"]["clip"] == [cl_id, 0]
    assert not any(n["class_type"] == "FluxGuidance" for n in g_il.values())
    # Negative seed converted to valid non-negative integer
    assert 0 <= knobs_il["seed"] < 2**32
    assert g_il["8"]["inputs"]["seed"] == knobs_il["seed"]

    # 2. FLUX.1 inpaint dynamically inserts FluxGuidance(3.5) before KSampler
    req_flux = req_il.model_copy(update={"model": "flux1-dev.safetensors", "seed": -42})
    g_flux, knobs_flux = build_comfyui_workflow(
        req=req_flux,
        engine=eng,
        chosen_model="flux1-dev.safetensors",
        object_info=full_info,
        uploaded_init="init.png",
        uploaded_mask="mask.png",
    )
    fg_nodes = [nid for nid, n in g_flux.items() if n["class_type"] == "FluxGuidance"]
    assert len(fg_nodes) == 1
    fg_id = fg_nodes[0]
    assert g_flux[fg_id]["inputs"]["guidance"] == 3.5
    assert g_flux["8"]["inputs"]["positive"] == [fg_id, 0]
    assert not any(n["class_type"] == "CLIPSetLastLayer" for n in g_flux.values())
    assert 0 <= knobs_flux["seed"] < 2**32
    assert g_flux["8"]["inputs"]["seed"] == knobs_flux["seed"]

    # 3. Concurrent jobs on two engines with identical job_id do not collide on cancel()
    srv1 = _MockComfyServer(ws_mode="hang").start()
    srv2 = _MockComfyServer(ws_mode="hang").start()
    try:
        adapter = ComfyUIAdapter()
        eng1 = _make_engine(srv1.base_url, engine_id="comfy-a")
        eng2 = _make_engine(srv2.base_url, engine_id="comfy-b")
        err1: list[BaseException] = []
        err2: list[BaseException] = []
        done1 = threading.Event()
        done2 = threading.Event()

        def _run(engine: EngineConfig, out_name: str, errs: list[BaseException], ev: threading.Event) -> None:
            try:
                adapter.render_panel(
                    engine,
                    _make_render_req(tmp_path, model="sd_xl_base_1.0.safetensors").model_copy(
                        update={"job_id": "shared_job_id", "out_path": tmp_path / out_name}
                    ),
                )
            except BaseException as exc:
                errs.append(exc)
            finally:
                ev.set()

        t1 = threading.Thread(target=_run, args=(eng1, "o1.png", err1, done1), daemon=True)
        t2 = threading.Thread(target=_run, args=(eng2, "o2.png", err2, done2), daemon=True)
        t1.start()
        t2.start()

        dl = time.monotonic() + 3.0
        while (not srv1.submitted_prompts or not srv2.submitted_prompts) and time.monotonic() < dl:
            time.sleep(0.01)
        assert srv1.submitted_prompts and srv2.submitted_prompts

        assert adapter.cancel("comfy-a", "shared_job_id") == 1
        assert done1.wait(timeout=0.5)
        assert err1 and "cancelled" in str(err1[0]).lower()
        assert not done2.is_set()

        assert adapter.cancel("comfy-b", "shared_job_id") == 1
        assert done2.wait(timeout=0.5)
        assert err2 and "cancelled" in str(err2[0]).lower()
    finally:
        srv1.stop()
        srv2.stop()
