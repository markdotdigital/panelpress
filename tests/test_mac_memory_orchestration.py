"""Tests for Apple Silicon unified-memory Art/Brain handoff orchestration."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

import panelpress.mac_memory as mac_memory
from panelpress.adapters.base import AdapterRenderResult, EngineProbeResult
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.config import ConfigManager
from panelpress.model_manager import unload_engine_model
from panelpress.models import EngineConfig, EngineModelUnloadRequest
from panelpress.sse import SSEBus


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def test_unified_memory_unloads_lmstudio_ollama_and_local_caches(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(mac_memory, "is_apple_silicon", lambda: True)

    lm_unloads: list[dict[str, Any]] = []
    ollama_unloads: list[dict[str, Any]] = []
    remote_calls: list[str] = []

    class _LmHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/v1/models") or self.path.startswith("/v1/models"):
                payload = {
                    "data": [
                        {
                            "id": "qwen3.6-27b",
                            "type": "vlm",
                            "state": "loaded",
                            "loaded_instances": [{"id": "inst-qwen-27b"}],
                            "capabilities": {"vision": True},
                        },
                        {
                            "id": "text-embedding-nomic-embed-text-v1.5",
                            "type": "embedding",
                            "state": "loaded",
                            "loaded_instances": [{"id": "inst-embed"}],
                        },
                    ]
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if self.path == "/api/v1/models/unload":
                lm_unloads.append(data)
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    class _OllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/ps":
                body = json.dumps({"models": [{"name": "qwen2.5vl:7b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if self.path == "/api/generate":
                ollama_unloads.append(data)
                body = json.dumps({"done": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    lm_srv, lm_url = _start_mock_server(_LmHandler)
    ol_srv, ol_url = _start_mock_server(_OllamaHandler)
    try:
        cfg_path = tmp_path / "studio.yaml"
        cfg_path.write_text("server:\n  host: 127.0.0.1\n  port: 8090\nengines: []\n", encoding="utf-8")
        cm = ConfigManager(cfg_path, local_config_path=tmp_path / "studio.local.yaml")

        dt_eng = EngineConfig(
            id="mac-dt",
            name="Mac Draw Things",
            role="image",
            adapter="draw_things_grpc",
            endpoint="127.0.0.1:7859",
            enabled=True,
        )
        cm.upsert_engine(dt_eng)
        cm.upsert_engine(
            EngineConfig(
                id="local-lmstudio",
                name="LM Studio",
                role="writer",
                adapter="lm_studio",
                endpoint=lm_url,
                enabled=True,
            )
        )
        cm.upsert_engine(
            EngineConfig(
                id="local-ollama",
                name="Ollama",
                role="writer",
                adapter="ollama",
                endpoint=ol_url,
                enabled=True,
            )
        )
        cm.upsert_engine(
            EngineConfig(
                id="remote-ollama",
                name="Remote Ollama",
                role="writer",
                adapter="ollama",
                endpoint="http://remote-gpu.example:11434",
                enabled=True,
            )
        )
        cm.upsert_engine(
            EngineConfig(
                id="mac-mlx",
                name="Mac MLX",
                role="writer",
                adapter="mlx_local",
                endpoint="local://mlx",
                enabled=True,
            )
        )
        cm.upsert_engine(
            EngineConfig(
                id="qwen3-tts-local",
                name="Qwen3 TTS",
                role="tts",
                adapter="qwen3_tts",
                endpoint="local://qwen3-tts",
                enabled=True,
            )
        )

        reg = EngineRegistry(approval_state_path=tmp_path / "approvals.json")
        mlx_adp = reg.get_writer_adapter("mlx_local")
        tts_adp = reg.get_tts_adapter("qwen3_tts")
        assert mlx_adp is not None and tts_adp is not None
        mlx_adp._lm_cache["cached-lm"] = ("m", "t")
        tts_adp._model_cache["cached-tts"] = "tts-obj"

        clear_headroom_calls = {"count": 0}
        orig_clear = mac_memory.clear_headroom_cache

        def _spy_clear(url=None):
            clear_headroom_calls["count"] += 1
            orig_clear(url)

        monkeypatch.setattr(mac_memory, "clear_headroom_cache", _spy_clear)

        orig_urlopen = mac_memory.urllib.request.urlopen

        def _guard_urlopen(req, *a, **kw):
            u = req.full_url if hasattr(req, "full_url") else str(req)
            if "remote-gpu.example" in u:
                remote_calls.append(u)
                raise AssertionError(f"Remote peer must never be contacted: {u}")
            return orig_urlopen(req, *a, **kw)

        monkeypatch.setattr(mac_memory.urllib.request, "urlopen", _guard_urlopen)

        bus = SSEBus()
        res = mac_memory.prepare_unified_memory_for_image_render(
            cm,
            reg,
            dt_eng,
            sse_bus=bus,
            slug="handoff-demo",
            settle_sec=0.0,
        )

        assert res["coordinated"] is True
        assert res["reason"] == "evicted_peers"
        assert set(res["unloaded_engines"]) == {
            "local-lmstudio",
            "local-ollama",
            "mac-mlx",
            "qwen3-tts-local",
        }
        assert lm_unloads == [{"instance_id": "inst-qwen-27b"}]
        assert ollama_unloads == [{"model": "qwen2.5vl:7b", "keep_alive": 0}]
        assert len(mlx_adp._lm_cache) == 0
        assert len(tts_adp._model_cache) == 0
        assert clear_headroom_calls["count"] >= 1
        assert remote_calls == []

        events = bus.channel("handoff-demo").buffered_events()
        assert any(ev.event == "engine.memory_handoff" for ev in events)

        # Manual unload_engine_model also clears mlx_local and qwen3_tts caches cleanly
        mlx_adp._vlm_cache["vlm"] = ("vm", "vp")
        tts_adp._model_cache["tts2"] = "obj2"
        u_mlx = unload_engine_model(
            cm.get_engine("mac-mlx"),  # type: ignore[arg-type]
            EngineModelUnloadRequest(),
            config_manager=cm,
            registry=reg,
            sse_bus=bus,
        )
        u_tts = unload_engine_model(
            cm.get_engine("qwen3-tts-local"),  # type: ignore[arg-type]
            EngineModelUnloadRequest(),
            config_manager=cm,
            registry=reg,
            sse_bus=bus,
        )
        assert u_mlx["unload_mode"] == "mlx_cache_cleared"
        assert u_tts["unload_mode"] == "qwen3_tts_cache_cleared"
        assert len(mlx_adp._vlm_cache) == 0
        assert len(tts_adp._model_cache) == 0
    finally:
        lm_srv.shutdown()
        lm_srv.server_close()
        ol_srv.shutdown()
        ol_srv.server_close()


def test_opt_out_and_directive5_fail_fast_before_memory_handoff(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(mac_memory, "is_apple_silicon", lambda: True)

    opt_out_dt = EngineConfig(
        id="dt-optout",
        name="DT Opt Out",
        role="image",
        adapter="draw_things_grpc",
        endpoint="127.0.0.1:7859",
        extra={"coordinate_local_llm_unload": False},
    )
    assert mac_memory.should_coordinate_unified_memory(opt_out_dt) is False
    assert mac_memory.is_same_local_host("127.0.0.1:7859", "http://localhost:1234") is True
    assert mac_memory.is_same_local_host("127.0.0.1:7859", "http://198.51.100.10:1234") is False

    # Directive 5: bad inpaint mask MUST fail with 422 BEFORE prepare_unified_memory_for_image_render
    handoff_calls = {"count": 0}
    import panelpress.render_service as rs_mod

    orig_prepare = rs_mod.prepare_unified_memory_for_image_render

    def _spy_prepare(*a, **kw):
        handoff_calls["count"] += 1
        return orig_prepare(*a, **kw)

    monkeypatch.setattr(rs_mod, "prepare_unified_memory_for_image_render", _spy_prepare)

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        """
server:
  host: 127.0.0.1
  port: 8090
engines:
  - id: blueprint-local
    name: Blueprint
    role: image
    adapter: blueprint
    enabled: true
  - id: mac-dt
    name: Mac DT
    role: image
    adapter: draw_things_grpc
    endpoint: 127.0.0.1:7859
    enabled: true
""",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )

    class _StubDt:
        adapter_type = "draw_things_grpc"

        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id, adapter=eng.adapter, status="online", online=True
            )

        def render_panel(self, eng: EngineConfig, req: Any, emit_event: Any = None) -> AdapterRenderResult:
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (512, 512), (40, 50, 60)).save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=512,
                height=512,
                seed=req.seed,
                engine_id=eng.id,
                model="flux_3_klein_q8p.ckpt",
            )

    app.state.engine_registry.register_image_adapter("draw_things_grpc", _StubDt())
    client = TestClient(app)
    client.post(
        "/api/projects",
        json={"slug": "d5-handoff", "title": "D5 Handoff", "default_image_engine_id": "mac-dt"},
    )
    store = app.state.project_store
    with store.get_lock("d5-handoff"):
        proj = store.get_project("d5-handoff")
        proj.pages[0].slots["s1"].chunks = ["Hero stands in alley", "noir ink", "tense", "wide shot"]
        store.save_project(proj)

    r_ren = client.post("/api/projects/d5-handoff/slots/s1/render", json={})
    assert r_ren.status_code == 200
    assert handoff_calls["count"] == 1

    # Now send an empty mask -> must return 422 and NOT trigger unified-memory handoff again
    empty_mask = tmp_path / "empty.png"
    Image.new("L", (512, 512), 0).save(empty_mask)
    import base64

    b64_empty = base64.b64encode(empty_mask.read_bytes()).decode("ascii")
    r_inp = client.post(
        "/api/projects/d5-handoff/slots/s1/inpaint",
        json={
            "mask_b64": f"data:image/png;base64,{b64_empty}",
            "prompt": "fix hand",
            "is_masked": True,
        },
    )
    assert r_inp.status_code == 422
    assert handoff_calls["count"] == 1


def test_lmstudio_default_16384_context_and_auto_expand_retry(monkeypatch) -> None:
    """LM Studio defaults to 16384 ctx (avoiding 9.5k Showrunner prompt overflow) and auto-reloads on 400 exceed_context_size_error."""
    from panelpress.adapters.writer import LMStudioAdapter, _get_lmstudio_context_length

    monkeypatch.delenv("LMSTUDIO_CONTEXT_LENGTH", raising=False)
    assert _get_lmstudio_context_length() == 16384

    load_calls: list[int] = []
    chat_attempts: list[dict[str, Any]] = []
    loaded_state = {"ctx": 8192}

    class _ExpandHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/v1/models") or self.path.startswith("/v1/models"):
                payload = {
                    "data": [
                        {
                            "id": "qwen3.6-35b",
                            "type": "llm",
                            "state": "loaded",
                            "loaded_instances": [{"id": "inst-1"}],
                        }
                    ]
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/api/v1/models/unload":
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/v1/models/load":
                ctx = int(data.get("context_length") or 8192)
                loaded_state["ctx"] = ctx
                load_calls.append(ctx)
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/chat/completions":
                chat_attempts.append(data)
                if loaded_state["ctx"] < 9600:
                    err_body = json.dumps(
                        {
                            "error": 'Engine protocol predict request returned 400: {"error":{"code":400,"message":"request (9596 tokens) exceeds the available context size (8192 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":9596,"n_ctx":8192}}'
                        }
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return
                ok_body = json.dumps(
                    {
                        "model": "qwen3.6-35b",
                        "choices": [{"message": {"content": "Expanded context ok"}}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(ok_body)))
                self.end_headers()
                self.wfile.write(ok_body)
                return
            self.send_response(404)
            self.end_headers()

    srv, url = _start_mock_server(_ExpandHandler)
    try:
        adp = LMStudioAdapter()
        eng = EngineConfig(
            id="local-lmstudio",
            name="LM Studio",
            role="writer",
            adapter="lm_studio",
            endpoint=url,
            default_model="qwen3.6-35b",
            extra={"tailscale_discover": False},
        )
        res = adp.chat(eng, [{"role": "user", "content": "Run Showrunner"}])
        assert res["content"] == "Expanded context ok"
        assert len(chat_attempts) == 2
        assert load_calls and load_calls[0] >= 16384
    finally:
        srv.shutdown()
        srv.server_close()

