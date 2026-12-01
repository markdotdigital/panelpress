"""Tests for Draw Things & writer engine model lifecycle (browse/load/unload/download) and node_agent."""

from __future__ import annotations

import hashlib
import http.server
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from panelpress import model_manager
from panelpress.adapters.base import EngineProbeResult
from panelpress.app import create_app
from panelpress.models import EngineConfig
from panelpress.node_agent import create_node_agent_app


def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, engines_yaml: list[dict[str, Any]] | None = None) -> TestClient:
    monkeypatch.setenv("PANELPRESS_DISABLE_REMOTE_CATALOG", "1")
    base_cfg = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"

    import yaml

    base_data = {
        "server": {"host": "127.0.0.1", "port": 8090, "projects_dir": str(projects_dir)},
        "engines": engines_yaml
        or [
            {
                "id": "blueprint-local",
                "name": "Blueprint Local",
                "role": "image",
                "adapter": "blueprint",
                "enabled": True,
            },
            {
                "id": "dt-workstation",
                "name": "Workstation Draw Things",
                "role": "image",
                "adapter": "draw_things_grpc",
                "endpoint": "workstation.local:7859",
                "default_model": "nova_anime_xl_il_v6_q8p.ckpt",
                "enabled": True,
            },
        ],
    }
    base_cfg.write_text(yaml.safe_dump(base_data), encoding="utf-8")
    local_cfg.write_text("{}", encoding="utf-8")
    app = create_app(
        config_path=base_cfg,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    return TestClient(app)


def test_browse_models_merges_installed_and_catalog_filters_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    reg = client.app.state.engine_registry
    with reg._lock:
        reg._probe_cache["dt-workstation"] = EngineProbeResult(
            engine_id="dt-workstation",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            protocol="grpc",
            active_model="nova_anime_xl_il_v6_q8p.ckpt",
            models=["nova_anime_xl_il_v6_q8p.ckpt", "custom_comic_v2.ckpt"],
            inventory={
                "models": [
                    {"file": "nova_anime_xl_il_v6_q8p.ckpt", "name": "Nova Anime XL", "version": "sdxl_base_v0.9"},
                    {"file": "wan_2.1_i2v_720p.ckpt", "name": "Wan Video", "version": "wan_v2.1_14b"},
                ],
                "files": ["nova_anime_xl_il_v6_q8p.ckpt", "custom_comic_v2.ckpt"],
            },
        )

    res = client.get("/api/engines/dt-workstation/models")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["active_model"] == "nova_anime_xl_il_v6_q8p.ckpt"
    files = {m["file"]: m for m in body["models"]}

    assert "nova_anime_xl_il_v6_q8p.ckpt" in files
    assert files["nova_anime_xl_il_v6_q8p.ckpt"]["installed"] is True
    assert files["nova_anime_xl_il_v6_q8p.ckpt"]["loaded"] is True
    assert files["nova_anime_xl_il_v6_q8p.ckpt"]["source"] == "both"
    assert files["nova_anime_xl_il_v6_q8p.ckpt"]["family"] == "sdxl"

    assert "custom_comic_v2.ckpt" in files
    assert files["custom_comic_v2.ckpt"]["installed"] is True
    assert files["custom_comic_v2.ckpt"]["source"] == "installed"

    assert "flux_1_dev_q8p.ckpt" in files
    assert files["flux_1_dev_q8p.ckpt"]["installed"] is False
    assert files["flux_1_dev_q8p.ckpt"]["source"] == "catalog"

    assert "wan_2.1_i2v_720p.ckpt" not in files

    res_vid = client.get("/api/engines/dt-workstation/models?include_video=true")
    assert res_vid.status_code == 200
    assert any(m["file"] == "wan_2.1_i2v_720p.ckpt" for m in res_vid.json()["models"])


def test_load_model_validation_prewarm_and_protected_node_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines_yaml = [
        {
            "id": "blueprint-local",
            "name": "Blueprint Local",
            "role": "image",
            "adapter": "blueprint",
            "enabled": True,
        },
        {
            "id": "dt-protected",
            "name": "Protected Laptop",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "laptop.local:7859",
            "guard_policy": {
                "headroom_url": "http://127.0.0.1:9999/headroom",
                "require_human_approval": True,
                "min_free_gb": 6.0,
                "safety_margin_gb": 6.0,
            },
            "enabled": True,
        },
    ]
    client = _make_client(tmp_path, monkeypatch, engines_yaml=engines_yaml)
    reg = client.app.state.engine_registry
    with reg._lock:
        reg._probe_cache["dt-protected"] = EngineProbeResult(
            engine_id="dt-protected",
            adapter="draw_things_grpc",
            status="approval_needed",
            online=True,
            protocol="grpc",
            models=["flux_1_schnell_q8p.ckpt"],
        )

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

    # Video model rejected (422)
    r_vid = client.post(
        "/api/engines/dt-protected/models/load",
        json={"model": "wan_2.1_i2v_720p.ckpt"},
    )
    assert r_vid.status_code == 422

    # Traversal rejected (422)
    r_trav = client.post(
        "/api/engines/dt-protected/models/load",
        json={"model": "../escape.ckpt"},
    )
    assert r_trav.status_code == 422

    # Without human lease -> HTTP 202 approval_needed
    r_202 = client.post(
        "/api/engines/dt-protected/models/load",
        json={"model": "flux_1_schnell_q8p.ckpt", "prewarm": False},
    )
    assert r_202.status_code == 202
    assert r_202.json()["approval_needed"] is True

    # Grant human approval
    r_app = client.post(
        "/api/engines/dt-protected/approval",
        json={"action": "grant", "scope": "window", "duration_minutes": 60, "human_confirmed": True},
    )
    assert r_app.status_code == 200

    # Mock gRPC check so prewarm verifies cleanly without network
    monkeypatch.setattr(
        model_manager,
        "discover_drawthings_http_url",
        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("no http")),
    )
    monkeypatch.setattr(
        model_manager,
        "discover_drawthings_grpc_endpoint",
        lambda *a, **kw: {"host": "laptop.local", "port": 7859, "transport": "tls"},
    )
    monkeypatch.setattr(
        model_manager,
        "files_exist_on_drawthings_grpc",
        lambda *a, **kw: {"flux_1_schnell_q8p.ckpt": True},
    )

    r_ok = client.post(
        "/api/engines/dt-protected/models/load",
        json={"model": "flux_1_schnell_q8p.ckpt", "persist_default": True, "prewarm": True},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["ok"] is True
    assert data["model"] == "flux_1_schnell_q8p.ckpt"
    assert data["load_mode"] == "grpc_configured_on_next_render"
    assert client.app.state.config_manager.get_engine("dt-protected").default_model == "flux_1_schnell_q8p.ckpt"
    assert reg.cached_probe(client.app.state.config_manager.get_engine("dt-protected")).active_model == "flux_1_schnell_q8p.ckpt"


def test_unload_model_http_and_grpc_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    reg = client.app.state.engine_registry
    sse_bus = client.app.state.sse_bus

    # Create a project channel so we can inspect published engine.status SSE events
    ch = sse_bus.channel("test-proj")

    # Case 1: HTTP /sdapi/v1/unload-checkpoint succeeds
    class _FakeHttpHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path == "/sdapi/v1/unload-checkpoint":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args: Any) -> None:
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeHttpHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setattr(
            model_manager,
            "discover_drawthings_http_url",
            lambda *a, **kw: f"http://127.0.0.1:{port}",
        )
        res = client.post(
            "/api/engines/dt-workstation/models/unload",
            json={"clear_default": True},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        assert body["unload_mode"] == "http_unloaded"
        assert body["cleared_default"] is True
        assert client.app.state.config_manager.get_engine("dt-workstation").default_model is None
        assert reg.cached_probe(client.app.state.config_manager.get_engine("dt-workstation")).active_model is None
        assert any(ev.event == "engine.status" for ev in ch.buffered_events())
    finally:
        srv.shutdown()
        srv.server_close()

    # Case 2: Neither node_agent nor HTTP reachable -> graceful fallback
    monkeypatch.setattr(
        model_manager,
        "discover_drawthings_http_url",
        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("offline")),
    )
    res2 = client.post("/api/engines/dt-workstation/models/unload", json={})
    assert res2.status_code == 200
    assert res2.json()["unload_mode"] == "cleared_selection_only"
    assert "node_agent_url" in res2.json()["note"]


def test_download_model_via_grpc_upload_and_sha256_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines_yaml = [
        {
            "id": "blueprint-local",
            "name": "Blueprint Local",
            "role": "image",
            "adapter": "blueprint",
            "enabled": True,
        },
        {
            "id": "dt-protected",
            "name": "Protected Laptop",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "laptop.local:7859",
            "guard_policy": {
                "headroom_url": "http://127.0.0.1:9999/headroom",
                "require_human_approval": True,
                "min_free_gb": 6.0,
                "safety_margin_gb": 6.0,
            },
            "enabled": True,
        },
    ]
    client = _make_client(tmp_path, monkeypatch, engines_yaml=engines_yaml)
    reg = client.app.state.engine_registry
    with reg._lock:
        reg._probe_cache["dt-protected"] = EngineProbeResult(
            engine_id="dt-protected",
            adapter="draw_things_grpc",
            status="approval_needed",
            online=True,
            protocol="grpc",
            models=[],
        )
    sse_bus = client.app.state.sse_bus
    ch = sse_bus.channel("dl-proj")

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

    payload_bytes = b"MOCK_CKPT_BINARY_" * 256
    good_sha = hashlib.sha256(payload_bytes).hexdigest()

    class _CkptServerHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/test_model.ckpt":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args: Any) -> None:
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CkptServerHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        # Unapproved Protected Node -> 202
        r_202 = client.post(
            "/api/engines/dt-protected/models/download",
            json={
                "model": "test_model.ckpt",
                "download_url": f"http://127.0.0.1:{port}/test_model.ckpt",
                "sha256": good_sha,
            },
        )
        assert r_202.status_code == 202

        # Grant human approval
        assert (
            client.post(
                "/api/engines/dt-protected/approval",
                json={"action": "grant", "scope": "window", "duration_minutes": 60, "human_confirmed": True},
            ).status_code
            == 200
        )

        # Bad SHA-256 -> 422
        r_bad_sha = client.post(
            "/api/engines/dt-protected/models/download",
            json={
                "model": "test_model.ckpt",
                "download_url": f"http://127.0.0.1:{port}/test_model.ckpt",
                "sha256": "0" * 64,
            },
        )
        assert r_bad_sha.status_code == 422

        # Mock gRPC UploadFile bridge
        uploaded: dict[str, Any] = {}

        def _fake_upload(local_path: Path | str, **kwargs: Any) -> dict[str, Any]:
            cb = kwargs.get("progress_cb")
            size = Path(local_path).stat().st_size
            if cb:
                cb(size, size)
            uploaded["filename"] = kwargs.get("remote_filename")
            uploaded["bytes"] = size
            return {"ok": True, "verified": True, "filename": kwargs.get("remote_filename"), "bytes": size}

        monkeypatch.setattr(model_manager, "upload_file_to_drawthings_grpc", _fake_upload)

        r_ok = client.post(
            "/api/engines/dt-protected/models/download",
            json={
                "model": "test_model.ckpt",
                "download_url": f"http://127.0.0.1:{port}/test_model.ckpt",
                "sha256": good_sha,
                "set_as_default": True,
            },
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["ok"] is True
        assert body["via"] == "grpc_upload"
        assert body["sha256"] == good_sha
        assert body["bytes"] == len(payload_bytes)
        assert uploaded["filename"] == "test_model.ckpt"
        assert client.app.state.config_manager.get_engine("dt-protected").default_model == "test_model.ckpt"

        dl_events = [ev for ev in ch.buffered_events() if ev.event == "engine.model_download"]
        assert any(ev.data.get("status") == "completed" and ev.data.get("pct") == 100 for ev in dl_events)
    finally:
        srv.shutdown()
        srv.server_close()


def test_node_agent_app_endpoints_and_auth(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    agent_app = create_node_agent_app(
        models_dir=models_dir,
        auth_token="secret-node-token",
    )
    ac = TestClient(agent_app)

    # Health is public
    h = ac.get("/health")
    assert h.status_code == 200
    assert h.json()["ok"] is True

    # Auth required on /models/list
    assert ac.get("/models/list").status_code == 401
    headers = {"Authorization": "Bearer secret-node-token"}

    # Traversal rejected
    r_bad = ac.post(
        "/models/download",
        headers=headers,
        json={"filename": "../evil.ckpt", "url": "https://example.com/evil.ckpt"},
    )
    assert r_bad.status_code == 422

    # Serve valid checkpoint locally
    ckpt_bytes = b"NODE_AGENT_CKPT" * 100
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()

    class _SrcHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(ckpt_bytes)))
            self.end_headers()
            self.wfile.write(ckpt_bytes)

        def log_message(self, *args: Any) -> None:
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SrcHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        r_dl = ac.post(
            "/models/download",
            headers=headers,
            json={
                "filename": "mini_xl.ckpt",
                "url": f"http://127.0.0.1:{port}/mini_xl.ckpt",
                "sha256": ckpt_sha,
            },
        )
        assert r_dl.status_code == 200
        assert (models_dir / "mini_xl.ckpt").read_bytes() == ckpt_bytes

        r_list = ac.get("/models/list", headers=headers)
        assert r_list.status_code == 200
        assert [m["file"] for m in r_list.json()["models"]] == ["mini_xl.ckpt"]

        r_load = ac.post("/models/load", headers=headers, json={"model": "mini_xl.ckpt"})
        assert r_load.status_code == 200
        assert r_load.json()["model"] == "mini_xl.ckpt"

        r_unload = ac.post("/models/unload", headers=headers, json={"reason": "done"})
        assert r_unload.status_code == 200
        assert r_unload.json()["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_engine_model_manager_delegates_to_node_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines_yaml = [
        {
            "id": "blueprint-local",
            "name": "Blueprint Local",
            "role": "image",
            "adapter": "blueprint",
            "enabled": True,
        },
        {
            "id": "dt-agent",
            "name": "Workstation with Agent",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "workstation.local:7859",
            "extra": {"node_agent_url": "http://127.0.0.1:17865"},
            "enabled": True,
        },
    ]
    client = _make_client(tmp_path, monkeypatch, engines_yaml=engines_yaml)
    agent_calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def _fake_agent_req(
        engine: EngineConfig,
        path: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        del engine, timeout
        agent_calls.append((method, path, payload))
        if path == "/models/list":
            return {"ok": True, "models": [{"file": "agent_only_model.ckpt", "size_bytes": 2 * 1024**3}]}
        if path == "/models/load":
            return {"ok": True, "mode": "http_preloaded"}
        if path == "/models/unload":
            return {"ok": True, "mode": "node_agent_restarted_grpc", "note": "Recycled headless server"}
        if path == "/models/download":
            return {"ok": True, "bytes": 4096, "sha256": "abc123"}
        return {"ok": True}

    monkeypatch.setattr(model_manager, "_node_agent_request", _fake_agent_req)

    r_list = client.get("/api/engines/dt-agent/models")
    assert r_list.status_code == 200
    assert any(m["file"] == "agent_only_model.ckpt" and m["installed"] for m in r_list.json()["models"])

    r_load = client.post("/api/engines/dt-agent/models/load", json={"model": "agent_only_model.ckpt"})
    assert r_load.status_code == 200
    assert r_load.json()["load_mode"] == "node_agent_loaded"

    r_dl = client.post(
        "/api/engines/dt-agent/models/download",
        json={"model": "flux_1_schnell_q8p.ckpt"},
    )
    assert r_dl.status_code == 200
    assert r_dl.json()["via"] == "node_agent"

    r_ul = client.post("/api/engines/dt-agent/models/unload", json={})
    assert r_ul.status_code == 200
    assert r_ul.json()["unload_mode"] == "node_agent_restarted_grpc"
    assert [c[1] for c in agent_calls] == ["/models/list", "/models/load", "/models/download", "/models/unload"]


def test_browse_models_separates_checkpoints_loras_and_support_uses_libnnc_cdn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    reg = client.app.state.engine_registry
    with reg._lock:
        reg._probe_cache["dt-workstation"] = EngineProbeResult(
            engine_id="dt-workstation",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            protocol="grpc",
            active_model="qwen_image_2.1_turbo_q8p.ckpt",
            models=[
                "qwen_image_2.1_turbo_q8p.ckpt",
                "qwen_image_2.1_vae_f16.ckpt",
                "style_lora_f16.ckpt",
                "custom_v2.ckpt",
            ],
            inventory={
                "models": [
                    {
                        "file": "qwen_image_2.1_turbo_q8p.ckpt",
                        "name": "Qwen Image 2.1 Turbo",
                        "version": "qwen_image",
                        "autoencoder": "qwen_image_2.1_vae_f16.ckpt",
                        "text_encoder": "qwen_3_vl_8b_instruct_i8x.ckpt",
                    }
                ],
                "loras": [{"file": "style_lora_f16.ckpt", "name": "Style LoRA", "version": "qwen_image"}],
                "control_nets": [{"file": "controlnet_depth_f16.ckpt", "name": "Depth CN", "version": "sdxl"}],
                "upscalers": ["4x_ultrasharp_f16.ckpt"],
                "files": [
                    "qwen_image_2.1_turbo_q8p.ckpt",
                    "qwen_image_2.1_vae_f16.ckpt",
                    "flux_1_vae_f16.ckpt",
                    "style_lora_f16.ckpt",
                    "controlnet_depth_f16.ckpt",
                    "4x_ultrasharp_f16.ckpt",
                    "custom_v2.ckpt",
                ],
            },
        )

    res = client.get("/api/engines/dt-workstation/models")
    assert res.status_code == 200
    body = res.json()

    installed_ckpts = {m["file"]: m for m in body["models"] if m["installed"]}
    assert set(installed_ckpts.keys()) == {"qwen_image_2.1_turbo_q8p.ckpt", "custom_v2.ckpt"}
    assert body["installed_count"] == 2
    assert installed_ckpts["qwen_image_2.1_turbo_q8p.ckpt"]["missing_companions"] == [
        "qwen_3_vl_8b_instruct_i8x.ckpt"
    ]

    loras = {m["file"]: m for m in body["loras"]}
    assert "style_lora_f16.ckpt" in loras
    assert loras["style_lora_f16.ckpt"]["installed"] is True
    assert body["lora_installed_count"] == 1
    assert any(not m["installed"] for m in body["loras"])

    support = {m["file"]: m for m in body["support_assets"]}
    assert support["qwen_image_2.1_vae_f16.ckpt"]["asset_kind"] == "support"
    assert support["flux_1_vae_f16.ckpt"]["asset_kind"] == "support"
    assert support["controlnet_depth_f16.ckpt"]["asset_kind"] == "controlnet"
    assert support["4x_ultrasharp_f16.ckpt"]["asset_kind"] == "upscaler"
    assert body["support_count"] == 4

    for item in body["models"] + body["loras"]:
        url = str(item.get("download_url") or "")
        assert "static.drawthings.ai" not in url
        if url:
            assert url.startswith("https://static.libnnc.org/")


def test_load_rejects_lora_and_support_and_downloads_lora_preserves_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    reg = client.app.state.engine_registry
    with reg._lock:
        reg._probe_cache["dt-workstation"] = EngineProbeResult(
            engine_id="dt-workstation",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            protocol="grpc",
            inventory={
                "models": [{"file": "nova_anime_xl_il_v6_q8p.ckpt", "name": "Nova"}],
                "loras": [{"file": "style_lora_f16.ckpt", "name": "Style LoRA"}],
                "files": ["nova_anime_xl_il_v6_q8p.ckpt", "style_lora_f16.ckpt", "flux_1_vae_f16.ckpt"],
            },
        )

    assert (
        client.post("/api/engines/dt-workstation/models/load", json={"model": "style_lora_f16.ckpt"}).status_code
        == 422
    )
    assert (
        client.post("/api/engines/dt-workstation/models/load", json={"model": "flux_1_vae_f16.ckpt"}).status_code
        == 422
    )

    lora_bytes = b"MOCK_LORA_CKPT_" * 64
    lora_sha = hashlib.sha256(lora_bytes).hexdigest()

    class _LoraHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(lora_bytes)))
            self.end_headers()
            self.wfile.write(lora_bytes)

        def log_message(self, *args: Any) -> None:
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoraHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(
            model_manager,
            "upload_file_to_drawthings_grpc",
            lambda local_path, **kw: {"ok": True, "filename": kw.get("remote_filename"), "bytes": len(lora_bytes)},
        )
        r_dl = client.post(
            "/api/engines/dt-workstation/models/download",
            json={
                "model": "qwen_image_2512_lightning_4_step_v1.0_lora_f16.ckpt",
                "download_url": f"http://127.0.0.1:{port}/qwen_image_2512_lightning_4_step_v1.0_lora_f16.ckpt",
                "sha256": lora_sha,
                "set_as_default": True,
            },
        )
        assert r_dl.status_code == 200
        assert r_dl.json()["asset_kind"] == "lora"
        assert r_dl.json()["set_as_default"] is False
        assert client.app.state.config_manager.get_engine("dt-workstation").default_model == "nova_anime_xl_il_v6_q8p.ckpt"
    finally:
        srv.shutdown()
        srv.server_close()


def test_lmstudio_load_and_unload_endpoints_with_org_model_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json

    state: dict[str, Any] = {"loaded": []}
    calls: list[tuple[str, dict[str, Any] | None]] = []

    class _LmsHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                payload = {
                    "models": [
                        {
                            "key": "qwen/qwen3.5-35b-a3b",
                            "type": "llm",
                            "loaded_instances": [{"id": "inst_qwen_1"}] if "qwen/qwen3.5-35b-a3b" in state["loaded"] else [],
                        }
                    ]
                }
                self.wfile.write(_json.dumps(payload).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = _json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            calls.append((self.path, body))
            if self.path == "/api/v1/models/load":
                state["loaded"] = [body["model"]]
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')
                return
            if self.path == "/api/v1/models/unload":
                state["loaded"] = []
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LmsHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        engines_yaml = [
            {"id": "blueprint-local", "name": "Blueprint Local", "role": "image", "adapter": "blueprint", "enabled": True},
            {
                "id": "lmstudio-local",
                "name": "Local LM Studio",
                "role": "writer",
                "adapter": "lm_studio",
                "endpoint": f"http://127.0.0.1:{port}",
                "enabled": False,
            },
        ]
        client = _make_client(tmp_path, monkeypatch, engines_yaml=engines_yaml)
        r_load = client.post(
            "/api/engines/lmstudio-local/models/load",
            json={"model": "qwen/qwen3.5-35b-a3b", "prewarm": True},
        )
        assert r_load.status_code == 200
        assert r_load.json()["load_mode"] == "lm_studio_loaded"

        r_list = client.get("/api/engines/lmstudio-local/models")
        assert r_list.status_code == 200
        entry = next(m for m in r_list.json()["models"] if m["file"] == "qwen/qwen3.5-35b-a3b")
        assert entry["loaded"] is True

        r_ul = client.post("/api/engines/lmstudio-local/models/unload", json={})
        assert r_ul.status_code == 200
        assert r_ul.json()["unload_mode"] == "lm_studio_unloaded"
        assert r_ul.json()["unloaded"] == ["inst_qwen_1"]
        assert ("/api/v1/models/unload", {"instance_id": "inst_qwen_1"}) in calls
    finally:
        srv.shutdown()
        srv.server_close()


def test_tiiny_load_unload_and_protected_service_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines_yaml = [
        {"id": "blueprint-local", "name": "Blueprint Local", "role": "image", "adapter": "blueprint", "enabled": True},
        {
            "id": "tiiny-npu",
            "name": "Tiiny NPU",
            "role": "both",
            "adapter": "tiiny_ai",
            "endpoint": "https://tiiny.example.invalid",
            "enabled": True,
        },
    ]
    client = _make_client(tmp_path, monkeypatch, engines_yaml=engines_yaml)
    reg = client.app.state.engine_registry
    with reg._lock:
        reg._probe_cache["tiiny-npu"] = EngineProbeResult(
            engine_id="tiiny-npu",
            adapter="tiiny_ai",
            status="online",
            online=True,
            protocol="http",
            active_model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
            models=["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo", "Tongyi-MAI/Z-Image-Turbo"],
            loaded_models=[
                "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
                "Qwen3-Embedding-0.6B",
                "PP-OCRv6-Medium",
            ],
            details={
                "model_npu_map": {
                    "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo": 48,
                    "Qwen3-Embedding-0.6B": 1,
                    "PP-OCRv6-Medium": 1,
                }
            },
        )

    r_list = client.get("/api/engines/tiiny-npu/models")
    assert r_list.status_code == 200
    by_file = {m["file"]: m for m in r_list.json()["models"]}
    assert by_file["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"]["loaded"] is True
    assert by_file["Qwen3-Embedding-0.6B"]["protected"] is True
    assert by_file["PP-OCRv6-Medium"]["protected"] is True

    monkeypatch.setattr(
        model_manager,
        "discover_tiiny",
        lambda **kw: {
            "up": True,
            "url": "https://tiiny.example.invalid",
            "running_models": [
                "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
                "Qwen3-Embedding-0.6B",
                "PP-OCRv6-Medium",
            ],
            "running_chat_models": ["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"],
            "running_image_models": [],
            "image_models": ["Tongyi-MAI/Z-Image-Turbo"],
            "model_npu_map": {"huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo": 48},
            "npu_used": 50,
        },
    )
    monkeypatch.setattr(
        model_manager,
        "swap_tiiny_chat_model",
        lambda *a, **kw: {"status": "swapped", "model_id": a[1], "npu_used": 48},
    )
    stopped: list[str] = []
    monkeypatch.setattr(
        model_manager,
        "stop_tiiny_model",
        lambda base_url, mid, **kw: stopped.append(mid) or {"status": "stopped", "model_id": mid, "npu_used": 2},
    )

    r_load = client.post(
        "/api/engines/tiiny-npu/models/load",
        json={"model": "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"},
    )
    assert r_load.status_code == 200
    assert r_load.json()["load_mode"] == "tiiny_swapped"

    r_prot = client.post(
        "/api/engines/tiiny-npu/models/unload",
        json={"model": "Qwen3-Embedding-0.6B"},
    )
    assert r_prot.status_code == 422

    r_ul = client.post("/api/engines/tiiny-npu/models/unload", json={})
    assert r_ul.status_code == 200
    assert r_ul.json()["unload_mode"] == "tiiny_stopped"
    assert stopped == ["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"]
