"""Tests for Director Chat threads, clear/rewind, director notes, and Showrunner model tools."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from panelpress import model_manager
from panelpress.adapters.base import EngineProbeResult, WriterEngineAdapter
from panelpress.app import create_app
from panelpress.models import ChatTurn, EngineConfig, Page, ProjectState, Slot


class _MockShowrunnerWriter(WriterEngineAdapter):
    adapter_type = "lm_studio"

    def __init__(self, script_fn: Any) -> None:
        self._script_fn = script_fn
        self.recorded_messages: list[list[dict[str, Any]]] = []

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            protocol="http",
            active_model=engine.default_model or "mock-writer",
            models=[engine.default_model or "mock-writer"],
        )

    def chat(
        self,
        engine: EngineConfig,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.4,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        del engine, model, temperature, max_tokens
        self.recorded_messages.append(json.loads(json.dumps(messages)))
        return self._script_fn(messages, tools or [])


def _make_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra_engines: list[dict[str, Any]] | None = None,
) -> TestClient:
    monkeypatch.setenv("PANELPRESS_DISABLE_REMOTE_CATALOG", "1")
    base_cfg = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"

    engines = [
        {
            "id": "blueprint-local",
            "name": "Blueprint Local",
            "role": "image",
            "adapter": "blueprint",
            "enabled": True,
        },
        {
            "id": "dt-studio",
            "name": "Studio Draw Things",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "workstation.local:7859",
            "default_model": "nova_anime_xl_il_v6_q8p.ckpt",
            "enabled": True,
        },
        {
            "id": "writer-mock",
            "name": "Mock Writer",
            "role": "writer",
            "adapter": "lm_studio",
            "endpoint": "http://127.0.0.1:1234",
            "default_model": "qwen3-mock",
            "enabled": True,
        },
    ]
    if extra_engines:
        engines.extend(extra_engines)

    base_data = {
        "server": {"host": "127.0.0.1", "port": 8090, "projects_dir": str(projects_dir)},
        "engines": engines,
    }
    base_cfg.write_text(yaml.safe_dump(base_data), encoding="utf-8")
    local_cfg.write_text("{}", encoding="utf-8")
    app = create_app(
        config_path=base_cfg,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    reg = app.state.engine_registry
    with reg._lock:
        reg._probe_cache["dt-studio"] = EngineProbeResult(
            engine_id="dt-studio",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            protocol="grpc",
            active_model="nova_anime_xl_il_v6_q8p.ckpt",
            models=["nova_anime_xl_il_v6_q8p.ckpt", "flux_1_schnell_q8p.ckpt"],
            inventory={
                "models": [
                    {"file": "nova_anime_xl_il_v6_q8p.ckpt", "name": "Nova Anime XL", "version": "sdxl_base_v0.9"},
                    {"file": "flux_1_schnell_q8p.ckpt", "name": "FLUX.1 Schnell", "version": "flux1"},
                ],
                "files": ["nova_anime_xl_il_v6_q8p.ckpt", "flux_1_schnell_q8p.ckpt"],
            },
        )
    return TestClient(app)


def test_legacy_chat_history_migrates_to_main_thread() -> None:
    proj = ProjectState(
        slug="legacy-demo",
        pages=[
            Page(
                page_number=1,
                template_id="front_cover_hero",
                slots={
                    "s1": Slot(slot_id="s1", panel_id="p1_s1"),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                },
            )
        ],
        chat_history=[
            ChatTurn(turn_id="t1", role="user", content="Rainy alley"),
            ChatTurn(turn_id="t2", role="assistant", content="Staged prompt"),
        ],
    )
    assert proj.active_thread_id == "thr_main"
    assert len(proj.chat_threads) == 1
    assert proj.chat_threads[0].title == "Main"
    assert [m.turn_id for m in proj.chat_threads[0].messages] == ["t1", "t2"]
    assert [m.turn_id for m in proj.chat_history] == ["t1", "t2"]


def test_thread_crud_clear_rewind_and_pending_plan_guardrail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    r_create = client.post(
        "/api/projects",
        json={"slug": "threads-test", "title": "Threads Test", "autonomy_level": 1},
    )
    assert r_create.status_code == 201

    # Mock writer that stages a metadata edit (so L1 creates a pending proposed ActionPlan)
    call_idx = {"n": 0}

    def _script(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        del messages, tools
        call_idx["n"] += 1
        if call_idx["n"] % 2 == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c_{call_idx['n']}",
                        "function": {
                            "name": "update_project_metadata",
                            "arguments": {"subtitle": f"Pass {call_idx['n']}"},
                        },
                    }
                ],
                "mode": "lm_studio",
                "model": "qwen3-mock",
            }
        return {"content": "Staged metadata update.", "tool_calls": [], "mode": "lm_studio", "model": "qwen3-mock"}

    client.app.state.engine_registry.register_writer_adapter("lm_studio", _MockShowrunnerWriter(_script))

    # Turn 1 on Main thread -> creates pending ActionPlan
    t1 = client.post(
        "/api/projects/threads-test/showrunner/turn",
        json={"prompt": "Set subtitle pass 1", "engine_id": "writer-mock"},
    )
    assert t1.status_code == 200
    plan1_id = t1.json()["plan"]["plan_id"]
    assert t1.json()["plan"]["status"] == "proposed"

    # Turn 2 on Main thread
    t2 = client.post(
        "/api/projects/threads-test/showrunner/turn",
        json={"prompt": "Set subtitle pass 2", "engine_id": "writer-mock"},
    )
    assert t2.status_code == 200
    proj_after_t2 = t2.json()["project"]
    assert len(proj_after_t2["chat_history"]) == 4
    turn2_user_id = proj_after_t2["chat_history"][2]["turn_id"]

    # Create second thread & switch
    r_new_thr = client.post(
        "/api/projects/threads-test/chat/threads",
        json={"title": "Page 2 Pass", "switch": True},
    )
    assert r_new_thr.status_code == 201
    thr2_id = r_new_thr.json()["thread"]["thread_id"]
    assert r_new_thr.json()["project"]["active_thread_id"] == thr2_id
    assert r_new_thr.json()["project"]["chat_history"] == []

    # Rename thread 2
    r_ren = client.patch(
        f"/api/projects/threads-test/chat/threads/{thr2_id}",
        json={"title": "Lettering Polish"},
    )
    assert r_ren.status_code == 200
    assert r_ren.json()["thread"]["title"] == "Lettering Polish"

    # Switch back to Main thread
    r_sw = client.patch(
        "/api/projects/threads-test/chat/threads/thr_main",
        json={"activate": True},
    )
    assert r_sw.status_code == 200
    assert len(r_sw.json()["project"]["chat_history"]) == 4

    # Rewind from turn 2 user message (keeping turn 1!) with expire_pending_plans=False -> 409
    r_rw_409 = client.post(
        "/api/projects/threads-test/chat/clear",
        json={"thread_id": "thr_main", "turn_id": turn2_user_id, "expire_pending_plans": False},
    )
    assert r_rw_409.status_code == 409
    assert len(r_rw_409.json()["pending_plan_ids"]) == 1

    # Rewind with expire_pending_plans=True -> succeeds, keeps first 2 turns, expires plan2
    r_rw_ok = client.post(
        "/api/projects/threads-test/chat/clear",
        json={"thread_id": "thr_main", "turn_id": turn2_user_id, "expire_pending_plans": True},
    )
    assert r_rw_ok.status_code == 200
    assert r_rw_ok.json()["cleared_turns"] == 2
    assert r_rw_ok.json()["remaining_turns"] == 2
    assert len(r_rw_ok.json()["project"]["chat_history"]) == 2

    # Full clear with expire_pending_plans=False -> 409 for plan1
    r_clr_409 = client.post(
        "/api/projects/threads-test/chat/clear",
        json={"thread_id": "thr_main", "expire_pending_plans": False},
    )
    assert r_clr_409.status_code == 409
    assert plan1_id in r_clr_409.json()["pending_plan_ids"]

    # Full clear with expire_pending_plans=True -> clears turns & expires plan1
    r_clr_ok = client.post(
        "/api/projects/threads-test/chat/clear",
        json={"thread_id": "thr_main", "expire_pending_plans": True},
    )
    assert r_clr_ok.status_code == 200
    assert r_clr_ok.json()["project"]["chat_history"] == []
    expired_plan = next(
        p for p in r_clr_ok.json()["project"]["action_plans"] if p["plan_id"] == plan1_id
    )
    assert expired_plan["status"] == "expired"

    # Deleting both threads resets cleanly to a fresh Main thread
    assert client.delete(f"/api/projects/threads-test/chat/threads/{thr2_id}").status_code == 200
    r_del_last = client.delete("/api/projects/threads-test/chat/threads/thr_main")
    assert r_del_last.status_code == 200
    assert len(r_del_last.json()["project"]["chat_threads"]) == 1
    assert r_del_last.json()["project"]["chat_threads"][0]["title"] == "Main"


def test_distill_to_director_notes_and_showrunner_system_prompt_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    assert (
        client.post(
            "/api/projects",
            json={"slug": "notes-test", "title": "Notes Test", "default_writer_engine_id": "writer-mock"},
        ).status_code
        == 201
    )

    def _distill_script(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        sys_txt = str(messages[0].get("content") or "")
        if "durable comic art-direction bullets" in sys_txt:
            return {
                "content": "<think>summarizing</think>- Keep cyan rain reflections\n- Scar on left cheek",
                "tool_calls": [],
                "mode": "lm_studio",
                "model": "qwen3-mock",
            }
        return {
            "content": "Understood.",
            "tool_calls": [],
            "mode": "lm_studio",
            "model": "qwen3-mock",
        }

    writer = _MockShowrunnerWriter(_distill_script)
    client.app.state.engine_registry.register_writer_adapter("lm_studio", writer)

    # Seed chat turn in Main thread
    assert (
        client.post(
            "/api/projects/notes-test/showrunner/turn",
            json={"prompt": "Always keep rain cyan and scar on left cheek"},
        ).status_code
        == 200
    )

    # Distill Main thread -> director_notes
    r_distill = client.post(
        "/api/projects/notes-test/chat/threads/thr_main/distill",
        json={"append": True},
    )
    assert r_distill.status_code == 200
    assert "Keep cyan rain reflections" in r_distill.json()["director_notes"]
    assert "<think>" not in r_distill.json()["director_notes"]

    # Create fresh thread and run Showrunner turn -> verify director_notes is injected into system prompt!
    r_thr = client.post("/api/projects/notes-test/chat/threads", json={"title": "Fresh Scene", "switch": True})
    assert r_thr.status_code == 201
    thr_id = r_thr.json()["thread"]["thread_id"]

    r_turn = client.post(
        "/api/projects/notes-test/showrunner/turn",
        json={"prompt": "Draft page 1", "thread_id": thr_id},
    )
    assert r_turn.status_code == 200
    last_sys = writer.recorded_messages[-1][0]["content"]
    assert "Keep cyan rain reflections" in last_sys
    assert "Scar on left cheek" in last_sys

    # Deterministic offline fallback when writer engine is removed/disabled
    client.app.state.config_manager.patch_engine("writer-mock", {"enabled": False})
    r_off = client.post(
        f"/api/projects/notes-test/chat/threads/{thr_id}/distill",
        json={"append": False},
    )
    assert r_off.status_code == 200
    assert r_off.json()["mode"] == "deterministic_fallback"
    assert "Draft page 1" in r_off.json()["director_notes"]


def test_showrunner_model_tools_autonomy_l1_to_l5_and_download_always_requires_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    assert (
        client.post(
            "/api/projects",
            json={
                "slug": "sr-models",
                "title": "Showrunner Models",
                "autonomy_level": 1,
                "default_image_engine_id": "dt-studio",
                "default_writer_engine_id": "writer-mock",
            },
        ).status_code
        == 201
    )

    monkeypatch.setattr(
        model_manager,
        "discover_drawthings_http_url",
        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("no http")),
    )
    monkeypatch.setattr(
        model_manager,
        "discover_drawthings_grpc_endpoint",
        lambda *a, **kw: {"host": "workstation.local", "port": 7859, "transport": "tls"},
    )
    monkeypatch.setattr(
        model_manager,
        "files_exist_on_drawthings_grpc",
        lambda *a, **kw: {"flux_1_schnell_q8p.ckpt": True},
    )

    # 1. At L1: browse_models (read-only) + load_model -> ActionPlan card (requires_approval=True)
    seq = {"step": 0}

    def _script_browse_and_load(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        del messages, tools
        seq["step"] += 1
        if seq["step"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "browse_models", "arguments": {"engine_id": "dt-studio"}}}
                ],
                "mode": "lm_studio",
                "model": "qwen3-mock",
            }
        if seq["step"] == 2:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "function": {
                            "name": "load_model",
                            "arguments": {"engine_id": "dt-studio", "model": "flux_1_schnell_q8p.ckpt"},
                        },
                    }
                ],
                "mode": "lm_studio",
                "model": "qwen3-mock",
            }
        return {"content": "Proposed loading flux_1_schnell_q8p.ckpt.", "tool_calls": [], "mode": "lm_studio", "model": "qwen3-mock"}

    client.app.state.engine_registry.register_writer_adapter("lm_studio", _MockShowrunnerWriter(_script_browse_and_load))
    r_l1 = client.post("/api/projects/sr-models/showrunner/turn", json={"prompt": "Switch to flux schnell"})
    assert r_l1.status_code == 200
    b1 = r_l1.json()
    assert b1["auto_applied"] is False
    assert b1["plan"]["requires_approval"] is True
    assert b1["plan"]["actions"][0]["kind"] == "manage_engine_model"
    assert b1["tool_trace"][0]["name"] == "swap_models"
    assert b1["tool_trace"][0]["ok"] is True

    # Approve L1 ActionPlan -> loads model
    r_app = client.post(f"/api/projects/sr-models/plans/{b1['plan']['plan_id']}/approve")
    assert r_app.status_code == 200
    assert client.app.state.config_manager.get_engine("dt-studio").default_model == "flux_1_schnell_q8p.ckpt"

    # 2. At L4: unload_model auto-applies on non-Protected node
    def _script_unload(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        del tools
        if any(m.get("role") == "tool" for m in messages):
            return {"content": "Unloaded.", "tool_calls": [], "mode": "lm_studio", "model": "qwen3-mock"}
        return {
            "content": "",
            "tool_calls": [
                {"id": "cu", "function": {"name": "unload_model", "arguments": {"engine_id": "dt-studio", "clear_default": True}}}
            ],
            "mode": "lm_studio",
            "model": "qwen3-mock",
        }

    client.app.state.engine_registry.register_writer_adapter("lm_studio", _MockShowrunnerWriter(_script_unload))
    r_l4 = client.post(
        "/api/projects/sr-models/showrunner/turn",
        json={"prompt": "Unload model", "autonomy_level": 4},
    )
    assert r_l4.status_code == 200
    assert r_l4.json()["auto_applied"] is True
    assert client.app.state.config_manager.get_engine("dt-studio").default_model is None

    # 3. At L5: download_model MUST STILL require human approval (never auto-apply!)
    ckpt_bytes = b"SHOWRUNNER_DL_CKPT" * 50

    class _DlHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(ckpt_bytes)))
            self.end_headers()
            self.wfile.write(ckpt_bytes)

        def log_message(self, *args: Any) -> None:
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DlHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        def _script_dl(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
            del tools
            if any(m.get("role") == "tool" for m in messages):
                return {"content": "Download staged for approval.", "tool_calls": [], "mode": "lm_studio", "model": "qwen3-mock"}
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "cdl",
                        "function": {
                            "name": "download_model",
                            "arguments": {
                                "engine_id": "dt-studio",
                                "model": "juggernaut_xl_ragnarok_f16.ckpt",
                                "download_url": f"http://127.0.0.1:{port}/juggernaut_xl_ragnarok_f16.ckpt",
                                "set_as_default": True,
                            },
                        },
                    }
                ],
                "mode": "lm_studio",
                "model": "qwen3-mock",
            }

        client.app.state.engine_registry.register_writer_adapter("lm_studio", _MockShowrunnerWriter(_script_dl))
        r_l5 = client.post(
            "/api/projects/sr-models/showrunner/turn",
            json={"prompt": "Download juggernaut", "autonomy_level": 5},
        )
        assert r_l5.status_code == 200
        b5 = r_l5.json()
        assert b5["auto_applied"] is False
        assert b5["plan"]["requires_approval"] is True
        assert "download_model_requires_human_approval" in b5["plan"]["approval_reasons"]

        # Approving executes download via mocked gRPC UploadFile
        monkeypatch.setattr(
            model_manager,
            "upload_file_to_drawthings_grpc",
            lambda local_path, **kw: {"ok": True, "verified": True, "filename": kw.get("remote_filename")},
        )
        r_dl_app = client.post(f"/api/projects/sr-models/plans/{b5['plan']['plan_id']}/approve")
        assert r_dl_app.status_code == 200
        assert client.app.state.config_manager.get_engine("dt-studio").default_model == "juggernaut_xl_ragnarok_f16.ckpt"
    finally:
        srv.shutdown()
        srv.server_close()
