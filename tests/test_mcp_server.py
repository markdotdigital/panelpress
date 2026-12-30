from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.base import EngineProbeResult
from panelpress.app import create_app
from panelpress.charsheet_kit import prefers_portrait_charsheet
from panelpress.cli import build_mcp_parser
from panelpress.mcp_server import (
    AGENT_HEADERS,
    MCP_TOOLS,
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    PanelPressMCPServer,
    build_mcp_server_for_app,
    build_mcp_server_for_url,
    run_stdio_loop,
)


def _make_studio_client(tmp_path: Path, extra_engines_yaml: str = "") -> TestClient:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Layout Engine\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        + extra_engines_yaml,
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def _rpc(client: TestClient, method: str, params: dict[str, Any] | None = None, req_id: Any = 1) -> Any:
    body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        body["id"] = req_id
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body)


def _call_tool(client: TestClient, name: str, arguments: dict[str, Any], req_id: int = 10) -> dict[str, Any]:
    resp = _rpc(client, "tools/call", {"name": name, "arguments": arguments}, req_id=req_id)
    assert resp.status_code == 200
    data = resp.json()
    return data["result"]


def _parse_text_json(tool_result: dict[str, Any]) -> Any:
    return json.loads(tool_result["content"][0]["text"])


def _b64_png(size: tuple[int, int], fill: tuple[int, int, int, int]) -> str:
    img = Image.new("RGBA", size, fill)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_llms_txt_and_mcp_discovery_lifecycle(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)

    llms = client.get("/llms.txt")
    assert llms.status_code == 200
    assert "text/plain" in llms.headers["content-type"]
    for token in ("POST /mcp", "panelpress mcp", "inspect_image", "approval_needed", "403"):
        assert token in llms.text

    disc = client.get("/mcp")
    assert disc.status_code == 200
    djson = disc.json()
    assert djson["ok"] is True
    assert djson["transport"] == "streamable-http"
    assert djson["tools_count"] == 81
    assert "inspect_image" in djson["tools"]
    assert "manage_waivers" in djson["tools"]
    assert "inspect_page_panels" in djson["tools"]
    assert {
        "probe_engine",
        "list_templates",
        "get_job_status",
        "cancel_job",
        "cancel_director_turn",
        "update_project",
        "delete_project",
        "delete_page",
        "start_chapter",
        "get_playback_script",
    }.issubset(set(djson["tools"]))

    init_resp = _rpc(
        client,
        "initialize",
        {"protocolVersion": "2025-03-26", "clientInfo": {"name": "test-agent", "version": "1.0"}},
        req_id=1,
    )
    assert init_resp.status_code == 200
    init_json = init_resp.json()
    assert init_json["result"]["serverInfo"]["name"] == "panelpress"
    assert init_json["result"]["protocolVersion"] == "2025-03-26"

    notif = _rpc(client, "notifications/initialized", req_id=None)
    assert notif.status_code == 202

    ping = _rpc(client, "ping", req_id=2)
    assert ping.status_code == 200
    assert ping.json()["result"] == {}

    listed = _rpc(client, "tools/list", req_id=3).json()["result"]["tools"]
    tool_names = {t["name"] for t in listed}
    assert {
        "list_engines",
        "probe_engine",
        "list_templates",
        "list_projects",
        "get_project",
        "create_project",
        "load_sample_issue",
        "director_chat",
        "director_turn",
        "cancel_director_turn",
        "manage_plan",
        "upsert_cast",
        "render_cast_sheet",
        "add_page",
        "update_page_slots",
        "render_slot",
        "get_job_status",
        "cancel_job",
        "inpaint_slot",
        "switch_take",
        "composite_page",
        "run_page_critic",
        "inspect_image",
        "export_issue",
        "update_project",
        "delete_project",
        "delete_page",
        "run_slot_qa",
        "autofix_slot",
        "lock_slot",
        "crop_slot",
        "lint_script",
        "list_locations",
        "upsert_location",
        "delete_location",
        "render_location_sheet",
        "get_chapter_outline",
        "put_chapter_outline",
        "get_chapter_continuity",
        "put_chapter_continuity",
        "start_chapter",
        "get_chapter_status",
        "pause_chapter",
        "resume_chapter",
        "greenlight_chapter",
        "cancel_chapter",
        "clone_chapter",
        "get_playback_script",
        "synthesize_playback",
        "auto_cast_voices",
    }.issubset(tool_names)
    for t in listed:
        assert "approval" not in t["name"]
        assert "grant" not in t["name"]

    bad_json = client.post("/mcp", content="{bad", headers={"Content-Type": "application/json"})
    assert bad_json.status_code == 200
    assert bad_json.json()["error"]["code"] == -32700

    unknown_tool = _rpc(client, "tools/call", {"name": "no_such_tool", "arguments": {}}, req_id=4)
    assert unknown_tool.status_code == 200
    assert unknown_tool.json()["error"]["code"] == -32602

    closed = client.delete("/mcp")
    assert closed.status_code == 204


def _mock_guarded_gpu_online_and_eligible(client: TestClient, monkeypatch: Any) -> None:
    from panelpress import approval_gate as ag

    registry = client.app.state.engine_registry  # type: ignore[attr-defined]
    dt_adapter = registry.get_image_adapter("draw_things_grpc")
    monkeypatch.setattr(
        dt_adapter,
        "probe",
        lambda eng: EngineProbeResult(
            engine_id=eng.id,
            adapter=eng.adapter,
            status="online",
            online=True,
            url=eng.endpoint,
            active_model="sdxl.ckpt",
        ),
    )
    monkeypatch.setattr(
        ag,
        "probe_node_headroom",
        lambda *a, **kw: {
            "reachable": True,
            "power_source": "ac",
            "lid_closed": False,
            "memory_available_gb": 32.0,
            "lmstudio_loaded_models": [],
        },
    )


def test_mcp_security_boundary_approval_and_directive5_under_opt(tmp_path: Path, monkeypatch: Any) -> None:
    guarded_yaml = (
        "  - id: guarded-gpu\n"
        "    name: Guarded Local GPU\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:17859\n"
        "    enabled: true\n"
        "    guard_policy:\n"
        "      headroom_url: http://127.0.0.1:17865/status\n"
        "      require_human_approval: true\n"
    )
    client = _make_studio_client(tmp_path, extra_engines_yaml=guarded_yaml)
    _mock_guarded_gpu_online_and_eligible(client, monkeypatch)

    # Protected Node human-only boundary MUST reject MCP agent caller headers with 403.
    bypass = client.post(
        "/api/engines/guarded-gpu/approval",
        json={"action": "grant", "scope": "window", "duration_minutes": 60},
        headers=AGENT_HEADERS,
    )
    assert bypass.status_code == 403

    created = _call_tool(client, "create_project", {"slug": "mcp-sec", "title": "MCP SEC"})
    assert created["isError"] is False

    _call_tool(
        client,
        "update_page_slots",
        {
            "slug": "mcp-sec",
            "page_number": 1,
            "slots": {"s1": {"chunks": ["Cyber courier", "Rainy alley", "Determined", "Ink"]}},
        },
    )

    # Guarded engine render pauses cleanly with approval_needed human guidance.
    paused = _call_tool(
        client,
        "render_slot",
        {"slug": "mcp-sec", "slot_id": "s1", "page_number": 1, "engine_id": "guarded-gpu"},
    )
    paused_data = _parse_text_json(paused)
    assert paused_data["status"] == "approval_needed"
    assert paused_data["approval_needed"] is True
    assert "Approve" in paused_data["action_required"]

    # Render first with zero-GPU blueprint so an active render exists, then verify Directive 5 fail-fast.
    rendered = _call_tool(
        client,
        "render_slot",
        {"slug": "mcp-sec", "slot_id": "s1", "page_number": 1, "engine_id": "blueprint-local"},
    )
    assert rendered["isError"] is False

    tiny_mask_b64 = _b64_png((32, 32), (255, 255, 255, 255))
    bad_inpaint = _call_tool(
        client,
        "inpaint_slot",
        {
            "slug": "mcp-sec",
            "slot_id": "s1",
            "page_number": 1,
            "engine_id": "guarded-gpu",
            "mask_b64": tiny_mask_b64,
            "prompt": "emerald cube",
        },
    )
    if not bad_inpaint["isError"]:
        raise AssertionError("Expected Directive 5 validation failure on 32x32 mask")
    err_data = _parse_text_json(bad_inpaint)
    if err_data["status_code"] != 422:
        raise AssertionError(f"Expected 422 from Directive 5 under -O, got {err_data}")


def test_mcp_full_blueprint_comic_director_inspect_and_export(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)

    # Create project + upsert two cast members ensuring merge semantics preserve earlier cast entries.
    proj_res = _call_tool(
        client,
        "create_project",
        {
            "slug": "mcp-showcase",
            "title": "MCP SHOWCASE",
            "render_mode": "bw_manga",
            "reading_direction": "rtl",
            "include_covers": True,
        },
    )
    assert proj_res["isError"] is False

    c1 = _call_tool(
        client,
        "upsert_cast",
        {
            "slug": "mcp-showcase",
            "profile_id": "kenji",
            "name": "Kenji",
            "canonical_hair_lock": "spiky black hair",
            "default_wardrobe": "dark trench coat",
        },
    )
    c2 = _call_tool(
        client,
        "upsert_cast",
        {
            "slug": "mcp-showcase",
            "profile_id": "ren",
            "name": "Ren",
            "canonical_hair_lock": "silver bob hair",
            "default_wardrobe": "black turtleneck and cropped vest",
        },
    )
    assert c1["isError"] is False and c2["isError"] is False

    summary = _parse_text_json(_call_tool(client, "get_project", {"slug": "mcp-showcase"}))["project"]
    assert set(summary["cast"].keys()) == {"kenji", "ren"}

    # Generate cast sheet on blueprint + visually inspect it.
    sheet_res = _call_tool(
        client,
        "render_cast_sheet",
        {"slug": "mcp-showcase", "profile_id": "kenji", "engine_id": "blueprint-local"},
    )
    assert sheet_res["isError"] is False
    sheet_path = _parse_text_json(sheet_res)["sheet_path"]
    sheet_img = _call_tool(
        client,
        "inspect_image",
        {"slug": "mcp-showcase", "rel_path": sheet_path, "max_dim": 512},
    )
    assert sheet_img["isError"] is False
    assert sheet_img["content"][1]["type"] == "image"
    decoded = Image.open(io.BytesIO(base64.b64decode(sheet_img["content"][1]["data"])))
    assert max(decoded.size) <= 512

    # Reject path traversal in inspect_image even under python -O.
    trav = _call_tool(client, "inspect_image", {"slug": "mcp-showcase", "rel_path": "../secret.png"})
    if not trav["isError"]:
        raise AssertionError("Expected path traversal rejection")

    # Author interior Page 2, render 2 takes for s1, switch back to take 1, composite, critic, inspect, export.
    _call_tool(
        client,
        "update_page_slots",
        {
            "slug": "mcp-showcase",
            "page_number": 2,
            "scene_header": "SUBWAY PLATFORM",
            "slots": {
                "s1": {
                    "panel_type": "character",
                    "character_profile_ids": ["kenji"],
                    "chunks": ["Kenji standing on subway stairs", "trench coat", "grim glare", "bw manga"],
                    "captions": [{"text": "MIDNIGHT.", "position": "top_left"}],
                }
            },
        },
    )
    r1 = _parse_text_json(
        _call_tool(
            client,
            "render_slot",
            {"slug": "mcp-showcase", "slot_id": "s1", "page_number": 2, "seed": 11},
        )
    )
    r2 = _parse_text_json(
        _call_tool(
            client,
            "render_slot",
            {"slug": "mcp-showcase", "slot_id": "s1", "page_number": 2, "seed": 22},
        )
    )
    assert r1["render"]["render_id"] != r2["render"]["render_id"]

    sw = _call_tool(
        client,
        "switch_take",
        {
            "slug": "mcp-showcase",
            "slot_id": "s1",
            "page_number": 2,
            "render_id": r1["render"]["render_id"],
        },
    )
    assert sw["isError"] is False

    comp = _call_tool(client, "composite_page", {"slug": "mcp-showcase", "page_number": 2})
    assert comp["isError"] is False
    comp_path = _parse_text_json(comp)["composite_path"]

    critic = _call_tool(
        client, "run_page_critic", {"slug": "mcp-showcase", "page_number": 2, "use_vlm": False}
    )
    assert critic["isError"] is False

    page_img = _call_tool(
        client,
        "inspect_image",
        {"slug": "mcp-showcase", "rel_path": comp_path, "max_dim": 640},
    )
    assert page_img["isError"] is False
    page_decoded = Image.open(io.BytesIO(base64.b64decode(page_img["content"][1]["data"])))
    assert page_decoded.height == 640

    for fmt in ("pdf", "cbz", "webtoon"):
        exp = _call_tool(client, "export_issue", {"slug": "mcp-showcase", "format": fmt})
        assert exp["isError"] is False

    # Agent-to-Director endpoints via MCP.
    dchat = _call_tool(
        client,
        "director_chat",
        {"slug": "mcp-showcase", "prompt": "Tighten pacing before Scene 2."},
    )
    assert dchat["isError"] is False
    dturn = _call_tool(
        client,
        "director_turn",
        {"slug": "mcp-showcase", "prompt": "List our current pages and cast."},
    )
    assert dturn["isError"] is False
    plans = _call_tool(client, "manage_plan", {"slug": "mcp-showcase", "action": "list"})
    assert plans["isError"] is False
    assert isinstance(_parse_text_json(plans)["plans"], list)


def test_mcp_stdio_loop_and_cli_parser(tmp_path: Path) -> None:
    parser = build_mcp_parser()
    parsed = parser.parse_args(["--url", "http://127.0.0.1:8090"])
    assert parsed.url == "http://127.0.0.1:8090"

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    server = build_mcp_server_for_app(app)

    stdin_buf = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_engines", "arguments": {}}}),
                "{bad json",
            ]
        )
        + "\n"
    )
    stdout_buf = io.StringIO()
    exit_code = asyncio.run(run_stdio_loop(server, stdin=stdin_buf, stdout=stdout_buf))
    assert exit_code == 0

    lines = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 3  # notification produced no line; bad json produced -32700
    assert lines[0]["id"] == 1
    assert lines[0]["result"]["serverInfo"]["name"] == "panelpress"
    engines_payload = json.loads(lines[1]["result"]["content"][0]["text"])
    assert engines_payload["engines"][0]["id"] == "blueprint-local"
    assert lines[2]["error"]["code"] == -32700


def test_field_test_fixes_probe_templates_async_cv_seeds_and_defaults(tmp_path: Path, monkeypatch: Any) -> None:
    dual_yaml = (
        "  - id: dual-tiiny\n"
        "    name: Dual Tiiny Pocket\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:18899\n"
        "    enabled: true\n"
        "  - id: guarded-gpu\n"
        "    name: Guarded GPU\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:17859\n"
        "    enabled: true\n"
        "    guard_policy:\n"
        "      headroom_url: http://127.0.0.1:17865/status\n"
        "      require_human_approval: true\n"
    )
    client = _make_studio_client(tmp_path, extra_engines_yaml=dual_yaml)
    _mock_guarded_gpu_online_and_eligible(client, monkeypatch)

    # 1. list_engines shows unknown hint before probe; list_engines(probe=true) and probe_engine refresh it.
    pre_engines = _parse_text_json(_call_tool(client, "list_engines", {}))
    if "hint" not in pre_engines:
        raise AssertionError(f"Expected unprobed hint in list_engines: {pre_engines}")
    probed = _parse_text_json(_call_tool(client, "list_engines", {"probe": True}))
    assert "hint" not in probed
    single_probe = _parse_text_json(_call_tool(client, "probe_engine", {"engine_id": "blueprint-local"}))
    assert single_probe["probe"]["online"] is True
    all_probe = _parse_text_json(_call_tool(client, "probe_engine", {}))
    assert all_probe["ok"] is True
    assert len(all_probe["probed"]) == 2

    # 2. list_templates exposes exact slots, roles, and floating inset flags.
    tpl_res = _parse_text_json(_call_tool(client, "list_templates", {}))
    assert "turning_point_4panel" in tpl_res["templates"]
    tp4 = tpl_res["templates"]["turning_point_4panel"]
    assert tp4["inset_slots"] == ["s4"]
    assert any(s["slot_id"] == "s4" and s["is_inset"] for s in tp4["slots"])

    # 3. Auto-select role='both' engine as default_writer_engine_id when omitted, while honoring explicit None.
    auto_proj = _parse_text_json(
        _call_tool(client, "create_project", {"slug": "auto-writer", "title": "Auto Writer"})
    )["project"]
    assert auto_proj["default_writer_engine_id"] == "dual-tiiny"
    explicit_none = client.post(
        "/api/projects",
        json={"slug": "no-writer", "title": "No Writer", "default_writer_engine_id": None},
    )
    assert explicit_none.status_code == 201
    assert explicit_none.json()["project"]["default_writer_engine_id"] is None

    # 4. Compact boxy robot auto-selects portrait layout even with canonical_hair_lock set.
    assert prefers_portrait_charsheet(
        name="Bolt",
        canonical_hair_lock="brushed brass plating, twin optical lenses",
        sheet_notes="palm-sized boxy maintenance robot with stubby legs",
    ) is True

    # 5. run_qa=False computes real non-zero CV metrics & distinct default seeds across slots/cast.
    _call_tool(
        client,
        "upsert_cast",
        {"slug": "auto-writer", "profile_id": "hero", "name": "Hero"},
    )
    _call_tool(
        client,
        "upsert_cast",
        {"slug": "auto-writer", "profile_id": "sidekick", "name": "Bolt", "sheet_notes": "boxy palm-sized robot"},
    )
    sh1 = _parse_text_json(
        _call_tool(client, "render_cast_sheet", {"slug": "auto-writer", "profile_id": "hero", "engine_id": "blueprint-local"})
    )
    sh2 = _parse_text_json(
        _call_tool(client, "render_cast_sheet", {"slug": "auto-writer", "profile_id": "sidekick", "engine_id": "blueprint-local"})
    )
    assert sh1["seed"] == 888201
    assert sh2["seed"] != sh1["seed"]

    _call_tool(
        client,
        "update_page_slots",
        {
            "slug": "auto-writer",
            "page_number": 1,
            "slots": {
                "s1": {"chunks": ["Hero standing", "coat", "calm", "ink"]},
                "s2": {"chunks": ["Bolt hovering", "brass", "curious", "ink"]},
            },
        },
    )
    rs1 = _parse_text_json(
        _call_tool(client, "render_slot", {"slug": "auto-writer", "slot_id": "s1", "page_number": 1, "engine_id": "blueprint-local"})
    )
    assert rs1["render"]["seed"] == 888201
    qa1 = rs1["render"]["qa_report"]
    assert qa1["vlm_mode"] == "deterministic_local"
    assert qa1["mean_luma"] > 0.0
    assert qa1["edge_energy"] > 0.0

    # 6. async_mode=True returns approval_needed immediately on guarded GPU without approval,
    #    and runs + completes cleanly via get_job_status on blueprint-local.
    async_blocked = _parse_text_json(
        _call_tool(
            client,
            "render_slot",
            {"slug": "auto-writer", "slot_id": "s2", "page_number": 1, "engine_id": "guarded-gpu", "async_mode": True},
        )
    )
    if async_blocked["status"] != "approval_needed":
        raise AssertionError(f"Expected synchronous approval_needed on guarded async render, got {async_blocked}")

    async_ok = _parse_text_json(
        _call_tool(
            client,
            "render_slot",
            {"slug": "auto-writer", "slot_id": "s2", "page_number": 1, "engine_id": "blueprint-local", "async_mode": True},
        )
    )
    assert async_ok["status"] == "running"
    job_id = async_ok["job_id"]
    final_job: dict[str, Any] = {}
    for _ in range(50):
        final_job = _parse_text_json(_call_tool(client, "get_job_status", {"job_id": job_id}))
        if final_job.get("status") != "running":
            break
        time.sleep(0.02)
    assert final_job["status"] == "completed"
    assert final_job["result"]["render"]["seed"] != rs1["render"]["seed"]
    assert final_job["result"]["render"]["qa_report"]["mean_luma"] > 0.0


def test_showrunner_turn_cancel_stops_active_turn_before_mutations(tmp_path: Path) -> None:
    writer_yaml = (
        "  - id: fake-writer\n"
        "    name: Fake Writer\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: mock-writer\n"
        "    enabled: true\n"
    )
    client = _make_studio_client(tmp_path, extra_engines_yaml=writer_yaml)
    client.post(
        "/api/projects",
        json={"slug": "cancel-sr", "title": "Cancel Test", "autonomy_level": 4, "default_writer_engine_id": "fake-writer"},
    )

    step1_started = threading.Event()
    allow_step1_return = threading.Event()

    class _SlowWriter:
        adapter_type = "lm_studio"

        def chat(self, engine: Any, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            step1_started.set()
            allow_step1_return.wait(timeout=5.0)
            return {
                "mode": "lm_studio",
                "model": "mock-writer",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "manage_character_profile",
                            "arguments": json.dumps(
                                {"action": "upsert", "profile_id": "should-not-apply", "name": "Ghost"}
                            ),
                        },
                    }
                ],
            }

    client.app.state.engine_registry.register_writer_adapter("lm_studio", _SlowWriter())

    out: dict[str, Any] = {}

    def _run() -> None:
        r = client.post(
            "/api/projects/cancel-sr/showrunner/turn",
            json={"prompt": "Create cast", "turn_id": "sr_cancel_test"},
        )
        out["status"] = r.status_code
        out["body"] = r.json()

    worker = threading.Thread(target=_run)
    worker.start()
    assert step1_started.wait(timeout=3.0)

    cancel_res = client.post("/api/projects/cancel-sr/showrunner/cancel", json={"turn_id": "sr_cancel_test"})
    assert cancel_res.status_code == 200
    assert cancel_res.json()["cancelled"] is True
    allow_step1_return.set()
    worker.join(timeout=5.0)

    assert out["status"] == 200, out.get("body")
    assert out["body"]["cancelled"] is True
    assert out["body"]["auto_applied"] is False
    assert "Stopped by director" in out["body"]["content"]
    assert "should-not-apply" not in out["body"]["project"]["cast"]


def test_mcp_tool_annotations_and_protocol_version_negotiation(tmp_path: Path) -> None:
    assert PROTOCOL_VERSION == "2025-03-26"
    assert SUPPORTED_PROTOCOL_VERSIONS == ("2025-03-26", "2024-11-05")
    assert len(MCP_TOOLS) == 81

    expected_annotations: dict[str, dict[str, bool]] = {
        "list_engines": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "probe_engine": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "list_templates": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "list_projects": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "get_project": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "create_project": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "load_sample_issue": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "director_chat": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "director_turn": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        "cancel_director_turn": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "manage_plan": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
        "manage_waivers": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
        "upsert_cast": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "render_cast_sheet": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "add_page": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "update_page_slots": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "render_slot": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "nudge_lettering": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "swap_slots": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "get_job_status": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "cancel_job": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "inpaint_slot": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "switch_take": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "composite_page": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "run_page_critic": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "auto_polish_page": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "inspect_image": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "inspect_page_panels": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "ask_vlm_about_image": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "export_issue": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "update_project": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "delete_project": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
        "delete_page": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
        "run_slot_qa": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "autofix_slot": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "lock_slot": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "crop_slot": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "lint_script": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "list_locations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "upsert_location": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "delete_location": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
        "render_location_sheet": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "get_chapter_outline": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "put_chapter_outline": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "get_chapter_continuity": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "put_chapter_continuity": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "start_chapter": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "get_chapter_status": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "pause_chapter": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "resume_chapter": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "greenlight_chapter": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "cancel_chapter": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
        "clone_chapter": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "get_playback_script": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "synthesize_playback": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "auto_cast_voices": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "upsert_worldbook_entry": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "update_authors_note": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "list_styles": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "get_craft_recipes": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "list_engine_models": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "apply_style_preset": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "render_page": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "preview_voice": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "compose_lyria_score": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "export_audio_drama": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "export_motion_comic_video": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "run_slot_shootout": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "promote_shootout_winner": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "script_to_storyboard": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "apply_slot_expression_preset": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "export_episode_reel": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "list_audio_catalog": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "get_project_diagnostics": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "auto_polish_issue": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "export_all_issue_formats": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "match_scene_tones": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "audit_dialogue_slop": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "plan_story_spine": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "audit_story_coherence": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
        "rewrite_dialogue_writers_room": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    }
    assert set(expected_annotations.keys()) == {t["name"] for t in MCP_TOOLS}

    client = _make_studio_client(tmp_path)
    listed = _rpc(client, "tools/list", req_id=101).json()["result"]["tools"]
    assert len(listed) == 81
    for tool in listed:
        ann = tool.get("annotations")
        assert isinstance(ann, dict), f"Missing annotations on {tool['name']}"
        assert set(ann.keys()) == {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
        assert all(isinstance(v, bool) for v in ann.values())
        assert ann == expected_annotations[tool["name"]]
        schema = tool.get("inputSchema")
        assert isinstance(schema, dict)
        assert schema.get("type") == "object"
        props = schema.get("properties")
        assert isinstance(props, dict)
        req = schema.get("required")
        if req is not None:
            assert isinstance(req, list)
            assert all(r in props for r in req), f"Missing required prop in {tool['name']}: {req}"

    for requested, expected in (
        ("2024-11-05", "2024-11-05"),
        ("2025-03-26", "2025-03-26"),
        ("9999-01-01", "2025-03-26"),
    ):
        resp = _rpc(client, "initialize", {"protocolVersion": requested}, req_id=102)
        assert resp.status_code == 200
        assert resp.json()["result"]["protocolVersion"] == expected

    omitted = _rpc(client, "initialize", {}, req_id=103)
    assert omitted.status_code == 200
    assert omitted.json()["result"]["protocolVersion"] == "2025-03-26"


def test_mcp_origin_validation(tmp_path: Path, monkeypatch: Any) -> None:
    client = _make_studio_client(tmp_path)
    ping_body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}

    # Absent or blank Origin allowed on GET/POST/DELETE.
    assert client.get("/mcp").status_code == 200
    assert client.post("/mcp", json=ping_body).status_code == 200
    assert client.post("/mcp", json=ping_body, headers={"Origin": ""}).status_code == 200
    assert client.delete("/mcp").status_code == 204

    # Localhost, loopback, IPv6 loopback, private LAN, CGNAT, and .local mDNS allowed.
    cgnat_host = ".".join(map(str, (100, 64, 12, 34)))
    allowed_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:8090",
        "http://[::1]:5173",
        "http://192.168.1.50:8090",
        "http://10.0.0.12:3000",
        f"http://{cgnat_host}:8090",
        "http://studio-box.local:8090",
    ]
    for origin in allowed_origins:
        assert client.get("/mcp", headers={"Origin": origin}).status_code == 200, origin
        assert client.post("/mcp", json=ping_body, headers={"Origin": origin}).status_code == 200, origin
        assert client.delete("/mcp", headers={"Origin": origin}).status_code == 204, origin

    # Same-host via Host or X-Forwarded-Host allowed.
    assert (
        client.post(
            "/mcp",
            json=ping_body,
            headers={"Origin": "https://studio.example:8443", "Host": "studio.example:8443"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/mcp",
            json=ping_body,
            headers={"Origin": "https://proxy.example", "X-Forwarded-Host": "proxy.example"},
        ).status_code
        == 200
    )

    # Untrusted cross-site, null, non-http, and unspecified 0.0.0.0 origins rejected with 403.
    rejected_origins = [
        "null",
        "https://evil.example",
        "http://evil.example:8090",
        "ftp://localhost:8090",
        "javascript:alert(1)",
        "http://0.0.0.0:8090",
    ]
    for origin in rejected_origins:
        g = client.get("/mcp", headers={"Origin": origin})
        p = client.post("/mcp", json=ping_body, headers={"Origin": origin})
        d = client.delete("/mcp", headers={"Origin": origin})
        assert g.status_code == 403 and g.json() == {"detail": "Untrusted MCP Origin"}, origin
        assert p.status_code == 403 and p.json() == {"detail": "Untrusted MCP Origin"}, origin
        assert d.status_code == 403 and d.json() == {"detail": "Untrusted MCP Origin"}, origin

    # PANELPRESS_ALLOWED_ORIGINS allows explicitly configured remote origin.
    monkeypatch.setenv("PANELPRESS_ALLOWED_ORIGINS", "https://trusted.example/, https://other.example")
    assert (
        client.post("/mcp", json=ping_body, headers={"Origin": "https://trusted.example"}).status_code
        == 200
    )
    assert (
        client.post("/mcp", json=ping_body, headers={"Origin": "https://evil.example"}).status_code
        == 403
    )


def test_mcp_session_id_lifecycle(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)

    # Unknown or empty/whitespace session IDs return 404 across GET, POST, DELETE.
    for bad_sid in ("", "   ", "nonexistent-session-id"):
        for resp in (
            client.get("/mcp", headers={"Mcp-Session-Id": bad_sid}),
            client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers={"Mcp-Session-Id": bad_sid}),
            client.delete("/mcp", headers={"Mcp-Session-Id": bad_sid}),
        ):
            assert resp.status_code == 404
            assert resp.json()["error"]["code"] == -32001

    # initialize mints Mcp-Session-Id header.
    init_resp = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
    )
    assert init_resp.status_code == 200
    sid = init_resp.headers.get("mcp-session-id")
    assert sid and len(sid) >= 16

    # Reusing valid session ID on POST and GET echoes it and refreshes LRU timestamp.
    first_ts = client.app.state.mcp_sessions[sid]
    time.sleep(0.01)
    ping_resp = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "ping"},
        headers={"Mcp-Session-Id": sid},
    )
    assert ping_resp.status_code == 200
    assert ping_resp.headers.get("mcp-session-id") == sid
    assert client.app.state.mcp_sessions[sid] > first_ts

    disc_resp = client.get("/mcp", headers={"Mcp-Session-Id": sid})
    assert disc_resp.status_code == 200
    assert disc_resp.headers.get("mcp-session-id") == sid
    assert disc_resp.json()["ok"] is True

    # DELETE closes the session; subsequent POST/GET/DELETE with that ID return 404.
    del_resp = client.delete("/mcp", headers={"Mcp-Session-Id": sid})
    assert del_resp.status_code == 204
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "ping"}, headers={"Mcp-Session-Id": sid}).status_code == 404
    assert client.get("/mcp", headers={"Mcp-Session-Id": sid}).status_code == 404
    assert client.delete("/mcp", headers={"Mcp-Session-Id": sid}).status_code == 404

    # Stateless calls without Mcp-Session-Id continue working.
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 4, "method": "ping"}).status_code == 200
    assert client.get("/mcp").status_code == 200
    assert client.delete("/mcp").status_code == 204

    # Session cap (1024) evicts oldest-touched session, keeping recently touched active session.
    keep_sid = client.post("/mcp", json={"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}).headers["mcp-session-id"]
    other_sids: list[str] = []
    for i in range(1023):
        s = client.post("/mcp", json={"jsonrpc": "2.0", "id": 100 + i, "method": "initialize", "params": {}}).headers["mcp-session-id"]
        other_sids.append(s)
    # Touch keep_sid so other_sids[0] is now oldest.
    time.sleep(0.005)
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 9999, "method": "ping"}, headers={"Mcp-Session-Id": keep_sid}).status_code == 200
    newest_sid = client.post("/mcp", json={"jsonrpc": "2.0", "id": 10000, "method": "initialize", "params": {}}).headers["mcp-session-id"]
    assert len(client.app.state.mcp_sessions) == 1024
    assert other_sids[0] not in client.app.state.mcp_sessions
    assert keep_sid in client.app.state.mcp_sessions
    assert newest_sid in client.app.state.mcp_sessions


def test_mcp_pooled_async_client_reused_and_loop_safe(tmp_path: Path) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )

    # build_mcp_server_for_app caches the shared PanelPressMCPServer on app.state.
    s1 = build_mcp_server_for_app(app)
    s2 = build_mcp_server_for_app(app)
    assert s1 is s2

    factory_calls = 0

    def _counting_factory() -> httpx.AsyncClient:
        nonlocal factory_calls
        factory_calls += 1
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://panelpress.local",
            headers=AGENT_HEADERS,
            timeout=60.0,
        )

    pooled_server = PanelPressMCPServer(_counting_factory)

    async def _run_batch() -> None:
        r1 = await pooled_server.call_tool("list_engines", {})
        r2 = await pooled_server.call_tool("list_projects", {})
        r3 = await pooled_server.call_tool("list_templates", {})
        assert r1["isError"] is False
        assert r2["isError"] is False
        assert r3["isError"] is False
        assert factory_calls == 1
        await pooled_server.aclose()

    asyncio.run(_run_batch())
    assert factory_calls == 1

    # Calling again in a brand new asyncio.run event loop replaces stale/closed client cleanly.
    async def _run_second_loop() -> None:
        r = await pooled_server.call_tool("list_engines", {})
        assert r["isError"] is False
        await pooled_server.aclose()

    asyncio.run(_run_second_loop())
    assert factory_calls == 2


def test_mcp_upsert_cast_uses_atomic_put_and_preserves_sheet_paths(tmp_path: Path) -> None:
    recorded: list[tuple[str, str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded.append((request.method, request.url.path, body))
        if request.method == "PUT" and request.url.path == "/api/projects/demo-slug/cast/hero":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "profile_id": "hero",
                    "cast_member": {
                        "id": "hero",
                        "name": body["name"],
                        "canonical_hair_lock": body.get("canonical_hair_lock", "silver bob"),
                        "default_wardrobe": body.get("default_wardrobe", ""),
                        "sheet_paths": ["cast/hero_sheet_ren_1.png"],
                    },
                },
            )
        return httpx.Response(404, json={"detail": f"Unexpected {request.method} {request.url.path}"})

    server = PanelPressMCPServer(
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            base_url="http://panelpress.local",
            headers=AGENT_HEADERS,
        )
    )

    async def _invoke() -> dict[str, Any]:
        try:
            return await server.call_tool(
                "upsert_cast",
                {
                    "slug": "demo-slug",
                    "profile_id": "hero",
                    "name": "Nova Lin",
                    "default_wardrobe": "crimson flight jacket",
                },
            )
        finally:
            await server.aclose()

    res = asyncio.run(_invoke())
    assert res["isError"] is False
    payload = _parse_text_json(res)
    assert payload == {
        "ok": True,
        "profile_id": "hero",
        "member": {
            "id": "hero",
            "name": "Nova Lin",
            "canonical_hair_lock": "silver bob",
            "default_wardrobe": "crimson flight jacket",
            "sheet_paths": ["cast/hero_sheet_ren_1.png"],
        },
    }
    assert recorded == [
        (
            "PUT",
            "/api/projects/demo-slug/cast/hero",
            {"name": "Nova Lin", "default_wardrobe": "crimson flight jacket"},
        )
    ]

    # End-to-end integration against PUT /api/projects/{slug}/cast/{profile_id}:
    # upsert -> render_cast_sheet -> upsert update preserves sheet_paths.
    client = _make_studio_client(tmp_path)
    created = _call_tool(client, "create_project", {"slug": "cast-put-e2e", "title": "Cast PUT E2E"})
    assert created["isError"] is False
    c_init = _call_tool(
        client,
        "upsert_cast",
        {
            "slug": "cast-put-e2e",
            "profile_id": "nova",
            "name": "Nova",
            "canonical_hair_lock": "silver bob",
        },
    )
    assert c_init["isError"] is False
    sh = _parse_text_json(
        _call_tool(
            client,
            "render_cast_sheet",
            {"slug": "cast-put-e2e", "profile_id": "nova", "engine_id": "blueprint-local"},
        )
    )
    sheet_path = sh["sheet_path"]
    c_upd = _parse_text_json(
        _call_tool(
            client,
            "upsert_cast",
            {
                "slug": "cast-put-e2e",
                "profile_id": "nova",
                "name": "Nova Lin",
                "default_wardrobe": "navy flight jacket",
            },
        )
    )
    assert c_upd["ok"] is True
    assert c_upd["profile_id"] == "nova"
    assert c_upd["member"]["name"] == "Nova Lin"
    assert c_upd["member"]["canonical_hair_lock"] == "silver bob"
    assert c_upd["member"]["default_wardrobe"] == "navy flight jacket"
    assert sheet_path in c_upd["member"]["sheet_paths"]


def test_mcp_m2_async_mode_schemas_cancel_job_and_cancel_director_turn(tmp_path: Path) -> None:
    tools_by_name = {t["name"]: t for t in MCP_TOOLS}
    for tname in ("inpaint_slot", "render_cast_sheet"):
        async_prop = tools_by_name[tname]["inputSchema"]["properties"]["async_mode"]
        assert async_prop["type"] == "boolean"
        assert async_prop["default"] is False

    recorded: list[tuple[str, str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/api/projects/demo/slots/s1/inpaint":
            return httpx.Response(
                202,
                json={"ok": True, "status": "running", "job_id": "ijob_123", "poll_url": "/api/jobs/ijob_123"},
            )
        if request.method == "POST" and request.url.path == "/api/projects/demo/cast/hero/sheet":
            return httpx.Response(
                202,
                json={"ok": True, "status": "running", "job_id": "cjob_456", "poll_url": "/api/jobs/cjob_456"},
            )
        if request.method == "DELETE" and request.url.path == "/api/jobs/ijob_123":
            return httpx.Response(
                200,
                json={"ok": True, "job_id": "ijob_123", "status": "cancelled", "cancelled": True, "cancelled_streams": 0},
            )
        if request.method == "POST" and request.url.path == "/api/projects/demo/showrunner/cancel":
            return httpx.Response(200, json={"ok": True, "cancelled": True, "cancelled_count": 1})
        return httpx.Response(404, json={"detail": "not found"})

    server = PanelPressMCPServer(
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            base_url="http://panelpress.local",
            headers=AGENT_HEADERS,
        )
    )

    async def _run_calls() -> None:
        try:
            inp = await server.call_tool(
                "inpaint_slot",
                {"slug": "demo", "slot_id": "s1", "mask_b64": "AAAA", "async_mode": True},
            )
            assert inp["isError"] is False
            assert _parse_text_json(inp)["job_id"] == "ijob_123"

            cs = await server.call_tool(
                "render_cast_sheet",
                {"slug": "demo", "profile_id": "hero", "async_mode": True},
            )
            assert cs["isError"] is False
            assert _parse_text_json(cs)["job_id"] == "cjob_456"

            cj = await server.call_tool("cancel_job", {"job_id": "ijob_123"})
            assert cj["isError"] is False
            assert _parse_text_json(cj)["cancelled"] is True

            bad_empty = await server.call_tool("cancel_job", {"job_id": "   "})
            assert bad_empty["isError"] is True
            bad_trav = await server.call_tool("cancel_job", {"job_id": "../secret"})
            assert bad_trav["isError"] is True

            cd1 = await server.call_tool("cancel_director_turn", {"slug": "demo", "turn_id": "turn_99"})
            assert cd1["isError"] is False
            assert _parse_text_json(cd1)["cancelled"] is True

            cd2 = await server.call_tool("cancel_director_turn", {"slug": "demo"})
            assert cd2["isError"] is False
        finally:
            await server.aclose()

    asyncio.run(_run_calls())
    assert recorded == [
        ("POST", "/api/projects/demo/slots/s1/inpaint", {"mask_b64": "AAAA", "async_mode": True}),
        ("POST", "/api/projects/demo/cast/hero/sheet", {"generate": True, "async_mode": True}),
        ("DELETE", "/api/jobs/ijob_123", {}),
        ("POST", "/api/projects/demo/showrunner/cancel", {"turn_id": "turn_99"}),
        ("POST", "/api/projects/demo/showrunner/cancel", {}),
    ]

    # Also verify cancel_director_turn against live FastAPI showrunner cancel route.
    client = _make_studio_client(tmp_path)
    _call_tool(client, "create_project", {"slug": "cancel-mcp", "title": "Cancel MCP"})
    live_cd = _parse_text_json(
        _call_tool(client, "cancel_director_turn", {"slug": "cancel-mcp", "turn_id": "missing_turn"})
    )
    assert live_cd["ok"] is True
    assert live_cd["cancelled"] is False


def test_mcp_m3_studio_parity_dispatch_and_strict_delete_page() -> None:
    recorded: list[tuple[str, str, dict[str, Any]]] = []
    heavy_proj = {"slug": "demo", "title": "Demo Title", "pages": [{"page_number": 1, "template_id": "turning_point_4panel", "slots": {}}]}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        q = dict(request.url.params)
        recorded.append((request.method, request.url.path, {"body": body, "query": q}))
        path = request.url.path
        if request.method == "PATCH" and path == "/api/projects/demo":
            return httpx.Response(200, json={"ok": True, "project": heavy_proj})
        if request.method == "DELETE" and path == "/api/projects/demo":
            return httpx.Response(200, json={"ok": True, "deleted_slug": "demo"})
        if request.method == "DELETE" and path == "/api/projects/demo/pages/2":
            return httpx.Response(200, json={"ok": True, "deleted_page": 2, "project": heavy_proj})
        if request.method == "POST" and path == "/api/projects/demo/slots/s1/qa":
            return httpx.Response(200, json={"ok": True, "qa_report": {"passed": True}, "project": heavy_proj})
        if request.method == "POST" and path == "/api/projects/demo/slots/s1/autofix":
            return httpx.Response(200, json={"ok": True, "fixed": True, "project": heavy_proj})
        if request.method == "POST" and path == "/api/projects/demo/slots/s1/lock":
            return httpx.Response(200, json={"ok": True, "page_number": 1, "slot": {"slot_id": "s1", "locked": True}})
        if request.method == "POST" and path == "/api/projects/demo/slots/s1/crop":
            return httpx.Response(200, json={"ok": True, "crop_512_path": "crops/r1_crop_512.png"})
        if request.method == "POST" and path == "/api/projects/demo/script/lint":
            return httpx.Response(200, json={"ok": True, "report": {"passed": True}, "project": heavy_proj})
        if request.method == "GET" and path == "/api/projects/demo/locations":
            return httpx.Response(200, json={"ok": True, "slug": "demo", "locations": {}})
        if request.method == "POST" and path == "/api/projects/demo/locations":
            return httpx.Response(200, json={"ok": True, "location": {"id": "lab", "name": "Lab"}, "project": heavy_proj})
        if request.method == "DELETE" and path == "/api/projects/demo/locations/lab":
            return httpx.Response(200, json={"ok": True, "deleted_location_id": "lab", "project": heavy_proj})
        if request.method == "POST" and path == "/api/projects/demo/locations/lab/sheet":
            return httpx.Response(202, json={"ok": True, "status": "running", "job_id": "ljob_1", "project": heavy_proj})
        if request.method == "GET" and path == "/api/projects/demo/chapter/outline":
            return httpx.Response(200, json={"ok": True, "chapter_outline": []})
        if request.method == "PUT" and path == "/api/projects/demo/chapter/outline":
            return httpx.Response(200, json={"ok": True, "chapter_outline": body["scenes"], "project": heavy_proj})
        if request.method == "GET" and path == "/api/projects/demo/chapter/continuity":
            return httpx.Response(200, json={"ok": True, "continuity": {"weather": "rain"}})
        if request.method == "PUT" and path == "/api/projects/demo/chapter/continuity":
            return httpx.Response(200, json={"ok": True, "continuity": {"weather": "fog"}, "project": heavy_proj})
        if request.method == "POST" and path == "/api/projects/demo/chapter/start":
            return httpx.Response(200, json={"ok": True, "job": {"job_id": "chjob_1", "status": "running"}})
        if request.method == "GET" and path == "/api/projects/demo/chapter/status":
            return httpx.Response(200, json={"ok": True, "job": {"job_id": "chjob_1", "status": "running"}})
        if request.method == "POST" and path == "/api/projects/demo/chapter/pause":
            return httpx.Response(200, json={"ok": True, "job": {"status": "paused"}})
        if request.method == "POST" and path == "/api/projects/demo/chapter/resume":
            return httpx.Response(200, json={"ok": True, "job": {"status": "running"}})
        if request.method == "POST" and path == "/api/projects/demo/chapter/greenlight":
            return httpx.Response(200, json={"ok": True, "job": {"status": "running"}})
        if request.method == "POST" and path == "/api/projects/demo/chapter/cancel":
            return httpx.Response(200, json={"ok": True, "job": {"status": "cancelled"}})
        if request.method == "POST" and path == "/api/projects/demo/clone-chapter":
            return httpx.Response(201, json={"ok": True, "project": {**heavy_proj, "slug": "demo-ch2"}})
        if request.method == "GET" and path == "/api/projects/demo/playback/script":
            return httpx.Response(200, json={"ok": True, "beats": [{"beat_id": "b1"}]})
        if request.method == "POST" and path == "/api/projects/demo/playback/synthesize":
            return httpx.Response(200, json={"ok": True, "beat_id": "b1"})
        if request.method == "POST" and path == "/api/projects/demo/playback/auto-cast-voices":
            return httpx.Response(200, json={"ok": True, "updated": 1, "project": heavy_proj})
        return httpx.Response(404, json={"detail": f"Unhandled {request.method} {path}"})

    server = PanelPressMCPServer(
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            base_url="http://panelpress.local",
            headers=AGENT_HEADERS,
        )
    )

    async def _run_all() -> None:
        try:
            # Strict delete_page validation: 0, -1, True, "1" MUST fail without hitting HTTP.
            for bad_page in (0, -1, True, "1", None):
                bad_res = await server.call_tool("delete_page", {"slug": "demo", "page_number": bad_page})
                assert bad_res["isError"] is True
                assert "integer >= 1" in _parse_text_json(bad_res)["error"]

            # Path traversal identifier guards.
            for bad_tool, bad_args in (
                ("run_slot_qa", {"slug": "demo", "slot_id": "../s1"}),
                ("autofix_slot", {"slug": "demo", "slot_id": "a/b"}),
                ("lock_slot", {"slug": "demo", "slot_id": ""}),
                ("crop_slot", {"slug": "demo", "slot_id": ".."}),
                ("delete_location", {"slug": "demo", "location_id": "../loc"}),
                ("render_location_sheet", {"slug": "demo", "location_id": "a\\b"}),
            ):
                res = await server.call_tool(bad_tool, bad_args)
                assert res["isError"] is True

            assert len(recorded) == 0

            # Exercise all 26 tools.
            upd = _parse_text_json(await server.call_tool("update_project", {"slug": "demo", "title": "Updated", "default_writer_engine_id": None}))
            assert "cast" in upd["project"] and "exports" in upd["project"]  # summarized project

            dp = _parse_text_json(await server.call_tool("delete_page", {"slug": "demo", "page_number": 2}))
            assert dp == {"ok": True, "deleted_page": 2}

            qa = _parse_text_json(await server.call_tool("run_slot_qa", {"slug": "demo", "slot_id": "s1", "use_vlm": False}))
            assert "project" not in qa and qa["qa_report"]["passed"] is True

            af = _parse_text_json(await server.call_tool("autofix_slot", {"slug": "demo", "slot_id": "s1"}))
            assert "project" not in af and af["fixed"] is True

            lk = _parse_text_json(await server.call_tool("lock_slot", {"slug": "demo", "slot_id": "s1", "locked": True}))
            assert lk["slot"]["locked"] is True

            cr = _parse_text_json(await server.call_tool("crop_slot", {"slug": "demo", "slot_id": "s1", "crop_center": [0.4, 0.3]}))
            assert cr["crop_512_path"] == "crops/r1_crop_512.png"

            ls = _parse_text_json(await server.call_tool("lint_script", {"slug": "demo", "auto_clean": True}))
            assert "project" not in ls and ls["report"]["passed"] is True

            assert _parse_text_json(await server.call_tool("list_locations", {"slug": "demo"}))["ok"] is True

            ul = _parse_text_json(await server.call_tool("upsert_location", {"slug": "demo", "name": "Lab"}))
            assert "project" not in ul and ul["location"]["id"] == "lab"

            rls = _parse_text_json(await server.call_tool("render_location_sheet", {"slug": "demo", "location_id": "lab", "async_mode": True}))
            assert "project" not in rls and rls["job_id"] == "ljob_1"

            dl = _parse_text_json(await server.call_tool("delete_location", {"slug": "demo", "location_id": "lab"}))
            assert "project" not in dl and dl["deleted_location_id"] == "lab"

            assert _parse_text_json(await server.call_tool("get_chapter_outline", {"slug": "demo"}))["ok"] is True
            po = _parse_text_json(await server.call_tool("put_chapter_outline", {"slug": "demo", "scenes": [{"title": "Intro", "page_start": 1, "page_end": 1}]}))
            assert "project" not in po and len(po["chapter_outline"]) == 1

            assert _parse_text_json(await server.call_tool("get_chapter_continuity", {"slug": "demo"}))["continuity"]["weather"] == "rain"
            pc = _parse_text_json(await server.call_tool("put_chapter_continuity", {"slug": "demo", "weather": "fog"}))
            assert "project" not in pc and pc["continuity"]["weather"] == "fog"

            assert _parse_text_json(await server.call_tool("start_chapter", {"slug": "demo", "greenlight_checkpoint": True}))["job"]["job_id"] == "chjob_1"
            assert _parse_text_json(await server.call_tool("get_chapter_status", {"slug": "demo"}))["job"]["status"] == "running"
            assert _parse_text_json(await server.call_tool("pause_chapter", {"slug": "demo"}))["job"]["status"] == "paused"
            assert _parse_text_json(await server.call_tool("resume_chapter", {"slug": "demo"}))["job"]["status"] == "running"
            assert _parse_text_json(await server.call_tool("greenlight_chapter", {"slug": "demo"}))["job"]["status"] == "running"
            assert _parse_text_json(await server.call_tool("cancel_chapter", {"slug": "demo"}))["job"]["status"] == "cancelled"

            cc = _parse_text_json(await server.call_tool("clone_chapter", {"slug": "demo", "new_slug": "demo-ch2"}))
            assert cc["project"]["slug"] == "demo-ch2" and "exports" in cc["project"]

            ps = _parse_text_json(await server.call_tool("get_playback_script", {"slug": "demo", "voice_mode": "single", "start_page": 2}))
            assert ps["beats"][0]["beat_id"] == "b1"

            sp = _parse_text_json(await server.call_tool("synthesize_playback", {"slug": "demo", "beat_id": "b1"}))
            assert sp["beat_id"] == "b1"

            ac = _parse_text_json(await server.call_tool("auto_cast_voices", {"slug": "demo", "overwrite": True}))
            assert "project" not in ac and ac["updated"] == 1

            del_proj = _parse_text_json(await server.call_tool("delete_project", {"slug": "demo"}))
            assert del_proj == {"ok": True, "deleted_slug": "demo"}
        finally:
            await server.aclose()

    asyncio.run(_run_all())
    assert len(recorded) == 26
    assert recorded[0][0] == "PATCH" and recorded[0][1] == "/api/projects/demo"
    assert recorded[0][2]["body"] == {"title": "Updated", "default_writer_engine_id": None}
    assert recorded[22][0] == "GET" and recorded[22][2]["query"] == {"voice_mode": "single", "start_page": "2"}


def test_mcp_m3_end_to_end_studio_parity_flows(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    _call_tool(client, "create_project", {"slug": "m3-e2e", "title": "M3 E2E", "page_count": 2})

    upd = _parse_text_json(
        _call_tool(client, "update_project", {"slug": "m3-e2e", "subtitle": "Act I", "reading_direction": "rtl"})
    )
    assert upd["ok"] is True
    assert upd["project"]["subtitle"] == "Act I"
    assert upd["project"]["reading_direction"] == "rtl"

    # Locations Bible + async location sheet + delete_location.
    loc = _parse_text_json(
        _call_tool(
            client,
            "upsert_location",
            {
                "slug": "m3-e2e",
                "id": "metro-hub",
                "name": "Metro Hub",
                "visual_description": "Rain-slick underground concourse",
                "lighting_mood": "cyan neon",
            },
        )
    )
    assert "project" not in loc and loc["location"]["id"] == "metro-hub"
    locs = _parse_text_json(_call_tool(client, "list_locations", {"slug": "m3-e2e"}))
    assert "metro-hub" in locs["locations"]

    loc_job = _parse_text_json(
        _call_tool(
            client,
            "render_location_sheet",
            {"slug": "m3-e2e", "location_id": "metro-hub", "engine_id": "blueprint-local", "async_mode": True},
        )
    )
    assert loc_job["status"] == "running"
    for _ in range(50):
        st = _parse_text_json(_call_tool(client, "get_job_status", {"job_id": loc_job["job_id"]}))
        if st.get("status") != "running":
            break
        time.sleep(0.02)
    assert st["status"] == "completed"

    # Chapter outline + continuity + clone_chapter + lint_script.
    out_res = _parse_text_json(
        _call_tool(
            client,
            "put_chapter_outline",
            {"slug": "m3-e2e", "scenes": [{"title": "Opening", "page_start": 1, "page_end": 2, "location_id": "metro-hub"}]},
        )
    )
    assert len(out_res["chapter_outline"]) == 1
    assert len(_parse_text_json(_call_tool(client, "get_chapter_outline", {"slug": "m3-e2e"}))["chapter_outline"]) == 1

    cont_res = _parse_text_json(
        _call_tool(
            client,
            "put_chapter_continuity",
            {"slug": "m3-e2e", "current_time_of_day": "midnight", "weather": "storm", "active_location_id": "metro-hub"},
        )
    )
    assert cont_res["continuity"]["weather"] == "storm"
    assert _parse_text_json(_call_tool(client, "get_chapter_continuity", {"slug": "m3-e2e"}))["continuity"]["current_time_of_day"] == "midnight"

    _call_tool(
        client,
        "update_page_slots",
        {
            "slug": "m3-e2e",
            "page_number": 1,
            "slots": {
                "s1": {
                    "chunks": ["Courier waiting", "raincoat", "neon cyan", "ink"],
                    "balloons": [{"speaker": "Courier", "text": "Signal acquired."}],
                }
            },
        },
    )
    lint_res = _parse_text_json(_call_tool(client, "lint_script", {"slug": "m3-e2e"}))
    assert "project" not in lint_res and "report" in lint_res

    # Render slot, QA, autofix, crop, lock, and delete_page(2).
    ren = _parse_text_json(
        _call_tool(client, "render_slot", {"slug": "m3-e2e", "slot_id": "s1", "page_number": 1, "engine_id": "blueprint-local"})
    )
    assert ren["ok"] is True
    qa = _parse_text_json(
        _call_tool(client, "run_slot_qa", {"slug": "m3-e2e", "slot_id": "s1", "page_number": 1, "use_vlm": False})
    )
    assert "project" not in qa and "qa_report" in qa
    crop = _parse_text_json(
        _call_tool(client, "crop_slot", {"slug": "m3-e2e", "slot_id": "s1", "page_number": 1, "crop_center": [0.5, 0.5]})
    )
    assert crop["ok"] is True
    lock_schema = next(t for t in MCP_TOOLS if t["name"] == "lock_slot")["inputSchema"]["properties"]
    assert lock_schema["approval_state"]["enum"] == ["draft", "approved"]

    lock = _parse_text_json(
        _call_tool(
            client,
            "lock_slot",
            {"slug": "m3-e2e", "slot_id": "s1", "page_number": 1, "locked": True, "approval_state": "approved"},
        )
    )
    assert lock["slot"]["locked"] is True
    assert lock["slot"]["approval_state"] == "approved"

    lock_draft = _parse_text_json(
        _call_tool(
            client,
            "lock_slot",
            {"slug": "m3-e2e", "slot_id": "s1", "page_number": 1, "locked": True, "approval_state": "draft"},
        )
    )
    assert lock_draft["slot"]["locked"] is True
    assert lock_draft["slot"]["approval_state"] == "draft"

    dp = _parse_text_json(_call_tool(client, "delete_page", {"slug": "m3-e2e", "page_number": 2}))
    assert "project" not in dp and dp["deleted_page"] == 2

    # Audio playback script + synthesize + auto_cast_voices.
    _call_tool(client, "upsert_cast", {"slug": "m3-e2e", "profile_id": "courier", "name": "Courier"})
    ac = _parse_text_json(_call_tool(client, "auto_cast_voices", {"slug": "m3-e2e"}))
    assert "project" not in ac and ac["ok"] is True
    script = _parse_text_json(_call_tool(client, "get_playback_script", {"slug": "m3-e2e"}))
    assert len(script["beats"]) >= 1
    synth = _parse_text_json(
        _call_tool(client, "synthesize_playback", {"slug": "m3-e2e", "beat_id": script["beats"][0]["beat_id"]})
    )
    assert synth["ok"] is True

    # Clone chapter & delete location.
    cloned = _parse_text_json(_call_tool(client, "clone_chapter", {"slug": "m3-e2e", "new_slug": "m3-e2e-ch2"}))
    assert cloned["project"]["slug"] == "m3-e2e-ch2"
    del_loc = _parse_text_json(_call_tool(client, "delete_location", {"slug": "m3-e2e", "location_id": "metro-hub"}))
    assert "project" not in del_loc and del_loc["deleted_location_id"] == "metro-hub"

    # Chapter status check & delete_project (if DELETE /api/projects/{slug} is wired).
    ch_st = _parse_text_json(_call_tool(client, "get_chapter_status", {"slug": "m3-e2e"}))
    assert ch_st["ok"] is True

    del_p = _parse_text_json(_call_tool(client, "delete_project", {"slug": "m3-e2e-ch2"}))
    assert del_p == {"ok": True, "deleted_slug": "m3-e2e-ch2"}


def test_mcp_client_forwards_api_token_dynamically(monkeypatch: Any) -> None:
    seen_auth: list[str | None] = []
    probe_app = FastAPI()

    @probe_app.get("/api/projects")
    def _echo_projects(request: Request) -> dict[str, Any]:
        seen_auth.append(request.headers.get("authorization"))
        return {"ok": True, "projects": []}

    # 1. Unset / whitespace-only -> no Authorization header sent.
    monkeypatch.delenv("PANELPRESS_API_TOKEN", raising=False)
    app_server = build_mcp_server_for_app(probe_app)
    url_server_unset = build_mcp_server_for_url("http://127.0.0.1:8090")

    async def _check() -> None:
        try:
            r1 = await app_server.call_tool("list_projects", {})
            assert r1["isError"] is False
            uc1 = await url_server_unset._get_client()
            req1 = uc1.build_request("GET", "/api/projects", headers=AGENT_HEADERS)
            assert "authorization" not in {k.lower() for k in req1.headers}

            # Blank token -> still omitted.
            monkeypatch.setenv("PANELPRESS_API_TOKEN", "   ")
            r2 = await app_server.call_tool("list_projects", {})
            assert r2["isError"] is False

            # Set token -> Authorization: Bearer <token> forwarded on both app & url clients.
            monkeypatch.setenv("PANELPRESS_API_TOKEN", "secret-token-1")
            r3 = await app_server.call_tool("list_projects", {})
            assert r3["isError"] is False

            url_server_tok = build_mcp_server_for_url("http://127.0.0.1:8090")
            try:
                uc2 = await url_server_tok._get_client()
                req2 = uc2.build_request("GET", "/api/projects", headers=AGENT_HEADERS)
                assert req2.headers.get("Authorization") == "Bearer secret-token-1"
            finally:
                await url_server_tok.aclose()

            # Dynamic change on cached app_server updates pooled client cleanly.
            monkeypatch.setenv("PANELPRESS_API_TOKEN", "secret-token-2")
            r4 = await app_server.call_tool("list_projects", {})
            assert r4["isError"] is False

            # Clearing token removes Authorization header on subsequent calls.
            monkeypatch.delenv("PANELPRESS_API_TOKEN", raising=False)
            r5 = await app_server.call_tool("list_projects", {})
            assert r5["isError"] is False
        finally:
            await url_server_unset.aclose()
            await app_server.aclose()

    asyncio.run(_check())
    assert seen_auth == [None, None, "Bearer secret-token-1", "Bearer secret-token-2", None]
    assert "Authorization" not in AGENT_HEADERS
    assert "authorization" not in {k.lower() for k in AGENT_HEADERS}


def test_writers_room_rest_and_mcp_slop_audit_rewrite_and_fingerprints(
    tmp_path: Path, monkeypatch: Any
) -> None:
    writer_yaml = (
        "  - id: fake-writer\n"
        "    name: Fake Writer\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: mock-writer\n"
        "    enabled: true\n"
    )
    client = _make_studio_client(tmp_path)
    assert (
        client.post(
            "/api/projects",
            json={"slug": "wr-rest-mcp", "title": "Writers Room Test", "page_count": 1},
        ).status_code
        == 201
    )

    # 1. MCP upsert_cast persists Voice Fingerprints; update_page_slots persists dynamic_gutter_crossing + breakouts + cross_gutter
    cast_res = _call_tool(
        client,
        "upsert_cast",
        {
            "slug": "wr-rest-mcp",
            "profile_id": "nova",
            "name": "Nova Lin",
            "canonical_hair_lock": "black bob",
            "cadence": "clipped 4-word fragments",
            "subtext_avoidance": "never admits fear; pivots to gear tolerances",
            "verbal_habits": ["Look.", "Two minutes."],
            "never_says": ["You dare", "Too late"],
            "sample_lines": ["Check the seal. Again."],
        },
    )
    assert cast_res["isError"] is False
    member_out = _parse_text_json(cast_res)["member"]
    assert member_out["cadence"] == "clipped 4-word fragments"
    assert member_out["never_says"] == ["You dare", "Too late"]

    upd_res = _call_tool(
        client,
        "update_page_slots",
        {
            "slug": "wr-rest-mcp",
            "page_number": 1,
            "dynamic_gutter_crossing": True,
            "slots": {
                "s1": {
                    "chunks": ["Nova at roof edge", "coat", "tense", "ink"],
                    "breakout_edges": ["top"],
                    "breakout_strength": 0.72,
                    "balloons": [
                        {"speaker": "Nova Lin", "text": "You dare cross me...", "cross_gutter": True},
                        {"speaker": "Nova Lin", "text": "...on my roof!"},
                    ],
                    "captions": [{"text": "NOVA: Check the seal."}],
                }
            },
        },
    )
    assert upd_res["isError"] is False

    # Render s1 with blueprint-local so we can verify existing panel renders are strictly preserved
    ren_res = _parse_text_json(
        _call_tool(client, "render_slot", {"slug": "wr-rest-mcp", "slot_id": "s1", "page_number": 1})
    )
    orig_render_id = ren_res["render"]["render_id"]

    # 2. lint_script strict_slop_gate flags slop as blocking when enabled
    lint_res = _parse_text_json(
        _call_tool(
            client,
            "lint_script",
            {"slug": "wr-rest-mcp", "auto_clean": False, "strict_slop_gate": True},
        )
    )
    assert lint_res["report"]["blocking_count"] >= 1

    # 3. MCP audit_dialogue_slop & REST GET /writers-room/slop-audit detect slop issues
    audit_mcp = _parse_text_json(_call_tool(client, "audit_dialogue_slop", {"slug": "wr-rest-mcp"}))
    assert audit_mcp["ok"] is True
    assert audit_mcp["audit"]["passed"] is False
    assert audit_mcp["audit"]["slop_issue_count"] >= 2

    # 4. deterministic_only=False with no writer LLM fails fast with HTTP 422
    no_llm = client.post(
        "/api/projects/wr-rest-mcp/writers-room/rewrite",
        json={"deterministic_only": False},
    )
    assert no_llm.status_code == 422

    # 5. deterministic_only=True + dry_run=True via MCP merges ellipsis splits & converts narrator leaks without mutating
    dry_mcp = _parse_text_json(
        _call_tool(
            client,
            "rewrite_dialogue_writers_room",
            {"slug": "wr-rest-mcp", "deterministic_only": True, "dry_run": True},
        )
    )
    assert dry_mcp["ok"] is True
    assert dry_mcp["dry_run"] is True
    assert dry_mcp["merged_ellipsis_splits"] == 1
    assert dry_mcp["converted_narrator_leaks"] == 1
    assert "project" not in dry_mcp

    # 6. LLM-backed rewrite preserves existing panel renders and clears slop issues
    llm_ws = tmp_path / "llm_ws"
    llm_ws.mkdir(parents=True, exist_ok=True)
    llm_client = _make_studio_client(llm_ws, extra_engines_yaml=writer_yaml)
    assert (
        llm_client.post(
            "/api/projects",
            json={"slug": "wr-llm", "title": "WR LLM", "page_count": 1, "default_writer_engine_id": "fake-writer"},
        ).status_code
        == 201
    )
    assert (
        llm_client.patch(
            "/api/projects/wr-llm/pages/1",
            json={
                "slots": {
                    "s1": {
                        "chunks": ["Hero", "coat", "calm", "ink"],
                        "balloons": [{"speaker": "Hero", "text": "Not fear, Vance -- precision."}],
                    }
                }
            },
        ).status_code
        == 200
    )
    assert (
        llm_client.post(
            "/api/projects/wr-llm/slots/s1/render",
            json={"page_number": 1, "engine_id": "blueprint-local"},
        ).status_code
        == 200
    )
    pre_render_id = llm_client.get("/api/projects/wr-llm").json()["project"]["pages"][0]["slots"]["s1"]["active_render_id"]

    class _MockWriter:
        adapter_type = "lm_studio"

        def chat(self, engine: Any, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            return {
                "mode": "lm_studio",
                "model": "mock-writer",
                "content": json.dumps(
                    {
                        "pages": [
                            {
                                "page_number": 1,
                                "dynamic_gutter_crossing": True,
                                "slots": {
                                    "s1": {
                                        "balloons": [{"speaker": "Hero", "text": "Check the valve.", "cross_gutter": True}],
                                        "captions": [],
                                        "breakout_edges": ["right"],
                                    }
                                },
                            }
                        ]
                    }
                ),
            }

    llm_client.app.state.engine_registry.register_writer_adapter("lm_studio", _MockWriter())
    rw_resp = llm_client.post("/api/projects/wr-llm/writers-room/rewrite", json={"deterministic_only": False})
    assert rw_resp.status_code == 200
    rw_data = rw_resp.json()
    assert rw_data["after"]["passed"] is True
    assert rw_data["after"]["slop_issue_count"] == 0
    saved_slot = rw_data["project"]["pages"][0]["slots"]["s1"]
    assert saved_slot["active_render_id"] == pre_render_id
    assert saved_slot["breakout_edges"] == ["right"]
    assert saved_slot["balloons"][0]["cross_gutter"] is True

    # Confirm original render id on wr-rest-mcp is still intact after dry-run
    post_proj = client.get("/api/projects/wr-rest-mcp").json()["project"]
    assert post_proj["pages"][0]["slots"]["s1"]["active_render_id"] == orig_render_id
    assert post_proj["pages"][0]["dynamic_gutter_crossing"] is True

    # 7. Tiiny art mode active rejects tiiny_ai writer rewrite cleanly with HTTP 409
    tiiny_yaml = (
        "  - id: tiiny-both\n"
        "    name: Tiiny Both\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:18899\n"
        "    enabled: true\n"
    )
    tiiny_ws = tmp_path / "tiiny_ws"
    tiiny_ws.mkdir(parents=True, exist_ok=True)
    t_client = _make_studio_client(tiiny_ws, extra_engines_yaml=tiiny_yaml)
    assert (
        t_client.post(
            "/api/projects",
            json={"slug": "wr-tiiny", "title": "WR Tiiny", "page_count": 1, "default_writer_engine_id": "tiiny-both"},
        ).status_code
        == 201
    )
    monkeypatch.setattr("panelpress.api.projects.is_tiiny_art_mode_active", lambda: True)
    tiiny_resp = t_client.post(
        "/api/projects/wr-tiiny/writers-room/rewrite",
        json={"deterministic_only": False, "engine_id": "tiiny-both"},
    )
    assert tiiny_resp.status_code == 409

