from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
from panelpress.charsheet_kit import prefers_portrait_charsheet
from panelpress.cli import build_mcp_parser
from panelpress.mcp_server import (
    AGENT_HEADERS,
    build_mcp_server_for_app,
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
    assert djson["tools_count"] == 22
    assert "inspect_image" in djson["tools"]
    assert {"probe_engine", "list_templates", "get_job_status"}.issubset(set(djson["tools"]))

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
        "manage_plan",
        "upsert_cast",
        "render_cast_sheet",
        "add_page",
        "update_page_slots",
        "render_slot",
        "get_job_status",
        "inpaint_slot",
        "switch_take",
        "composite_page",
        "run_page_critic",
        "inspect_image",
        "export_issue",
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


def test_mcp_security_boundary_approval_and_directive5_under_opt(tmp_path: Path) -> None:
    guarded_yaml = (
        "  - id: guarded-gpu\n"
        "    name: Guarded Local GPU\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    enabled: true\n"
        "    guard_policy:\n"
        "      headroom_url: http://127.0.0.1:7865/status\n"
        "      require_human_approval: true\n"
    )
    client = _make_studio_client(tmp_path, extra_engines_yaml=guarded_yaml)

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


def test_field_test_fixes_probe_templates_async_cv_seeds_and_defaults(tmp_path: Path) -> None:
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
        "    endpoint: 127.0.0.1:7859\n"
        "    enabled: true\n"
        "    guard_policy:\n"
        "      headroom_url: http://127.0.0.1:7865/status\n"
        "      require_human_approval: true\n"
    )
    client = _make_studio_client(tmp_path, extra_engines_yaml=dual_yaml)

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
