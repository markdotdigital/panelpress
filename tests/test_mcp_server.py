from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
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
    assert "inspect_image" in djson["tools"]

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
