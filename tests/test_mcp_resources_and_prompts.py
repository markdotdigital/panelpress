"""Tests for MCP Wave 6 tools (52 -> 60), Resources, and Workflow Prompts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from panelpress.app import create_app
from panelpress.mcp_server import MCP_PROMPTS, MCP_RESOURCES, MCP_TOOLS


def _make_client(tmp_path: Path) -> TestClient:
    cfg = tmp_path / "studio.yaml"
    cfg.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Layout Engine\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def _rpc(client: TestClient, method: str, params: dict[str, Any] | None = None, req_id: int = 1) -> dict[str, Any]:
    body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        body["params"] = params
    r = client.post("/mcp", json=body)
    assert r.status_code == 200
    return r.json()


def test_mcp_capabilities_resources_prompts_and_security_boundary(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    init = _rpc(client, "initialize", {"protocolVersion": "2025-03-26"})["result"]
    assert "resources" in init["capabilities"]
    assert "prompts" in init["capabilities"]

    # Zero privileged engine CRUD or approval tools exposed
    names = {t["name"] for t in MCP_TOOLS}
    assert len(names) == 61
    forbidden = {"approve_engine", "revoke_approval", "add_engine", "delete_engine", "patch_engine"}
    assert not (names & forbidden)

    # Resources
    r_list = _rpc(client, "resources/list")["result"]["resources"]
    assert len(r_list) == len(MCP_RESOURCES) == 4
    r_tpl = _rpc(client, "resources/templates/list")["result"]["resourceTemplates"]
    assert r_tpl[0]["uriTemplate"] == "panelpress://projects/{slug}"

    styles_res = _rpc(client, "resources/read", {"uri": "panelpress://catalog/styles"})["result"]["contents"][0]
    styles_json = json.loads(styles_res["text"])
    assert len(styles_json["presets"]) == 23

    tpl_res = _rpc(client, "resources/read", {"uri": "panelpress://catalog/templates"})["result"]["contents"][0]
    assert len(json.loads(tpl_res["text"])["templates"]) == 24

    craft_res = _rpc(client, "resources/read", {"uri": "panelpress://catalog/craft"})["result"]["contents"][0]
    assert json.loads(craft_res["text"])["ok"] is True

    # Unknown resource returns JSON-RPC error -32002
    missing = _rpc(client, "resources/read", {"uri": "panelpress://catalog/nope"})
    assert missing["error"]["code"] == -32002

    # Prompts
    p_list = _rpc(client, "prompts/list")["result"]["prompts"]
    assert len(p_list) == len(MCP_PROMPTS) == 4
    p_get = _rpc(
        client,
        "prompts/get",
        {"name": "create_comic_issue", "arguments": {"concept": "Clocktower mystery", "style_preset": "ligne_claire_euro"}},
    )["result"]
    assert "ligne_claire_euro" in p_get["messages"][0]["content"]["text"]


def test_mcp_new_tools_end_to_end_blueprint(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        res = _rpc(client, "tools/call", {"name": name, "arguments": args})["result"]
        assert not res["isError"], f"{name} failed: {res}"
        return json.loads(res["content"][0]["text"])

    styles = _call("list_styles", {})
    assert len(styles["presets"]) == 23

    craft = _call("get_craft_recipes", {"style_preset": "ukiyoe_woodblock"})
    assert craft["ok"] is True

    eng_models = _call("list_engine_models", {"engine_id": "blueprint-local", "include_catalog": False})
    assert eng_models["ok"] is True

    created = _call("create_project", {"slug": "mcp-wave6-demo", "title": "MCP Wave 6", "template_id": "full_bleed_splash_1panel"})
    assert created["ok"] is True

    applied = _call("apply_style_preset", {"slug": "mcp-wave6-demo", "style_preset": "ligne_claire_euro"})
    assert applied["ok"] is True

    rendered = _call("render_page", {"slug": "mcp-wave6-demo", "page_number": 1, "only_missing": True})
    assert rendered["ok"] is True
    assert len(rendered["results"]) == 4

    # Read project resource directly
    proj_res = _rpc(client, "resources/read", {"uri": "panelpress://projects/mcp-wave6-demo"})["result"]["contents"][0]
    assert json.loads(proj_res["text"])["slug"] == "mcp-wave6-demo"

    diag = _call("get_project_diagnostics", {"slug": "mcp-wave6-demo"})
    assert diag["ok"] is True
    assert diag["slots_rendered"] == "4/4"

    mix = _call("export_audio_drama", {"slug": "mcp-wave6-demo"})
    assert mix["ok"] is True
    assert mix["audio_path"].endswith("_audio_drama.wav")
