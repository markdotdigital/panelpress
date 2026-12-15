"""Streamable HTTP MCP endpoint (`/mcp`) and agent discovery (`/llms.txt`)."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import JSONResponse, PlainTextResponse

from panelpress import __version__
from panelpress.mcp_server import MCP_TOOLS, build_mcp_server_for_app

router = APIRouter(tags=["mcp"])


def build_llms_txt() -> str:
    return (
        "# PanelPress — AI Agent Integration Guide\n"
        "\n"
        f"Version: {__version__}\n"
        "Summary: Mobile-first, open-source comic, manga, and audio-drama production studio.\n"
        "\n"
        "## Agent Transports\n"
        "- Streamable HTTP MCP endpoint: POST /mcp (discovery: GET /mcp)\n"
        "- Stdio MCP server CLI: uv run panelpress mcp --url http://127.0.0.1:8090\n"
        "- Embedded stdio MCP (no separate server): uv run panelpress mcp\n"
        "- OpenAPI REST schema: GET /openapi.json\n"
        "- Official Agent Skill: skills/panelpress/SKILL.md\n"
        "\n"
        "## Two Ways Agents Drive PanelPress\n"
        "1. Agent-to-Director: Call director_chat / director_turn / manage_plan to guide "
        "PanelPress's built-in Showrunner and review ActionPlans.\n"
        "2. Agent-as-Showrunner: Drive production directly with create_project -> upsert_cast -> "
        "render_cast_sheet -> update_page_slots -> render_slot / inpaint_slot -> composite_page -> "
        "run_page_critic -> inspect_image -> export_issue (pdf | cbz | webtoon).\n"
        "\n"
        "## Non-Negotiable Safety & Quality Rules\n"
        "- Protected local GPUs and paid cloud engines enforce human-only UI approval "
        "(POST/DELETE /api/engines/{id}/approval blocks agent callers with HTTP 403).\n"
        "- When a render returns status='approval_needed' (HTTP 202), ask the human user to "
        "grant a timed lease in the PanelPress UI Engines drawer and retry.\n"
        "- Always visually inspect rendered panels and composited pages with inspect_image "
        "before exporting final issues.\n"
        "\n"
        "## MCP Tools\n"
        + "\n".join(f"- {t['name']}: {t['description']}" for t in MCP_TOOLS)
        + "\n"
    )


@router.get("/llms.txt", response_class=PlainTextResponse, include_in_schema=False)
def get_llms_txt() -> PlainTextResponse:
    return PlainTextResponse(build_llms_txt(), media_type="text/plain; charset=utf-8")


@router.get("/mcp")
def mcp_discovery() -> dict[str, Any]:
    return {
        "ok": True,
        "protocol": "mcp",
        "transport": "streamable-http",
        "endpoint": "/mcp",
        "llms_txt": "/llms.txt",
        "version": __version__,
        "tools_count": len(MCP_TOOLS),
        "tools": [t["name"] for t in MCP_TOOLS],
    }


@router.delete("/mcp")
def mcp_close_session() -> Response:
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/mcp")
async def mcp_endpoint(request: Request) -> Response:
    raw = await request.body()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            },
        )

    server = build_mcp_server_for_app(request.app)
    result = await server.handle_jsonrpc(payload)
    if result is None:
        return Response(status_code=status.HTTP_202_ACCEPTED)
    return JSONResponse(status_code=status.HTTP_200_OK, content=result)
