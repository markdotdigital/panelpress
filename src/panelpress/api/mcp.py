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
        "- Stdio MCP server CLI: uv --directory /path/to/panelpress run panelpress mcp --url http://127.0.0.1:8090\n"
        "- Embedded stdio MCP (no separate server): uv --directory /path/to/panelpress run panelpress mcp\n"
        "- OpenAPI REST schema: GET /openapi.json\n"
        "- Official Agent Skill: skills/panelpress/SKILL.md\n"
        "\n"
        "## Two Ways Agents Drive PanelPress\n"
        "1. Agent-to-Director: Call director_chat / director_turn / manage_plan to guide "
        "PanelPress's built-in Showrunner and review ActionPlans.\n"
        "2. Agent-as-Showrunner: Drive production directly with create_project -> upsert_cast -> "
        "render_cast_sheet -> list_templates -> update_page_slots -> render_slot (or async_mode=true + "
        "get_job_status) / inpaint_slot -> composite_page -> run_page_critic -> inspect_image -> "
        "export_issue (pdf | cbz | webtoon).\n"
        "\n"
        "## Slot & Lettering Schema (`update_page_slots`)\n"
        "- `panel_type`: `'character'` (default — applies Cast Bible reference sheets & LoRAs) | `'environment'` (disables character locks).\n"
        "- `shot_scale`: `'wide_shot' | 'medium_shot' | 'medium_close_up' | 'close_up' | 'extreme_close_up'`.\n"
        "- `chunks`: 4-element prompt list `[subject_pose, wardrobe_props, lighting_mood, medium_camera]`.\n"
        "- `character_profile_ids`: list of Cast Bible IDs visible in the panel.\n"
        "- `balloons`: `[{\"speaker\": \"Name\", \"text\": \"Line\", \"style\": \"speech|thought|shout|whisper\", "
        "\"position\": \"auto|top_left|top_right|bottom_left|bottom_right|top_center|bottom_center\", "
        "\"coords\": [x0, y0, x1, y1], \"tail_target\": [x, y]}]` (all coords optional normalized 0..1).\n"
        "- `captions`: `[{\"text\": \"Narration\", \"position\": \"auto|top|bottom|top_left|top_right|bottom_left|bottom_right\", "
        "\"coords\": [x0, y0, x1, y1]}]`.\n"
        "- `sfx`: `[{\"text\": \"BOOM!\", \"position\": \"auto|...\", \"coords\": [x, y], \"color\": \"#fd79a8\", \"outline_color\": \"#10131a\"}]`.\n"
        "\n"
        "## Non-Negotiable Safety, Timing & Quality Rules\n"
        "- If `list_engines` reports `status: 'unknown'` on an enabled engine, call `probe_engine` or `list_engines(probe=true)`.\n"
        "- Protected local GPUs and paid cloud engines enforce human-only UI approval "
        "(POST/DELETE /api/engines/{id}/approval blocks agent callers with HTTP 403).\n"
        "- When a render returns status='approval_needed' (HTTP 202), ask the human user to "
        "grant a timed lease in the PanelPress UI Engines drawer and retry.\n"
        "- Shared-NPU Tiiny devices automatically unload/swap co-resident chat models during "
        "character-locked Qwen-Image-2.1 renders (5-6 min) and restore them afterward; pass "
        "`async_mode=true` to `render_slot` and poll `get_job_status` to avoid client timeouts.\n"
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
