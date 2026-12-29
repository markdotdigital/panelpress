"""Streamable HTTP MCP endpoint (`/mcp`) and agent discovery (`/llms.txt`)."""

from __future__ import annotations

import ipaddress
import json
import os
import threading
import time
import urllib.parse
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import JSONResponse, PlainTextResponse

from panelpress import __version__
from panelpress.api.responses import McpDiscoveryResponse
from panelpress.mcp_server import MCP_PROMPTS, MCP_RESOURCES, MCP_TOOLS, build_mcp_server_for_app
from panelpress.style_presets import GENRE_STYLE_PRESETS
from panelpress.templates_meta import KOMA_TEMPLATES

router = APIRouter(tags=["mcp"])

_CGNAT_NET = ipaddress.IPv4Network((0x64400000, 10))
_MAX_MCP_SESSIONS = 1024
_SESSION_INIT_LOCK = threading.Lock()


def _untrusted_origin_response() -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={"detail": "Untrusted MCP Origin"},
    )


def _invalid_session_response() -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32001, "message": "Unknown or expired MCP session"},
        },
    )


def is_allowed_mcp_origin(origin: str | None, request: Request) -> bool:
    if origin is None or not origin.strip():
        return True
    raw = origin.strip()
    if raw.lower() == "null":
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    host = parsed.hostname
    if scheme not in {"http", "https"} or not host:
        return False
    host_low = host.strip().lower()
    if not host_low:
        return False

    origin_norm = f"{scheme}://{parsed.netloc.lower()}".rstrip("/")
    env_raw = os.environ.get("PANELPRESS_ALLOWED_ORIGINS") or ""
    allowed_env = [
        item.strip().rstrip("/").lower()
        for item in env_raw.split(",")
        if item.strip()
    ]
    if "*" in allowed_env or origin_norm in allowed_env:
        return True

    req_hosts: set[str] = set()
    if request.url.hostname:
        req_hosts.add(request.url.hostname.strip().lower())
    for hdr_name in ("host", "x-forwarded-host"):
        hdr_val = request.headers.get(hdr_name)
        if not hdr_val:
            continue
        for part in hdr_val.split(","):
            part_clean = part.strip()
            if not part_clean:
                continue
            try:
                extracted = urllib.parse.urlparse(f"http://{part_clean}").hostname
            except ValueError:
                extracted = None
            if extracted:
                req_hosts.add(extracted.strip().lower())
    if host_low in req_hosts:
        return True

    if host_low in {"localhost", "127.0.0.1", "::1"} or host_low.endswith(".local"):
        return True

    try:
        ip = ipaddress.ip_address(host_low)
    except ValueError:
        ip = None
    if ip is not None:
        if (
            not ip.is_unspecified
            and not ip.is_multicast
            and (
                ip.is_loopback
                or ip.is_private
                or ip.is_link_local
                or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET)
            )
        ):
            return True

    return False


def _get_session_store(app: Any) -> tuple[dict[str, float], threading.Lock]:
    with _SESSION_INIT_LOCK:
        sessions = getattr(app.state, "mcp_sessions", None)
        if sessions is None:
            sessions = {}
            app.state.mcp_sessions = sessions
        lock = getattr(app.state, "mcp_sessions_lock", None)
        if lock is None:
            lock = threading.Lock()
            app.state.mcp_sessions_lock = lock
        return sessions, lock


def _mint_mcp_session(app: Any) -> str:
    sessions, lock = _get_session_store(app)
    sid = uuid4().hex
    now = time.monotonic()
    with lock:
        if len(sessions) >= _MAX_MCP_SESSIONS:
            overflow = len(sessions) - _MAX_MCP_SESSIONS + 1
            oldest = sorted(sessions.items(), key=lambda kv: kv[1])[:overflow]
            for old_sid, _ in oldest:
                sessions.pop(old_sid, None)
        sessions[sid] = now
    return sid


def _validate_present_session(
    request: Request,
    *,
    touch: bool = True,
) -> tuple[str | None, JSONResponse | None]:
    if "mcp-session-id" not in request.headers:
        return None, None
    raw_sid = (request.headers.get("mcp-session-id") or "").strip()
    if not raw_sid:
        return None, _invalid_session_response()
    sessions, lock = _get_session_store(request.app)
    with lock:
        if raw_sid not in sessions:
            return None, _invalid_session_response()
        if touch:
            sessions[raw_sid] = time.monotonic()
    return raw_sid, None


def build_llms_txt() -> str:
    return (
        "# PanelPress — AI Agent Integration Guide\n"
        "\n"
        f"Version: {__version__}\n"
        "Summary: Mobile-first, open-source comic, manga, and audio-drama production studio.\n"
        "\n"
        "## Agent Transports & Auth\n"
        "- Streamable HTTP MCP endpoint: POST /mcp (discovery: GET /mcp, close session: DELETE /mcp; supports Mcp-Session-Id)\n"
        "- Stdio MCP server CLI: uv --directory /path/to/panelpress run panelpress mcp --url http://127.0.0.1:8090\n"
        "- Embedded stdio MCP (no separate server): uv --directory /path/to/panelpress run panelpress mcp\n"
        "- OpenAPI REST schema: GET /openapi.json\n"
        "- Official Agent Skill: skills/panelpress/SKILL.md\n"
        "- Optional Bearer Auth: off by default for zero-config local/Tiiny use. When PANELPRESS_API_TOKEN is set on the server, pass `Authorization: Bearer <token>` on `/mcp` and `/api/*` requests (except `/api/health`; `panelpress mcp --url` forwards PANELPRESS_API_TOKEN automatically). When PANELPRESS_ALLOWED_ORIGINS is set, cross-origin requests are restricted to that comma-separated allowlist.\n"
        "\n"
        "## Workflows\n"
        "1. Agent-to-Director: Call director_chat / director_turn (cancel with cancel_director_turn) / manage_plan to guide "
        "PanelPress's built-in Showrunner and review ActionPlans.\n"
        "2. Agent-as-Showrunner (Single Issue / Granular Studio): Drive production directly with create_project / update_project -> "
        "upsert_cast -> render_cast_sheet (supports async_mode=true) -> list_templates -> update_page_slots -> lint_script -> "
        "render_slot / inpaint_slot (both support async_mode=true + get_job_status / cancel_job) -> run_slot_qa / autofix_slot / "
        "crop_slot / lock_slot -> composite_page -> run_page_critic -> inspect_page_panels / inspect_image -> export_issue (pdf | cbz | webtoon). "
        "If run_page_critic flags cross_panel_consistency_drift, do not reroll clean art: call match_scene_tones(dry_run=true) "
        "then match_scene_tones (new, revertible tone-matched takes; undo with switch_take), then composite_page + run_page_critic. "
        "match_scene_tones grades only diverged groups by default (only_diverged=true; others get skipped_reason group_not_diverged); "
        "read each group's resolved/hint and unresolved_groups: a hue/lighting clash is not fixable by grading (use reference_panel, re-render with reference_images, or manage_waivers), and would_worsen means grading was refused because it made the group worse. "
        "To lock character/prop/setting identity per panel, set slot `reference_images` (project-relative cast-sheet or location-sheet paths) via update_page_slots; "
        "multi-reference models honor them and each take records what it received in `reference_images_used`. "
        "Use delete_page or delete_project (REST: DELETE /api/projects/{slug}) for cleanup. Fix lettering without resending lists via "
        "nudge_lettering (REST: POST /api/projects/{slug}/pages/{n}/slots/{slot_id}/lettering/nudge) and reorder panel content with "
        "swap_slots (REST: POST /api/projects/{slug}/pages/{n}/slots/swap); both leave the page composite stale until composite_page is re-run.\n"
        "3. Longform Chapter Engine: Manage persistent settings via list_locations / upsert_location / delete_location / "
        "render_location_sheet (supports async_mode=true), author beats & world state with get_chapter_outline / "
        "put_chapter_outline and get_chapter_continuity / put_chapter_continuity, orchestrate multi-page runs with "
        "start_chapter -> get_chapter_status -> greenlight_chapter / pause_chapter / resume_chapter / cancel_chapter, and "
        "branch sequels via clone_chapter.\n"
        "4. Audio Drama & Motion Comic Video: Auto-assign distinct cast voices with auto_cast_voices, preview with preview_voice, "
        "compile beat scripts via get_playback_script, synthesize stems via synthesize_playback, export a mastered "
        "Spatial Stereo WAV mix with export_audio_drama, and render a synced H.264/AAC Motion Comic MP4 via export_motion_comic_video.\n"
        f"5. Styles, Craft & Diagnostics: Discover all {len(GENRE_STYLE_PRESETS)} styles (list_styles / apply_style_preset), {len(KOMA_TEMPLATES)} Koma-Wari layouts "
        "(list_templates), empirical cinematography recipes (get_craft_recipes), engine models (list_engine_models), "
        "batch page renders (render_page), self-healing polish (auto_polish_page), and unified issue readiness (get_project_diagnostics).\n"
        "6. Targeted fixes & intentional findings: for small localized defects call inpaint_slot with region_box=[x0,y0,x1,y1] (normalized 0..1) and dry_run=true first - it returns the active render with the mask tinted red plus {mask_active_pixels, mask_bbox_px, aligned_size, would_pass_directive5, region_resolved} and renders/queues nothing - then repeat without dry_run (strength ~0.35-0.55, async_mode=true). "
        "When run_page_critic or lint_script flags something deliberate (e.g. a stylised 'HSSSS-THUNK!' SFX), record it with manage_waivers (scope='critic'|'lint', code, match, reason) so it moves to waived_issues instead of failing the page or being auto-rewritten; non_ascii_leak cannot be waived.\n"
        "\n"
        "## MCP Resources & Prompts\n"
        + "\n".join(f"- Resource {r['uri']}: {r['description']}" for r in MCP_RESOURCES)
        + "\n- Resource template panelpress://projects/{slug}: Compact state summary for one project."
        + "\n"
        + "\n".join(f"- Prompt {p['name']}: {p['description']}" for p in MCP_PROMPTS)
        + "\n"
        "\n"
        "## Async Jobs & Cancellation\n"
        "- Pass `async_mode=true` to `render_slot`, `inpaint_slot`, `render_cast_sheet`, `render_location_sheet`, `run_page_critic` (recommended with `use_vlm=true`), or `ask_vlm_about_image` to receive HTTP 202 / `job_id` immediately; a completed `run_page_critic` job's `result` is the critic report plus a small page pointer (MCP polls omit the full page).\n"
        "- Poll job progress via `get_job_status(job_id)` (REST: `GET /api/jobs/{job_id}`).\n"
        "- Abort running jobs via `cancel_job(job_id)` (REST: `DELETE /api/jobs/{job_id}`) or abort active Showrunner turns via `cancel_director_turn(slug, turn_id?)`.\n"
        "\n"
        "## Slot & Lettering Schema (`update_page_slots`)\n"
        "- `panel_type`: `'character'` (default — applies Cast Bible reference sheets & LoRAs) | `'environment'` (disables character locks).\n"
        "- `shot_scale`: `'wide_shot' | 'medium_shot' | 'medium_close_up' | 'close_up' | 'extreme_close_up'`.\n"
        "- `chunks`: 4-element prompt list `[subject_pose, wardrobe_props, lighting_mood, medium_camera]`.\n"
        "- `character_profile_ids`: list of Cast Bible IDs visible in the panel.\n"
        "- `balloons`: `[{\"speaker\": \"Name\", \"text\": \"Line\", \"style\": \"speech|thought|shout|whisper\", "
        "\"position\": \"auto|top_left|top_right|bottom_left|bottom_right|top_center|bottom_center\", "
        "\"coords\": [x0, y0, x1, y1], \"tail_target\": [x, y]}]` (all coords optional, normalized 0..1 within the panel; supplying coords pins the item - lock_coords defaults to true when coords are given; coords=null returns it to auto placement).\n"
        "- `captions`: `[{\"text\": \"Narration\", \"position\": \"auto|top|bottom|top_left|top_right|bottom_left|bottom_right\", "
        "\"coords\": [x0, y0, x1, y1]}]`.\n"
        "- `sfx`: `[{\"text\": \"BOOM!\", \"position\": \"auto|...\", \"coords\": [x, y], \"color\": \"#fd79a8\", \"outline_color\": \"#10131a\"}]`.\n"
        "\n"
        "## Non-Negotiable Safety, Timing & Quality Rules\n"
        "- If `list_engines` reports `status: 'unknown'` on an enabled engine, call `probe_engine` or `list_engines(probe=true)`.\n"
        "- Protected local GPUs and paid cloud engines enforce human-only UI approval "
        "(POST/DELETE /api/engines/{id}/approval, engine CRUD POST/PATCH/DELETE /api/engines, and /api/onboarding/apply block agent callers with HTTP 403).\n"
        "- When a render returns status='approval_needed' (HTTP 202), ask the human user to "
        "grant a timed lease in the PanelPress UI Engines drawer and retry.\n"
        "- Shared-NPU Tiiny devices automatically unload/swap co-resident chat models during "
        "character-locked Qwen-Image-2.1 renders (5-6 min) and restore them afterward; pass "
        "`async_mode=true` to `render_slot`, `inpaint_slot`, `render_cast_sheet`, or `render_location_sheet` and poll `get_job_status` (`GET /api/jobs/{job_id}`) to avoid client timeouts. "
        "Likewise pass `async_mode=true` to `run_page_critic` whenever `use_vlm=true`.\n"
        "- Always visually inspect rendered panels and composited pages with inspect_image "
        "(use inspect_page_panels for a one-call contact sheet of every panel on a page; "
        "inspect_image defaults to compact JPEG within a ~400 KB budget, pass format='png' for lossless) "
        "before exporting final issues.\n"
        "- If your client displays no image from inspect_image / inspect_page_panels (some MCP clients silently drop image blocks), "
        "pass image_block='resource' (embedded resource with a base64 blob; 'both' returns image + resource and doubles the payload) "
        "or call ask_vlm_about_image(slug, rel_path | page_number+slot_id, question, crop_box?) to have the server's own vision model answer one focused question "
        "(read-only; may incur per-call cost on paid engines, so it is rate-limited to 30 calls per project per rolling hour by default - "
        "HTTP 429 vlm_ask_rate_limited with retry_after_s; set server.vlm_ask_hourly_limit or PANELPRESS_VLM_ASK_HOURLY_LIMIT, 0 = unlimited; "
        "supports async_mode=true + get_job_status).\n"
        "\n"
        "## MCP Tools\n"
        + "\n".join(f"- {t['name']}: {t['description']}" for t in MCP_TOOLS)
        + "\n"
    )


@router.get("/llms.txt", response_class=PlainTextResponse, include_in_schema=False)
def get_llms_txt() -> PlainTextResponse:
    return PlainTextResponse(build_llms_txt(), media_type="text/plain; charset=utf-8")


@router.get("/mcp", response_model=McpDiscoveryResponse)
def mcp_discovery(request: Request) -> JSONResponse:
    if not is_allowed_mcp_origin(request.headers.get("origin"), request):
        return _untrusted_origin_response()
    session_id, session_err = _validate_present_session(request, touch=True)
    if session_err is not None:
        return session_err
    headers = {"Mcp-Session-Id": session_id} if session_id else None
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "ok": True,
            "protocol": "mcp",
            "transport": "streamable-http",
            "endpoint": "/mcp",
            "llms_txt": "/llms.txt",
            "version": __version__,
            "tools_count": len(MCP_TOOLS),
            "tools": [t["name"] for t in MCP_TOOLS],
            "resources_count": len(MCP_RESOURCES),
            "prompts_count": len(MCP_PROMPTS),
        },
        headers=headers,
    )


@router.delete("/mcp", response_model=None)
def mcp_close_session(request: Request) -> Response:
    if not is_allowed_mcp_origin(request.headers.get("origin"), request):
        return _untrusted_origin_response()
    if "mcp-session-id" in request.headers:
        raw_sid = (request.headers.get("mcp-session-id") or "").strip()
        if not raw_sid:
            return _invalid_session_response()
        sessions, lock = _get_session_store(request.app)
        with lock:
            if raw_sid not in sessions:
                return _invalid_session_response()
            sessions.pop(raw_sid, None)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/mcp", response_model=None)
async def mcp_endpoint(request: Request) -> Response:
    if not is_allowed_mcp_origin(request.headers.get("origin"), request):
        return _untrusted_origin_response()
    session_id, session_err = _validate_present_session(request, touch=True)
    if session_err is not None:
        return session_err
    headers = {"Mcp-Session-Id": session_id} if session_id else None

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
            headers=headers,
        )

    server = build_mcp_server_for_app(request.app)
    result = await server.handle_jsonrpc(payload)
    if (
        session_id is None
        and isinstance(payload, dict)
        and payload.get("method") == "initialize"
        and payload.get("id") is not None
    ):
        session_id = _mint_mcp_session(request.app)
        headers = {"Mcp-Session-Id": session_id}

    if result is None:
        return Response(status_code=status.HTTP_202_ACCEPTED, headers=headers)
    return JSONResponse(status_code=status.HTTP_200_OK, content=result, headers=headers)
