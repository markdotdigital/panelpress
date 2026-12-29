"""Built-in Model Context Protocol (MCP) server for PanelPress.

Supports two zero-extra-dependency transports:
1. Stdio JSON-RPC (`panelpress mcp`) — proxies a running PanelPress URL or
   runs an embedded in-process PanelPress server via ``httpx.ASGITransport``.
2. Streamable HTTP (`POST /mcp` on the PanelPress FastAPI server).

All MCP requests identify themselves via ``X-Agent-Caller: panelpress-mcp`` and
respect the Protected Node Human-Only Security Boundary (AGENTS.md §3): approval
lease grant/revoke endpoints are never exposed and HTTP 202 ``approval_needed``
responses instruct the agent to ask the human to approve in the Studio UI.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from PIL import Image, UnidentifiedImageError

from panelpress import __version__
from panelpress.project_store import validate_slug

PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-03-26", "2024-11-05")

AGENT_HEADERS: dict[str, str] = {
    "X-Agent-Caller": "panelpress-mcp",
    "User-Agent": f"panelpress-mcp/{__version__}",
}


def _build_client_headers() -> dict[str, str]:
    headers = dict(AGENT_HEADERS)
    token = (os.environ.get("PANELPRESS_API_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers

SERVER_INSTRUCTIONS = (
    "PanelPress Studio MCP server. You can either delegate to the built-in Director "
    "(director_chat / director_turn / manage_plan) or drive studio production directly "
    "(create_project -> upsert_cast -> render_cast_sheet -> update_page_slots -> "
    "render_slot / inpaint_slot -> composite_page -> run_page_critic -> inspect_image -> "
    "export_issue). Always inspect rendered images visually with inspect_image and check "
    "Page Critic reports before considering a comic publication-ready. Protected GPU/cloud "
    "engines require human-only UI approval: when a render returns status='approval_needed', "
    "ask the user to click Approve in the PanelPress Engines drawer and wait rather than "
    "attempting to bypass approval."
)


def _compact_slot(slot: dict[str, Any]) -> dict[str, Any]:
    active_id = slot.get("active_render_id")
    renders = slot.get("renders") or []
    active_render = next((r for r in renders if r.get("render_id") == active_id), None)
    if active_render is None and renders:
        active_render = renders[-1]
    return {
        "slot_id": slot.get("slot_id"),
        "panel_id": slot.get("panel_id"),
        "panel_type": slot.get("panel_type"),
        "shot_scale": slot.get("shot_scale"),
        "character_profile_ids": slot.get("character_profile_ids") or [],
        "character_states": slot.get("character_states") or {},
        "location_id": slot.get("location_id"),
        "chunks": slot.get("chunks") or [],
        "balloons": slot.get("balloons") or [],
        "captions": slot.get("captions") or [],
        "sfx": slot.get("sfx") or [],
        "locked": bool(slot.get("locked", False)),
        "active_render_id": active_id,
        "render_count": len(renders),
        "active_image_path": active_render.get("image_path") if active_render else None,
        "crop_512_path": active_render.get("crop_512_path") if active_render else None,
        "model": (active_render.get("model") if active_render else None) or slot.get("model"),
    }


def _summarize_project(project: dict[str, Any]) -> dict[str, Any]:
    cast_summary: dict[str, Any] = {}
    for cid, member in (project.get("cast") or {}).items():
        cast_summary[cid] = {
            "id": member.get("id"),
            "name": member.get("name"),
            "canonical_hair_lock": member.get("canonical_hair_lock", ""),
            "default_wardrobe": member.get("default_wardrobe", ""),
            "art_style": member.get("art_style", ""),
            "sheet_engine_id": member.get("sheet_engine_id"),
            "sheet_model": member.get("sheet_model"),
            "sheet_paths": member.get("sheet_paths") or [],
            "wardrobe_states": member.get("wardrobe_states") or {},
            "latest_sheet_score": (member.get("latest_sheet_qa") or {}).get("score"),
            "latest_sheet_qa_passed": (member.get("latest_sheet_qa") or {}).get("passed"),
            "latest_sheet_defects": (member.get("latest_sheet_qa") or {}).get("defects") or [],
        }
    pages_summary: list[dict[str, Any]] = []
    for page in project.get("pages") or []:
        critic = page.get("critic_report") or {}
        slots_out = {
            sid: _compact_slot(sdata)
            for sid, sdata in (page.get("slots") or {}).items()
        }
        pages_summary.append(
            {
                "page_number": page.get("page_number"),
                "template_id": page.get("template_id"),
                "scene_header": page.get("scene_header"),
                "cover_meta": page.get("cover_meta"),
                "composite_path": page.get("composite_path"),
                "critic": {
                    "passed": critic.get("passed"),
                    "score": critic.get("score"),
                    "issues": critic.get("issues") or [],
                }
                if critic
                else None,
                "slots": slots_out,
            }
        )
    return {
        "slug": project.get("slug"),
        "title": project.get("title"),
        "subtitle": project.get("subtitle"),
        "issue_badge": project.get("issue_badge"),
        "synopsis": project.get("synopsis"),
        "autonomy_level": project.get("autonomy_level"),
        "writing_pacing": project.get("writing_pacing"),
        "default_image_engine_id": project.get("default_image_engine_id"),
        "default_writer_engine_id": project.get("default_writer_engine_id"),
        "cast_sheet_engine_id": project.get("cast_sheet_engine_id"),
        "cast_sheet_model": project.get("cast_sheet_model"),
        "render_mode": project.get("render_mode"),
        "reading_direction": project.get("reading_direction"),
        "dialogue_font": project.get("dialogue_font"),
        "sfx_font": project.get("sfx_font"),
        "title_font": project.get("title_font"),
        "cast": cast_summary,
        "pages": pages_summary,
        "exports": {
            "pdf_path": project.get("pdf_path"),
            "cbz_path": project.get("cbz_path"),
            "webtoon_zip_path": project.get("webtoon_zip_path"),
            "webtoon_slice_paths": project.get("webtoon_slice_paths") or [],
        },
        "action_plans_count": len(project.get("action_plans") or []),
    }


def _validate_rel_path(rel_path: str) -> str:
    cleaned = str(rel_path or "").strip()
    if not cleaned:
        raise ValueError("rel_path is required")
    if cleaned.startswith("/") or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid relative project file path: {rel_path!r}")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(part in {".", ".."} for part in parts):
        raise ValueError(f"Path traversal segments are not allowed: {rel_path!r}")
    return "/".join(parts)


def _validate_identifier(val: Any, *, name: str) -> str:
    cleaned = str(val or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
        raise ValueError(f"{name} is required and must be a safe identifier")
    return cleaned


def _strip_project_blob(data: Any) -> Any:
    if isinstance(data, dict) and "project" in data:
        return {k: v for k, v in data.items() if k != "project"}
    return data


def _clamp_int(val: Any, *, default: int, lo: int, hi: int, name: str) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    parsed = int(val)
    return max(lo, min(hi, parsed))


def _text_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _extract_error_detail(resp: httpx.Response) -> Any:
    try:
        data = resp.json()
        if isinstance(data, dict):
            return data.get("detail") or data.get("error") or data
        return data
    except Exception:
        return (resp.text or f"HTTP {resp.status_code}")[:600]


def _tool_spec(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
    *,
    annotations: dict[str, bool] | None = None,
    read_only: bool = False,
    destructive: bool = False,
    idempotent: bool = False,
    open_world: bool = False,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    if annotations is not None:
        resolved_annotations = {
            "readOnlyHint": bool(annotations.get("readOnlyHint", read_only)),
            "destructiveHint": bool(annotations.get("destructiveHint", destructive)),
            "idempotentHint": bool(annotations.get("idempotentHint", idempotent)),
            "openWorldHint": bool(annotations.get("openWorldHint", open_world)),
        }
    else:
        resolved_annotations = {
            "readOnlyHint": bool(read_only),
            "destructiveHint": bool(destructive),
            "idempotentHint": bool(idempotent),
            "openWorldHint": bool(open_world),
        }
    return {
        "name": name,
        "description": description,
        "inputSchema": schema,
        "annotations": resolved_annotations,
    }


MCP_TOOLS: list[dict[str, Any]] = [
    _tool_spec(
        "list_engines",
        "List configured image, writer/VLM, and TTS engines, their online status, active models, and whether human UI approval is currently active.",
        {
            "probe": {
                "type": "boolean",
                "description": "When true, actively probes all enabled non-blueprint engines before returning live statuses (default false).",
            },
        },
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "probe_engine",
        "Actively probe one engine (or all enabled non-blueprint engines when engine_id is omitted) to refresh online status and discovered models.",
        {
            "engine_id": {
                "type": "string",
                "description": "Optional engine ID (e.g. 'tiiny-pocket', 'mac-drawthings'). Omit to probe all enabled engines.",
            },
        },
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "list_templates",
        "List all Koma-Wari page and cover templates with their descriptions, slot IDs, roles, floating inset flags, and native pixel dimensions.",
        {},
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "list_projects",
        "List all comic projects in the studio workspace.",
        {},
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "get_project",
        "Fetch a project's cast, pages, slots, rendered paths, critic reports, and exports. Keep full=false for a compact summary.",
        {
            "slug": {"type": "string", "description": "Project slug (e.g. 'neon-circuit')."},
            "full": {
                "type": "boolean",
                "description": "Return full raw ProjectState JSON when true; compact summary when false (default).",
            },
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "create_project",
        "Create a new comic or manga project with template, reading direction (ltr/rtl), color vs bw_manga mode, fonts, and default engines.",
        {
            "title": {"type": "string", "description": "Comic title."},
            "slug": {"type": "string", "description": "Optional URL-safe slug."},
            "subtitle": {"type": "string", "description": "Optional subtitle."},
            "issue_badge": {"type": "string", "description": "Cover issue badge, e.g. 'ISSUE #01'."},
            "synopsis": {"type": "string", "description": "Story synopsis / back-cover blurb."},
            "page_count": {"type": "integer", "description": "Initial page count (1..64, default 1)."},
            "include_covers": {
                "type": "boolean",
                "description": "Add front_cover_hero and back_cover_dossier pages.",
            },
            "initial_template": {
                "type": "string",
                "description": "Interior Koma-Wari template ID (e.g. 'turning_point_4panel', 'escalation_hero_insets').",
            },
            "render_mode": {
                "type": "string",
                "enum": ["color", "bw_manga"],
                "description": "'color' (default) or 'bw_manga' monochrome halftone.",
            },
            "reading_direction": {
                "type": "string",
                "enum": ["ltr", "rtl"],
                "description": "'ltr' (default) or 'rtl' for Japanese manga reading order.",
            },
            "default_image_engine_id": {"type": "string", "description": "Image engine ID (e.g. 'blueprint-local')."},
            "default_writer_engine_id": {"type": "string", "description": "Optional Writer/VLM engine ID."},
            "autonomy_level": {"type": "integer", "description": "Showrunner autonomy 1..5 (default 2)."},
            "writing_pacing": {"type": "string", "enum": ["co_write", "full_issue"], "description": "Assistant pacing mode ('co_write' default or 'full_issue')."},
            "cast_sheet_engine_id": {"type": "string", "description": "Optional locked image engine ID for cast sheets."},
            "cast_sheet_model": {"type": "string", "description": "Optional locked model ID for cast sheets."},
            "style_preset": {"type": "string", "description": "Optional built-in style preset ID."},
        },
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "load_sample_issue",
        "Load or create the built-in zero-GPU sample issue ('neon-circuit-sample') for immediate exploration.",
        {},
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "director_chat",
        "Have a non-mutating conversation with PanelPress's built-in Director / Showrunner LLM to brainstorm plot, beats, or edits.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "prompt": {"type": "string", "description": "Message or creative direction for the Director."},
            "engine_id": {"type": "string", "description": "Optional writer engine override."},
            "model": {"type": "string", "description": "Optional writer model override."},
            "thread_id": {"type": "string", "description": "Optional chat thread ID."},
            "active_page_number": {"type": "integer", "description": "Currently focused page number."},
            "active_slot_id": {"type": "string", "description": "Currently focused slot ID (e.g. 's1')."},
        },
        required=["slug", "prompt"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "director_turn",
        "Send a structured instruction to PanelPress's autonomous AI Showrunner to draft cast, script panels, render, composite, or run QA according to autonomy_level.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "prompt": {"type": "string", "description": "Production directive for the Showrunner."},
            "autonomy_level": {"type": "integer", "description": "Optional override 1..5."},
            "engine_id": {"type": "string", "description": "Optional writer engine override."},
            "model": {"type": "string", "description": "Optional writer model override."},
            "thread_id": {"type": "string", "description": "Optional chat thread ID."},
            "active_page_number": {"type": "integer", "description": "Currently focused page number."},
            "active_slot_id": {"type": "string", "description": "Currently focused slot ID."},
            "max_steps": {"type": "integer", "description": "Max tool steps (1..18, default 14)."},
        },
        required=["slug", "prompt"],
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "cancel_director_turn",
        "Cancel an active autonomous director_turn (Showrunner) execution on a project.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "turn_id": {"type": "string", "description": "Optional specific turn_id to cancel."},
        },
        required=["slug"],
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "manage_plan",
        "List pending/applied Showrunner ActionPlans or approve, reject, or cancel a specific plan_id.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "action": {
                "type": "string",
                "enum": ["list", "approve", "reject", "cancel"],
                "description": "Operation to perform on project ActionPlans.",
            },
            "plan_id": {"type": "string", "description": "Required when action is approve, reject, or cancel."},
            "reason": {"type": "string", "description": "Optional rejection reason."},
            "override_locked": {"type": "boolean", "description": "Override locked slots during approval (default false)."},
        },
        required=["slug", "action"],
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "upsert_cast",
        "Create or update a Cast Bible character profile in a project without overwriting existing characters or reference sheets.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "profile_id": {"type": "string", "description": "Character ID slug (e.g. 'nova-lin')."},
            "name": {"type": "string", "description": "Character display name."},
            "canonical_hair_lock": {"type": "string", "description": "Exact locked hair style and color."},
            "default_wardrobe": {"type": "string", "description": "Canonical outfit description."},
            "accessories": {"type": "string", "description": "Distinctive props, eyewear, cybernetics, etc."},
            "art_style": {"type": "string", "description": "Per-character rendering style lock."},
            "palette_locks": {"type": "array", "items": {"type": "string"}, "description": "Locked color/trait tokens."},
            "sheet_layout": {
                "type": "string",
                "enum": ["auto", "portrait", "turnaround"],
                "description": "Reference sheet layout mode.",
            },
            "sheet_notes": {"type": "string", "description": "Extra character design guidance."},
            "voice_description": {"type": "string", "description": "Voice casting description for Audio Drama."},
            "voice_id": {"type": "string", "description": "Optional TTS voice preset ID (e.g. 'bf_emma', 'am_adam', 'default')."},
            "voice_speed": {"type": "number", "description": "Speech cadence multiplier 0.7-1.4 (default 1.0)."},
            "voice_engine_id": {"type": "string", "description": "Optional per-character TTS engine ID override (e.g. 'local-chatterbox' or 'local-kokoro')."},
            "voice_exaggeration": {"type": "number", "description": "Expressive emotional intensity 0.25-2.0 for Chatterbox/ElevenLabs (default 0.5)."},
            "voice_cfg_weight": {"type": "number", "description": "Pace/prompt adherence 0.0-1.0 for Chatterbox (default 0.5)."},
            "archetype": {"type": "string", "description": "Narrative archetype (Director Chat only, never sent to image generators)."},
            "personality": {"type": "string", "description": "Personality, goals, flaws (Director Chat only)."},
            "speech_style": {"type": "string", "description": "Dialogue cadence and quirks (Director Chat only)."},
            "relationships": {"type": "string", "description": "Dynamics with other cast members (Director Chat only)."},
            "sheet_engine_id": {"type": "string", "description": "Optional locked image engine ID for this character's sheets."},
            "sheet_model": {"type": "string", "description": "Optional locked model ID for this character's sheets."},
            "wardrobe_states": {
                "type": "object",
                "description": "Map of state_id -> CastWardrobeState ({id, label, wardrobe, accessories, sheet_notes, sheet_paths}).",
            },
        },
        required=["slug", "profile_id", "name"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "upsert_worldbook_entry",
        "Create or update a keyword-triggered or always-on Worldbook lore/rule entry on a project.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "entry_id": {"type": "string", "description": "Optional existing entry ID to update."},
            "title": {"type": "string", "description": "Short entry title."},
            "category": {
                "type": "string",
                "enum": ["world_rule", "faction", "location", "relationship", "prop", "tone"],
            },
            "keywords": {"type": "array", "items": {"type": "string"}, "description": "Trigger keywords."},
            "always_on": {"type": "boolean", "description": "Inject on every turn regardless of keywords."},
            "enabled": {"type": "boolean", "description": "Enable/disable entry without deleting."},
            "priority": {"type": "integer", "description": "Priority 0-100 under character budget."},
            "content": {"type": "string", "description": "Lore or rule content (up to 1500 chars)."},
        },
        required=["slug", "title", "content"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "update_authors_note",
        "Update the project's depth-injected Author's Note and Co-Write story options setting.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "content": {"type": "string", "description": "Author's Note directives."},
            "enabled": {"type": "boolean", "description": "Enable/disable Author's Note injection."},
            "depth": {"type": "integer", "description": "History depth (0-6) from end of thread."},
            "plain_text_only": {"type": "boolean", "description": "Ask writer to avoid Markdown asterisks/emphasis."},
            "suggest_story_options": {"type": "boolean", "description": "Enable 2-3 clickable next-beat options in Co-Write mode."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "render_cast_sheet",
        "Generate (or pin) a Cast Bible reference turnaround/portrait sheet for character identity consistency.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "profile_id": {"type": "string", "description": "Cast profile ID."},
            "state_id": {"type": "string", "description": "Optional wardrobe_states look key (anchors to base portrait)."},
            "engine_id": {"type": "string", "description": "Image engine ID."},
            "model": {"type": "string", "description": "Optional model override."},
            "sheet_layout": {"type": "string", "enum": ["auto", "portrait", "turnaround"]},
            "art_style": {"type": "string", "description": "Optional art style override."},
            "sheet_notes": {"type": "string", "description": "Optional extra notes."},
            "seed": {"type": "integer", "description": "Optional RNG seed."},
            "auto_qa": {"type": "boolean", "description": "Run Cast-Sheet QA automatically (default true)."},
            "auto_heal": {"type": "boolean", "description": "Auto-heal failed sheets (default true)."},
            "async_mode": {
                "type": "boolean",
                "default": False,
                "description": "Queue cast sheet generation in background and immediately return job_id for get_job_status polling (default false).",
            },
        },
        required=["slug", "profile_id"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "add_page",
        "Add a new comic page (or clone an existing page) to a project.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "Target page index (1-based)."},
            "template_id": {"type": "string", "description": "Koma-Wari template ID (default 'escalation_hero_insets')."},
            "scene_header": {"type": "string", "description": "Running folio scene header text."},
            "clone_from_page": {"type": "integer", "description": "Optional existing page number to clone."},
        },
        required=["slug", "page_number"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "update_page_slots",
        (
            "Patch a page's template_id, scene_header, cover_meta, and/or individual slot prompts and lettering. "
            "Set panel_type='character' (default) with character_profile_ids to enable Cast Bible reference locks, "
            "or panel_type='environment' to disable character locks. "
            "Lettering fields: balloons=[{speaker, text, style ('speech'|'thought'|'shout'|'whisper'), "
            "position ('auto'|'top_left'|'top_right'|'bottom_left'|'bottom_right'|'top_center'|'bottom_center'), "
            "coords: [x0,y0,x1,y1], tail_target: [x,y]}], "
            "captions=[{text, position ('auto'|'top'|'bottom'|'top_left'|'top_right'|'bottom_left'|'bottom_right'), coords: [x0,y0,x1,y1]}], "
            "sfx=[{text, position, coords: [x,y], color: '#fd79a8', outline_color: '#10131a'}]."
        ),
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "Target 1-based page number."},
            "template_id": {"type": "string", "description": "Optional new Koma-Wari template ID (see list_templates)."},
            "scene_header": {"type": "string", "description": "Optional running folio header."},
            "cover_meta": {"type": "object", "description": "Optional cover/back-cover metadata fields."},
            "slots": {
                "type": "object",
                "description": (
                    "Map of slot_id ('s1', 's2', ...) to partial updates: chunks[4] "
                    "([subject_pose, wardrobe_props, lighting_mood, medium_camera]), "
                    "panel_type ('character'|'environment'), "
                    "shot_scale ('wide_shot'|'medium_shot'|'medium_close_up'|'close_up'|'extreme_close_up'), "
                    "character_profile_ids (list[str]), character_states (object mapping profile_id -> state_id), "
                    "balloons (list[object]), captions (list[object]), "
                    "sfx (list[object]), crop_center ([x, y] in 0..1), model (str)."
                ),
            },
        },
        required=["slug", "page_number"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "render_slot",
        "Render artwork for a single panel slot (pass page_number when slot_id is 's1' etc.). Set async_mode=true for slow local/Tiiny NPU renders (e.g. 5-6 min Qwen-Image-2.1) to receive a job_id immediately and poll via get_job_status. Returns take info or status='approval_needed' if human UI approval is required.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number (recommended when passing 's1')."},
            "engine_id": {"type": "string", "description": "Optional image engine override."},
            "model": {"type": "string", "description": "Optional model checkpoint override."},
            "seed": {"type": "integer", "description": "Optional RNG seed."},
            "steps": {"type": "integer", "description": "Optional inference steps (1..150)."},
            "cfg_scale": {"type": "number", "description": "Optional CFG scale."},
            "run_qa": {"type": "boolean", "description": "Run panel Vision QA immediately after render."},
            "override_locked": {"type": "boolean", "description": "Allow overwriting a locked slot."},
            "async_mode": {
                "type": "boolean",
                "description": "Queue render in background and immediately return job_id for get_job_status polling (default false).",
            },
        },
        required=["slug", "slot_id"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "get_job_status",
        "Poll an asynchronous render_slot, inpaint_slot, render_cast_sheet, or render_location_sheet job created with async_mode=true.",
        {
            "job_id": {"type": "string", "description": "Job ID returned by an async_mode=true job."},
        },
        required=["job_id"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "cancel_job",
        "Cancel an active asynchronous render, inpaint, cast-sheet, or location-sheet job.",
        {
            "job_id": {"type": "string", "description": "Job ID returned by an async_mode=true job."},
        },
        required=["job_id"],
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "inpaint_slot",
        "Perform localized Directive-5 masked inpainting on a panel's active render. Requires valid >=64x64 mask with >=100 active pixels (>127 alpha/luma) via mask_b64 (or mask_path).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "mask_b64": {"type": "string", "description": "Base64-encoded PNG alpha/luma mask (white > 127 = edit area)."},
            "mask_path": {"type": "string", "description": "Project-relative mask image path (alternative to mask_b64)."},
            "prompt": {"type": "string", "description": "Localized replacement/edit prompt."},
            "negative_prompt": {"type": "string", "description": "Optional negative prompt."},
            "strength": {"type": "number", "description": "Denoise strength (0.01..1.0, default 0.42)."},
            "auto_align": {"type": "boolean", "description": "Auto-align mask to active panel dimensions / 64px."},
            "engine_id": {"type": "string", "description": "Optional image engine override."},
            "model": {"type": "string", "description": "Optional model override."},
            "seed": {"type": "integer", "description": "Optional RNG seed."},
            "async_mode": {
                "type": "boolean",
                "default": False,
                "description": "Queue inpaint in background and immediately return job_id for get_job_status polling (default false).",
            },
        },
        required=["slug", "slot_id"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "switch_take",
        "Switch a slot's active render take (rollback or choose between previous renders / inpaints).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "render_id": {"type": "string", "description": "Target render_id to activate."},
            "page_number": {"type": "integer", "description": "1-based page number."},
        },
        required=["slug", "slot_id", "render_id"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "composite_page",
        "Composite a page's Koma-Wari panels, lettering balloons, captions, SFX, and masthead/dossier chrome into a 1280x1816 print-ready page PNG.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "save_snapshot": {"type": "boolean", "description": "Save a page snapshot before compositing."},
        },
        required=["slug", "page_number"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "run_page_critic",
        "Run Page Critic checks (balloon/face overlap, tail bounds, reading order, SFX spelling, cross-panel consistency) on a composited page.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "use_vlm": {"type": "boolean", "description": "Include online VLM spread inspection when available (default true)."},
        },
        required=["slug", "page_number"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "auto_polish_page",
        "Self-healing page polish: snapshots the page, optionally heals OCR-detected baked subtitles via targeted inpaint/reroll, automatically fixes Page Critic lettering/SFX/bounds/reading-order defects, re-composites, and returns before/after critic scores.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "use_vlm": {"type": "boolean", "description": "Run VLM critic verification after polishing (default false for fast deterministic polish)."},
            "save_snapshot": {"type": "boolean", "description": "Save a reversible snapshot before applying fixes (default true)."},
            "heal_ocr_baked_text": {"type": "boolean", "description": "Scan slots with Tiiny PP-OCRv6 and auto-erase baked subtitles via targeted inpaint or clean reroll (default false)."},
            "ocr_heal_engine_id": {"type": "string", "description": "Optional image engine ID override for OCR self-healing."},
        },
        required=["slug", "page_number"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "inspect_image",
        "Fetch a rendered panel, cast sheet, audit crop, or composited page PNG from a project and return it as a native image block so you can visually inspect it for defects.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "rel_path": {
                "type": "string",
                "description": "Project-relative path (e.g. 'pages/page_001.png', 'panels/p1_s1_ren_abc.png', 'cast/hero_sheet_ren_abc.png').",
            },
            "max_dim": {
                "type": "integer",
                "description": "Resize longest edge to at most max_dim px (128..2048, default 1024) for compact transport.",
            },
        },
        required=["slug", "rel_path"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "export_issue",
        "Export a comic project as a 300 DPI Tankobon PDF, ComicInfo.xml CBZ archive, or 800px Webtoon vertical-scroll ZIP.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "format": {
                "type": "string",
                "enum": ["pdf", "cbz", "webtoon"],
                "description": "Export format ('pdf', 'cbz', or 'webtoon').",
            },
            "page_numbers": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional subset of 1-based page numbers.",
            },
            "webtoon_mode": {
                "type": "string",
                "enum": ["panels", "pages"],
                "description": "For webtoon export: 'panels' (default) or 'pages'.",
            },
        },
        required=["slug", "format"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "update_project",
        "Update project metadata, autonomy level, reading direction, render mode, typography fonts, chrome colors, or default engines.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "title": {"type": "string", "description": "Updated comic title."},
            "subtitle": {"type": "string", "description": "Updated subtitle."},
            "issue_badge": {"type": "string", "description": "Updated cover issue badge."},
            "synopsis": {"type": "string", "description": "Updated story synopsis."},
            "autonomy_level": {"type": "integer", "description": "Showrunner autonomy 1..5."},
            "writing_pacing": {"type": "string", "enum": ["co_write", "full_issue"], "description": "Assistant pacing mode ('co_write' or 'full_issue')."},
            "default_image_engine_id": {"type": "string", "description": "Default image engine ID (or null to clear)."},
            "default_writer_engine_id": {"type": "string", "description": "Default writer/VLM engine ID (or null to clear)."},
            "cast_sheet_engine_id": {"type": "string", "description": "Locked cast-sheet engine ID (or null to clear)."},
            "cast_sheet_model": {"type": "string", "description": "Locked cast-sheet model ID (or null to clear)."},
            "director_notes": {"type": "string", "description": "Persistent director notes."},
            "render_mode": {"type": "string", "enum": ["color", "bw_manga"], "description": "Color or B&W manga mode."},
            "reading_direction": {"type": "string", "enum": ["ltr", "rtl"], "description": "Panel/balloon reading order."},
            "narrator_voice_description": {"type": "string", "description": "Audio Drama narrator voice prompt."},
            "telemetry_enabled": {"type": "boolean", "description": "Enable local telemetry logging."},
            "dialogue_font": {"type": "string", "description": "Dialogue lettering font ID."},
            "sfx_font": {"type": "string", "description": "SFX lettering font ID."},
            "title_font": {"type": "string", "description": "Title/chrome font ID."},
            "style_preset": {"type": "string", "description": "Built-in style preset ID (or null to clear)."},
            "page_chrome": {"type": "object", "description": "Page chrome colors, border_width, and border_style."},
            "tone_harmonization": {"type": "boolean", "description": "Harmonize panel tones during compositing."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "delete_project",
        "Permanently delete a comic project directory from the studio workspace (refuses 409 if jobs or Showrunner turns are running).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "delete_page",
        "Delete an existing 1-based page from a project and renumber remaining pages.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "Exact 1-based page number to delete (>= 1)."},
        },
        required=["slug", "page_number"],
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "run_slot_qa",
        "Run deterministic CV + optional VLM Quality Assurance audit (with optional auto-reroll) on a slot's active render.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "use_vlm": {"type": "boolean", "description": "Use VLM vision inspection when available (default true)."},
            "vlm_model": {"type": "string", "description": "Optional VLM model override."},
            "engine_id": {"type": "string", "description": "Optional engine override."},
            "auto_reroll": {"type": "boolean", "description": "Automatically reroll if QA fails (default false)."},
            "max_rerolls": {"type": "integer", "description": "Max auto-reroll attempts (0..3, default 2)."},
            "seed_bump": {"type": "integer", "description": "Seed increment per reroll (default 17)."},
            "override_locked": {"type": "boolean", "description": "Allow QA/reroll on locked slots (default false)."},
        },
        required=["slug", "slot_id"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "autofix_slot",
        "Automatically run Directive-5 masked inpainting to repair defects identified by the slot's latest QA report.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "engine_id": {"type": "string", "description": "Optional image engine override."},
            "override_locked": {"type": "boolean", "description": "Allow autofix on locked slots (default false)."},
        },
        required=["slug", "slot_id"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "lock_slot",
        "Lock or unlock a panel slot or set its approval_state ('draft', 'approved').",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "locked": {"type": "boolean", "description": "Explicit lock state (omit to toggle)."},
            "approval_state": {
                "type": "string",
                "enum": ["draft", "approved"],
                "description": "Optional approval state ('draft' or 'approved').",
            },
        },
        required=["slug", "slot_id"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "crop_slot",
        "Extract a 100% native-resolution 512x512 audit crop around normalized [x, y] coordinates for a slot's render.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "crop_center": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Normalized [x, y] crop center in [0.0, 1.0] (default [0.5, 0.35]).",
            },
            "render_id": {"type": "string", "description": "Optional specific render_id to crop (defaults to active render)."},
        },
        required=["slug", "slot_id"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "lint_script",
        "Lint project panel scripts, balloons, captions, and character/location references; optionally auto-clean non-blocking hygiene issues.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "auto_clean": {"type": "boolean", "description": "Automatically clean fixable script issues (default true)."},
            "strict": {"type": "boolean", "description": "Return HTTP 422 if blocking lint issues remain (default false)."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "list_locations",
        "List all Location Bible entries (recurring environments, lighting moods, and reference sheets) in a project.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "upsert_location",
        "Create or update a Location Bible entry in a project while preserving existing location reference sheets.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "name": {"type": "string", "description": "Location display name."},
            "id": {"type": "string", "description": "Optional location ID slug (derived from name if omitted)."},
            "visual_description": {"type": "string", "description": "Architectural and environmental visual details."},
            "lighting_mood": {"type": "string", "description": "Canonical lighting and atmosphere."},
            "ambient_mood": {"type": "string", "description": "Audio Drama ambient soundbed mood."},
            "art_style": {"type": "string", "description": "Per-location art style override."},
            "notes": {"type": "string", "description": "Extra continuity/staging notes."},
        },
        required=["slug", "name"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "delete_location",
        "Delete a Location Bible entry from a project and clear references to it on panel slots.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "location_id": {"type": "string", "description": "Location ID to delete."},
        },
        required=["slug", "location_id"],
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "render_location_sheet",
        "Generate an environment establishing reference sheet for a Location Bible entry. Supports async_mode=true for slow local/Tiiny NPU renders.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "location_id": {"type": "string", "description": "Location ID."},
            "engine_id": {"type": "string", "description": "Optional image engine override."},
            "model": {"type": "string", "description": "Optional model override."},
            "seed": {"type": "integer", "description": "Optional RNG seed."},
            "width": {"type": "integer", "description": "Image width (256..2048, default 1024)."},
            "height": {"type": "integer", "description": "Image height (256..2048, default 640)."},
            "async_mode": {
                "type": "boolean",
                "default": False,
                "description": "Queue location sheet render in background and immediately return job_id for get_job_status polling (default false).",
            },
        },
        required=["slug", "location_id"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "get_chapter_outline",
        "Fetch the Longform Chapter Engine scene beat outline for a project.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "put_chapter_outline",
        "Replace a project's Longform Chapter Engine scene beat outline.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "scenes": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Ordered list of ChapterSceneBeat objects (title, page_start, page_end, act, location_id, character_ids, dramatic_goal, pacing_mode, beat_summary).",
            },
        },
        required=["slug", "scenes"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "get_chapter_continuity",
        "Fetch the Longform Chapter Engine continuity state (time of day, weather, active location, character states, plot facts).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "put_chapter_continuity",
        "Update a project's Longform Chapter Engine continuity state.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "current_time_of_day": {"type": "string", "description": "Current scene time of day."},
            "weather": {"type": "string", "description": "Current weather/atmosphere."},
            "active_location_id": {"type": "string", "description": "Active Location Bible ID (or empty string to clear)."},
            "character_states": {"type": "object", "description": "Map of character_id -> current status/wardrobe/injury state."},
            "plot_facts": {"type": "array", "items": {"type": "string"}, "description": "Established continuity facts."},
            "last_updated_page": {"type": "integer", "description": "1-based page number last updated."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "start_chapter",
        "Start the autonomous Longform Chapter Production pipeline (cast/location sheets, panel rendering, QA/autofix, compositing, critic, audio, PDF export).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "routing_mode": {"type": "string", "enum": ["hybrid", "project_default"], "description": "Engine routing strategy."},
            "engine_id": {"type": "string", "description": "Optional image engine override."},
            "cast_sheet_model": {"type": "string", "description": "Optional cast-sheet model override."},
            "greenlight_checkpoint": {"type": "boolean", "description": "Pause after reference sheets for greenlight_chapter approval."},
            "pipeline_mode": {"type": "string", "enum": ["overlapped", "sequential"], "description": "Pipeline execution mode."},
            "auto_clean_script": {"type": "boolean", "description": "Auto-clean lint issues before rendering (default true)."},
            "strict_lint": {"type": "boolean", "description": "Abort if blocking script lint issues exist (default false)."},
            "audit_existing_cast_sheets": {"type": "boolean", "description": "Audit pre-existing cast sheets before rendering."},
            "run_qa": {"type": "boolean", "description": "Run slot QA during chapter production (default true)."},
            "max_autofix_per_slot": {"type": "integer", "description": "Max autofix attempts per slot (0..2, default 1)."},
            "run_audio": {"type": "boolean", "description": "Synthesize audio drama tracks during production (default true)."},
            "export_pdf": {"type": "boolean", "description": "Export 300 DPI Tankobon PDF upon completion (default true)."},
            "force_rerender": {"type": "boolean", "description": "Force rerendering already-rendered slots (default false)."},
            "page_start": {"type": "integer", "description": "Optional starting 1-based page number."},
            "page_end": {"type": "integer", "description": "Optional ending 1-based page number."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "get_chapter_status",
        "Check the current progress, stage, and status of a project's Longform Chapter Production job.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "pause_chapter",
        "Pause a running Longform Chapter Production job.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "resume_chapter",
        "Resume a paused Longform Chapter Production job.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "greenlight_chapter",
        "Approve the greenlight checkpoint on a paused Longform Chapter Production job so interior page rendering proceeds.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "cancel_chapter",
        "Cancel an active or paused Longform Chapter Production job.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "clone_chapter",
        "Clone an existing project into a sequential next-chapter project carrying over cast, locations, and optional continuity/wardrobe updates.",
        {
            "slug": {"type": "string", "description": "Source project slug."},
            "new_slug": {"type": "string", "description": "Optional slug for the cloned next chapter."},
            "title": {"type": "string", "description": "Optional title for the cloned chapter."},
            "subtitle": {"type": "string", "description": "Optional subtitle."},
            "issue_badge": {"type": "string", "description": "Optional issue badge (e.g. 'ISSUE #02')."},
            "synopsis": {"type": "string", "description": "Optional synopsis."},
            "page_count": {"type": "integer", "description": "Initial page count (1..64, default 1)."},
            "include_covers": {"type": "boolean", "description": "Include front/back cover pages."},
            "initial_template": {"type": "string", "description": "Initial interior template ID (default 'establishing_5panel')."},
            "carry_character_states": {"type": "boolean", "description": "Carry continuity character_states (default true)."},
            "wardrobe_updates": {"type": "object", "description": "Map of profile_id -> updated default_wardrobe."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "get_playback_script",
        "Compile the ordered Audio Drama playback beat script (dialogue, narration, SFX, ambient mood) for a project.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "voice_mode": {"type": "string", "enum": ["cast", "single"], "description": "Use Cast Bible voices ('cast', default) or a single narrator voice."},
            "single_voice_instruct": {"type": "string", "description": "Voice prompt when voice_mode='single'."},
            "include_sfx": {"type": "boolean", "description": "Include SFX stinger beats (default true)."},
            "start_page": {"type": "integer", "description": "1-based starting page (default 1)."},
            "engine_id": {"type": "string", "description": "Optional TTS engine override."},
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "synthesize_playback",
        "Synthesize cached WAV audio for one or up to 6 Audio Drama playback beats (pass beat_id or beat_ids from get_playback_script).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "beat_id": {"type": "string", "description": "Single playback beat_id to synthesize."},
            "beat_ids": {"type": "array", "items": {"type": "string"}, "description": "Up to 6 playback beat_ids to synthesize."},
            "voice_mode": {"type": "string", "enum": ["cast", "single"], "description": "Cast voices ('cast', default) or single narrator."},
            "single_voice_instruct": {"type": "string", "description": "Voice prompt when voice_mode='single'."},
            "include_sfx": {"type": "boolean", "description": "Include SFX stinger beats (default true)."},
            "start_page": {"type": "integer", "description": "1-based starting page (default 1)."},
            "engine_id": {"type": "string", "description": "Optional TTS engine override."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "auto_cast_voices",
        "Automatically assign expressive Audio Drama voice_description profiles and distinct non-colliding voice_ids to Cast Bible characters.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "overwrite": {"type": "boolean", "description": "Overwrite existing character voice descriptions and voice IDs (default false)."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "list_styles",
        "List all comic visual style presets (fonts, border chrome, render_mode, reading_direction, SFX colors, and visual DNA).",
        {},
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "get_craft_recipes",
        "Return modern comic cinematography, lighting/color-script, dialogue pacing, and page-rhythm craft recipes.",
        {
            "style_preset": {"type": "string", "description": "Optional style preset ID to rank matching recipes."},
            "beat_type": {"type": "string", "description": "Optional dramatic beat (opening, dialogue, clash, climax, decompression)."},
        },
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "list_engine_models",
        "List installed and recommended checkpoints/LoRAs for an engine (read-only; never installs or approves engines).",
        {
            "engine_id": {"type": "string", "description": "Configured engine ID (e.g. 'local-drawthings', 'local-npu')."},
            "include_catalog": {"type": "boolean", "description": "Include downloadable catalog entries (default false for compact output)."},
        },
        required=["engine_id"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "apply_style_preset",
        "Atomically apply a named comic style preset (fonts, chrome border, render_mode, reading_direction) to a project.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "style_preset": {"type": "string", "description": "Style preset ID or alias (e.g. 'ligne_claire_euro', 'ukiyoe_woodblock', 'retro_ova_anime')."},
        },
        required=["slug", "style_preset"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "render_page",
        "Render all missing (or targeted) slots on a page in sequence, returning per-slot status/job_ids while honoring human-only approval boundaries.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number to render."},
            "only_missing": {"type": "boolean", "description": "Skip slots that already have an active render (default true)."},
            "slot_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional subset of slot IDs (e.g. ['s1', 's3'])."},
            "engine_id": {"type": "string", "description": "Optional image engine override."},
            "model": {"type": "string", "description": "Optional checkpoint/model override."},
            "async_mode": {"type": "boolean", "description": "Queue each slot asynchronously and return job_ids (recommended on slow NPUs/GPUs)."},
        },
        required=["slug", "page_number"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "preview_voice",
        "Synthesize and cache a short voice preview clip for a Cast Bible character or custom voice description.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "text": {"type": "string", "description": "Short sample line to speak."},
            "cast_id": {"type": "string", "description": "Optional Cast Bible character ID."},
            "instruct": {"type": "string", "description": "Optional voice design instruction."},
            "voice": {"type": "string", "description": "Optional explicit voice ID override."},
            "speed": {"type": "number", "description": "Optional speech speed multiplier 0.7-1.4."},
            "exaggeration": {"type": "number", "description": "Optional Chatterbox/ElevenLabs expressive intensity 0.25-2.0."},
            "cfg_weight": {"type": "number", "description": "Optional Chatterbox pace adherence 0.0-1.0."},
            "style": {"type": "string", "enum": ["speech", "thought", "shout", "whisper"], "description": "Delivery style."},
            "engine_id": {"type": "string", "description": "Optional TTS engine override."},
        },
        required=["slug", "text"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "export_audio_drama",
        "Mix dialogue/captions, foley SFX, and sidechain-ducked ambient beds into a mastered full-issue WAV file under exports/.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "voice_mode": {"type": "string", "enum": ["cast", "single"], "description": "Use cast voices or a single narrator."},
            "include_sfx": {"type": "boolean", "description": "Include procedural/external foley SFX (default true)."},
            "include_ambient": {"type": "boolean", "description": "Include crossfaded sidechain-ducked ambient beds (default true)."},
            "voice_gain": {"type": "number", "description": "Voice mix gain 0.0-2.0 (default 1.0)."},
            "sfx_gain": {"type": "number", "description": "SFX mix gain 0.0-2.0 (default 0.78)."},
            "ambient_gain": {"type": "number", "description": "Ambient bed gain 0.0-1.0 (default 0.24)."},
            "stereo": {"type": "boolean", "description": "Render true spatial stereo WAV panned by panel/balloon position (default true)."},
            "reverb_amount": {"type": "number", "description": "Scene-aware room acoustics early-reflection amount 0.0-0.6 (default 0.18)."},
            "page_numbers": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional subset of 1-based page numbers to include (for teaser or chapter reels).",
            },
            "engine_id": {"type": "string", "description": "Optional TTS engine override."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "export_motion_comic_video",
        "Render a broadcast-ready H.264/AAC Motion Comic MP4 video (plus synced .srt/.vtt subtitle sidecars) synchronized to the Spatial Stereo Audio Drama with Ken Burns panel pans, spotlight dimming, and SFX impact shake.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "aspect_ratio": {"type": "string", "enum": ["landscape", "portrait", "square"], "description": "Output framing: landscape (1280x720), portrait (720x1280), or square (1080x1080)."},
            "fps": {"type": "integer", "description": "Frame rate 12-30 (default 24)."},
            "burn_subtitles": {"type": "boolean", "description": "Burn cinema lower-third subtitles for dialogue/captions (default false)."},
            "spotlight_dim": {"type": "number", "description": "Neighboring panel dimming 0.0-0.7 (default 0.34)."},
            "ken_burns_zoom": {"type": "number", "description": "Gentle push-in zoom per beat 0.0-0.18 (default 0.06)."},
            "sfx_shake": {"type": "boolean", "description": "Apply damped micro-camera shake on SFX beats (default true)."},
            "include_title_card": {"type": "boolean", "description": "Prepend an animated cinema title-card intro styled with the issue's fonts and chrome accent (default false)."},
            "title_card_sec": {"type": "number", "description": "Title card duration in seconds 1.0-6.0 (default 2.4)."},
            "voice_mode": {"type": "string", "enum": ["cast", "single"], "description": "Use cast voices or a single narrator."},
            "include_sfx": {"type": "boolean", "description": "Include foley SFX cues (default true)."},
            "include_ambient": {"type": "boolean", "description": "Include crossfaded sidechain-ducked ambient beds (default true)."},
            "stereo": {"type": "boolean", "description": "Render spatial stereo audio track (default true)."},
            "reverb_amount": {"type": "number", "description": "Room acoustics reverb 0.0-0.6 (default 0.18)."},
            "page_numbers": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional subset of 1-based page numbers to export as a teaser or chapter reel.",
            },
            "engine_id": {"type": "string", "description": "Optional TTS engine override."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "run_slot_shootout",
        "Run a non-destructive A/B Style & Model Shootout on a single slot: renders 2-4 style/model candidates with a shared seed, scores each via local QA + Tiiny OCR, and recommends the winner.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Target slot ID (e.g. 's1') or panel_id (e.g. 'p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number (default 1)."},
            "candidates": {
                "type": "array",
                "minItems": 2,
                "maxItems": 4,
                "description": "2 to 4 candidate specs: {label?, style_preset?, model?, engine_id?, steps?, cfg_scale?, seed?}.",
                "items": {"type": "object"},
            },
            "shared_seed": {"type": "integer", "description": "Optional shared seed for apples-to-apples comparison across candidates."},
            "run_qa": {"type": "boolean", "description": "Run local CV + OCR QA on every candidate take (default true)."},
            "override_locked": {"type": "boolean", "description": "Allow shootout on locked/approved slots (default false)."},
        },
        required=["slug", "slot_id", "candidates"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
    ),
    _tool_spec(
        "promote_shootout_winner",
        "Promote a winning A/B Shootout render to active_render_id on the slot, optionally applying its style preset to the project or pinning its model, and re-compositing the page.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Target slot ID or panel_id."},
            "render_id": {"type": "string", "description": "Winning candidate render_id returned by run_slot_shootout."},
            "page_number": {"type": "integer", "description": "Optional 1-based page number."},
            "apply_style_to_project": {"type": "boolean", "description": "Apply the winning candidate's style_preset across the whole project (default false)."},
            "pin_model_to_slot": {"type": "boolean", "description": "Pin the winning candidate's checkpoint model onto the slot (default false)."},
            "override_locked": {"type": "boolean", "description": "Allow promotion on locked/approved slots (default false)."},
        },
        required=["slug", "slot_id", "render_id"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "script_to_storyboard",
        "Compile a structured multi-scene script outline into Koma-Wari pages in one call, auto-selecting cinematic templates by beat count and pacing, and populating visual chunks, balloons, captions, SFX, and cast locks.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "scenes": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "description": "Ordered scene/page entries: {title?, template_id?, pacing?, location_id?, beats: [{description, subject_pose?, wardrobe_props?, lighting_mood?, medium_camera?, speaker?, dialogue?, dialogue_style?, caption?, sfx?, cast_ids?, panel_type?, shot_scale?}]}.",
                "items": {"type": "object"},
            },
            "style_preset": {"type": "string", "description": "Optional style preset ID to apply before storyboarding."},
            "replace_existing_empty": {
                "type": "boolean",
                "description": "Reuse Page 1 if it has no rendered panels or dialogue yet (default true).",
            },
        },
        required=["slug", "scenes"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "apply_slot_expression_preset",
        "Attach or adjust SDXL facial expression and speed LoRA sliders (smile, surprise, age, fix_hands, hyper_8step) cleanly on a slot while preserving other custom LoRAs.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Target slot ID (e.g. 's1')."},
            "page_number": {"type": "integer", "description": "1-based page number (default 1)."},
            "smile": {"type": "number", "description": "Optional Smiling Slider LoRA weight (-2.0 to 2.0; 0 removes it)."},
            "surprise": {"type": "number", "description": "Optional Surprised Look Slider LoRA weight (-2.0 to 2.0; 0 removes it)."},
            "age": {"type": "number", "description": "Optional Age Slider LoRA weight (-2.0 to 2.0; 0 removes it)."},
            "fix_hands": {"type": "boolean", "description": "Enable/disable Fix Hands Slider LoRA (weight 0.85)."},
            "hyper_8step": {"type": "boolean", "description": "Enable/disable Hyper SDXL 8-Step speed LoRA (weight 0.80)."},
            "clear_existing_sliders": {"type": "boolean", "description": "Remove all previously attached expression/speed slider LoRAs first (default false)."},
        },
        required=["slug", "slot_id"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "get_project_diagnostics",
        "Compile a single readiness summary for a project: cast-sheet coverage, unrendered slots, Page Critic scores, audio beat cache coverage, and exports.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
]

MCP_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "panelpress://catalog/styles",
        "name": "Style Presets Catalog",
        "description": "All PanelPress genre style presets (fonts, borders, chrome, SFX colors, visual DNA).",
        "mimeType": "application/json",
    },
    {
        "uri": "panelpress://catalog/templates",
        "name": "Koma-Wari Templates Catalog",
        "description": "All B5 1280x1816 Koma-Wari page layout templates and slot geometries.",
        "mimeType": "application/json",
    },
    {
        "uri": "panelpress://catalog/craft",
        "name": "Comic Craft Recipes",
        "description": "Empirical camera, lighting/color, dialogue pacing, and page-rhythm recipes.",
        "mimeType": "application/json",
    },
    {
        "uri": "panelpress://projects",
        "name": "Studio Projects Index",
        "description": "Summary list of all comic projects in the workspace.",
        "mimeType": "application/json",
    },
]

MCP_RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": "panelpress://projects/{slug}",
        "name": "Comic Project Summary",
        "description": "Compact state summary for a single comic project.",
        "mimeType": "application/json",
    },
]

MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "create_comic_issue",
        "description": "End-to-end comic production workflow from concept through cast sheets, layout, visual QA, and 300 DPI PDF export.",
        "arguments": [
            {"name": "concept", "description": "Story premise or pitch", "required": True},
            {"name": "style_preset", "description": "Preferred style preset ID", "required": False},
            {"name": "pages", "description": "Target page count (default 3)", "required": False},
        ],
    },
    {
        "name": "visual_style_shootout",
        "description": "Run a controlled multi-style visual benchmark comparing checkpoints, LoRAs, and comic presets.",
        "arguments": [
            {"name": "prompt", "description": "Shared subject/scene prompt", "required": True},
            {"name": "engine_id", "description": "Image engine ID to benchmark", "required": False},
        ],
    },
    {
        "name": "audit_and_polish_issue",
        "description": "Inspect diagnostics, Page Critic scores, and rendered PNGs, then repair weak panels and lettering.",
        "arguments": [
            {"name": "slug", "description": "Target project slug", "required": True},
        ],
    },
    {
        "name": "produce_audio_drama",
        "description": "Auto-cast distinct voices, synthesize dialogue/SFX/ambient stems, and export a mastered full-issue WAV.",
        "arguments": [
            {"name": "slug", "description": "Target project slug", "required": True},
            {"name": "engine_id", "description": "Optional TTS engine ID", "required": False},
        ],
    },
]


class PanelPressMCPServer:
    """Stateless JSON-RPC 2.0 dispatcher backed by any PanelPress HTTP client."""

    def __init__(self, client_factory: Callable[[], httpx.AsyncClient]) -> None:
        self._client_factory = client_factory
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._client_token: str | None = None
        self._client_lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        current_token = (os.environ.get("PANELPRESS_API_TOKEN") or "").strip()
        if self._client_lock is None or self._lock_loop is not loop:
            self._client_lock = asyncio.Lock()
            self._lock_loop = loop
        async with self._client_lock:
            if self._client is not None:
                is_closed = bool(getattr(self._client, "is_closed", False))
                same_loop = self._client_loop is loop and not loop.is_closed()
                same_token = self._client_token == current_token
                if not is_closed and same_loop and same_token:
                    return self._client
                old_client = self._client
                old_loop = self._client_loop
                self._client = None
                self._client_loop = None
                self._client_token = None
                if old_loop is loop and not bool(getattr(old_client, "is_closed", False)):
                    try:
                        if hasattr(old_client, "__aexit__"):
                            await old_client.__aexit__(None, None, None)
                        else:
                            await old_client.aclose()
                    except Exception:
                        pass

            client = self._client_factory()
            if hasattr(client, "__aenter__"):
                entered = await client.__aenter__()
                if entered is not None:
                    client = entered
            self._client = client
            self._client_loop = loop
            self._client_token = current_token
            return self._client

    async def aclose(self) -> None:
        client = self._client
        loop = self._client_loop
        self._client = None
        self._client_loop = None
        self._client_token = None
        if client is None:
            return
        running_loop: asyncio.AbstractEventLoop | None = None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if loop is not None and loop.is_closed():
            return
        if running_loop is not None and loop is not None and loop is not running_loop:
            return
        if not bool(getattr(client, "is_closed", False)):
            if hasattr(client, "__aexit__"):
                await client.__aexit__(None, None, None)
            else:
                await client.aclose()

    def list_tools(self) -> list[dict[str, Any]]:
        return list(MCP_TOOLS)

    async def handle_jsonrpc(self, payload: Any) -> Any:
        """Handle a single JSON-RPC message or batch list; return None for notifications."""
        if isinstance(payload, list):
            if not payload:
                return {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request: empty batch"},
                }
            responses = [await self._handle_one(item) for item in payload]
            filtered = [r for r in responses if r is not None]
            return filtered or None
        return await self._handle_one(payload)

    async def _handle_one(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params")
        if not isinstance(method, str) or not method:
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }

        # Notifications (no id) never produce a JSON-RPC response.
        if req_id is None or method.startswith("notifications/"):
            return None

        if method == "initialize":
            requested = params.get("protocolVersion") if isinstance(params, dict) else None
            negotiated = (
                requested
                if (isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS)
                else PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {"name": "panelpress", "version": __version__},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": MCP_RESOURCES}}
        if method == "resources/templates/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resourceTemplates": MCP_RESOURCE_TEMPLATES}}
        if method == "resources/read":
            uri = params.get("uri") if isinstance(params, dict) else None
            if not isinstance(uri, str) or not uri.strip():
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'uri' is required"},
                }
            res_out = await self.read_resource(uri.strip())
            if res_out is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Resource not found: {uri!r}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": res_out}
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": MCP_PROMPTS}}
        if method == "prompts/get":
            p_name = params.get("name") if isinstance(params, dict) else None
            p_args = (params.get("arguments") or {}) if isinstance(params, dict) else {}
            if not isinstance(p_name, str) or not p_name.strip():
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'name' is required"},
                }
            pr_out = self.get_prompt(p_name.strip(), p_args if isinstance(p_args, dict) else {})
            if pr_out is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown prompt: {p_name!r}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": pr_out}
        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'name' is required"},
                }
            tool_name = params["name"]
            args = params.get("arguments")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
                }
            known = {t["name"] for t in MCP_TOOLS}
            if tool_name not in known:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tool_name!r}"},
                }
            result = await self.call_tool(tool_name, args)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    async def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            client = await self._get_client()
            return await self._dispatch_tool(client, name, args)
        except ValueError as exc:
            return _text_result({"ok": False, "error": str(exc)}, is_error=True)
        except httpx.HTTPError as exc:
            return _text_result(
                {"ok": False, "error": f"PanelPress HTTP transport error: {exc}"},
                is_error=True,
            )
        except Exception as exc:
            return _text_result({"ok": False, "error": str(exc)}, is_error=True)

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[int, Any, bool]:
        resp = await client.request(
            method,
            path,
            json=json_body,
            params=params,
            headers=AGENT_HEADERS,
        )
        if resp.status_code == 202:
            data = resp.json()
            if isinstance(data, dict) and data.get("approval_needed"):
                engine_id = data.get("engine_id") or "protected-engine"
                guidance = {
                    "ok": False,
                    "status": "approval_needed",
                    "approval_needed": True,
                    "engine_id": engine_id,
                    "panel_id": data.get("panel_id"),
                    "error": data.get("error") or "Human UI approval required.",
                    "action_required": (
                        f"Protected engine '{engine_id}' requires human-only approval. "
                        "Ask the human user to open the PanelPress UI -> Engines drawer and click "
                        "Approve (+60m / 8h / 24h), then retry this call. Agents cannot grant approvals."
                    ),
                }
                return 202, guidance, False
            return 202, data, False
        if resp.status_code >= 400:
            return (
                resp.status_code,
                {"ok": False, "status_code": resp.status_code, "detail": _extract_error_detail(resp)},
                True,
            )
        return resp.status_code, resp.json(), False

    async def _dispatch_tool(
        self,
        client: httpx.AsyncClient,
        name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        if name == "list_engines":
            _, data, is_err = await self._request_json(client, "GET", "/api/engines")
            if not is_err and isinstance(data, dict) and bool(args.get("probe", False)):
                for eng in data.get("engines") or []:
                    eid = eng.get("id")
                    if eng.get("enabled") and eng.get("adapter") != "blueprint" and eid:
                        try:
                            await self._request_json(client, "POST", f"/api/engines/{eid}/probe")
                        except Exception:
                            pass
                _, data, is_err = await self._request_json(client, "GET", "/api/engines")
            if not is_err and isinstance(data, dict):
                has_unknown = any(
                    bool(eng.get("enabled"))
                    and eng.get("adapter") != "blueprint"
                    and ((eng.get("last_probe") or {}).get("status") in {None, "unknown"})
                    for eng in (data.get("engines") or [])
                )
                if has_unknown:
                    data["hint"] = (
                        "One or more enabled engines have status='unknown' (not probed yet). "
                        "Call probe_engine or list_engines(probe=true) to check live availability."
                    )
            return _text_result(data, is_error=is_err)

        if name == "probe_engine":
            target_eid = str(args.get("engine_id") or "").strip()
            if target_eid:
                _, data, is_err = await self._request_json(client, "POST", f"/api/engines/{target_eid}/probe")
                return _text_result(data, is_error=is_err)
            _, list_data, list_err = await self._request_json(client, "GET", "/api/engines")
            if list_err or not isinstance(list_data, dict):
                return _text_result(list_data, is_error=True)
            results: list[dict[str, Any]] = []
            for eng in list_data.get("engines") or []:
                eid = eng.get("id")
                if eng.get("enabled") and eng.get("adapter") != "blueprint" and eid:
                    _, pdata, _ = await self._request_json(client, "POST", f"/api/engines/{eid}/probe")
                    results.append(pdata if isinstance(pdata, dict) else {"engine_id": eid, "raw": pdata})
            return _text_result({"ok": True, "probed": results})

        if name == "list_styles":
            _, data, is_err = await self._request_json(client, "GET", "/api/style-presets")
            return _text_result(data, is_error=is_err)

        if name == "get_craft_recipes":
            qparams = {k: v for k, v in args.items() if k in {"style_preset", "beat_type"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "GET", "/api/craft/recipes", params=qparams or None
            )
            return _text_result(data, is_error=is_err)

        if name == "list_engine_models":
            engine_id = _validate_identifier(args.get("engine_id"), name="engine_id")
            inc_cat = bool(args.get("include_catalog", False))
            _, data, is_err = await self._request_json(
                client,
                "GET",
                f"/api/engines/{engine_id}/models",
                params={"include_catalog": str(inc_cat).lower()},
            )
            return _text_result(data, is_error=is_err)

        if name == "list_templates":
            _, data, is_err = await self._request_json(client, "GET", "/api/health")
            if not is_err and isinstance(data, dict):
                templates_raw = data.get("koma_templates") or {}
                compact_templates: dict[str, Any] = {}
                for tid, meta in templates_raw.items():
                    if not isinstance(meta, dict):
                        continue
                    compact_templates[tid] = {
                        "description": meta.get("description"),
                        "is_cover": meta.get("is_cover"),
                        "cover_role": meta.get("cover_role"),
                        "slot_count": meta.get("slot_count"),
                        "inset_slots": meta.get("inset_slots") or [],
                        "slots": [
                            {
                                "slot_id": s.get("slot_id"),
                                "role": s.get("role"),
                                "is_inset": s.get("is_inset"),
                                "native_size": s.get("native_size"),
                            }
                            for s in (meta.get("slots") or [])
                            if isinstance(s, dict)
                        ],
                    }
                return _text_result(
                    {
                        "ok": True,
                        "templates": compact_templates,
                        "template_aliases": data.get("template_aliases") or {},
                    }
                )
            return _text_result(data, is_error=is_err)

        if name == "get_job_status":
            job_id = str(args.get("job_id") or "").strip()
            if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id or "\x00" in job_id:
                raise ValueError("job_id is required and must be a safe identifier")
            _, data, is_err = await self._request_json(client, "GET", f"/api/jobs/{job_id}")
            return _text_result(data, is_error=is_err)

        if name == "cancel_job":
            job_id = str(args.get("job_id") or "").strip()
            if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id or "\x00" in job_id:
                raise ValueError("job_id is required and must be a safe identifier")
            _, data, is_err = await self._request_json(client, "DELETE", f"/api/jobs/{job_id}")
            return _text_result(data, is_error=is_err)

        if name == "list_projects":
            _, data, is_err = await self._request_json(client, "GET", "/api/projects")
            return _text_result(data, is_error=is_err)

        if name == "load_sample_issue":
            _, data, is_err = await self._request_json(client, "POST", "/api/projects/sample")
            if not is_err and isinstance(data, dict) and isinstance(data.get("project"), dict):
                data = {"ok": True, "created": data.get("created"), "project": _summarize_project(data["project"])}
            return _text_result(data, is_error=is_err)

        if name == "create_project":
            payload = {k: v for k, v in args.items() if v is not None}
            _, data, is_err = await self._request_json(client, "POST", "/api/projects", json_body=payload)
            if not is_err and isinstance(data, dict) and isinstance(data.get("project"), dict):
                data = {"ok": True, "project": _summarize_project(data["project"])}
            return _text_result(data, is_error=is_err)

        slug = validate_slug(str(args.get("slug") or ""))

        if name == "get_project":
            _, data, is_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if (
                not is_err
                and not bool(args.get("full", False))
                and isinstance(data, dict)
                and isinstance(data.get("project"), dict)
            ):
                data = {"ok": True, "project": _summarize_project(data["project"])}
            return _text_result(data, is_error=is_err)

        if name == "director_chat":
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                raise ValueError("prompt is required")
            payload = {
                k: v
                for k, v in args.items()
                if k != "slug" and v is not None
            }
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/director/chat", json_body=payload
            )
            if not is_err and isinstance(data, dict):
                compact = {
                    "ok": data.get("ok", True),
                    "mode": data.get("mode"),
                    "model": data.get("model"),
                    "content": data.get("content"),
                    "plan_preview": data.get("plan_preview"),
                }
                return _text_result(compact)
            return _text_result(data, is_error=is_err)

        if name == "director_turn":
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                raise ValueError("prompt is required")
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/showrunner/turn", json_body=payload
            )
            if not is_err and isinstance(data, dict):
                compact = {
                    k: v
                    for k, v in data.items()
                    if k != "project"
                }
                return _text_result(compact)
            return _text_result(data, is_error=is_err)

        if name == "cancel_director_turn":
            raw_turn_id = args.get("turn_id")
            turn_id = str(raw_turn_id).strip() if raw_turn_id is not None else ""
            body = {"turn_id": turn_id} if turn_id else {}
            _, data, is_err = await self._request_json(
                client,
                "POST",
                f"/api/projects/{slug}/showrunner/cancel",
                json_body=body,
            )
            return _text_result(data, is_error=is_err)

        if name == "manage_plan":
            action = str(args.get("action") or "").strip().lower()
            if action not in {"list", "approve", "reject", "cancel"}:
                raise ValueError("action must be one of: list, approve, reject, cancel")
            if action == "list":
                _, data, is_err = await self._request_json(client, "GET", f"/api/projects/{slug}/plans")
                return _text_result(data, is_error=is_err)
            plan_id = str(args.get("plan_id") or "").strip()
            if not plan_id:
                raise ValueError("plan_id is required for approve, reject, or cancel")
            body: dict[str, Any] = {}
            if action == "approve" and "override_locked" in args:
                body["override_locked"] = bool(args["override_locked"])
            elif action == "reject" and args.get("reason") is not None:
                body["reason"] = str(args["reason"])
            _, data, is_err = await self._request_json(
                client,
                "POST",
                f"/api/projects/{slug}/plans/{plan_id}/{action}",
                json_body=body or None,
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "upsert_cast":
            profile_id = str(args.get("profile_id") or "").strip()
            char_name = str(args.get("name") or "").strip()
            if not profile_id or not char_name:
                raise ValueError("profile_id and name are required")
            payload: dict[str, Any] = {"name": char_name}
            for field in (
                "canonical_hair_lock",
                "palette_locks",
                "negative_hair_bans",
                "default_wardrobe",
                "accessories",
                "voice_description",
                "voice_id",
                "voice_speed",
                "voice_engine_id",
                "voice_exaggeration",
                "voice_cfg_weight",
                "voice_ref_audio_path",
                "voice_ref_text",
                "archetype",
                "personality",
                "speech_style",
                "relationships",
                "lora_name",
                "lora_strength",
                "art_style",
                "sheet_layout",
                "sheet_pose",
                "sheet_notes",
                "sheet_engine_id",
                "sheet_model",
                "wardrobe_states",
            ):
                if field in args and args[field] is not None:
                    payload[field] = args[field]
            _, data, is_err = await self._request_json(
                client,
                "PUT",
                f"/api/projects/{slug}/cast/{profile_id}",
                json_body=payload,
            )
            if not is_err and isinstance(data, dict) and "cast_member" in data:
                return _text_result(
                    {"ok": True, "profile_id": profile_id, "member": data["cast_member"]}
                )
            return _text_result(data, is_error=is_err)

        if name == "upsert_worldbook_entry":
            title = str(args.get("title") or "").strip()
            content = str(args.get("content") or "").strip()
            if not title:
                raise ValueError("title is required")
            _, pdata, p_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if p_err:
                return _text_result(pdata, is_error=True)
            proj_obj = pdata.get("project", pdata) if isinstance(pdata, dict) else {}
            entries = list(proj_obj.get("worldbook") or [])
            entry_id = str(args.get("entry_id") or "").strip()
            idx = next(
                (
                    i
                    for i, e in enumerate(entries)
                    if (entry_id and e.get("id") == entry_id)
                    or (not entry_id and str(e.get("title") or "").strip().lower() == title.lower())
                ),
                None,
            )
            base = dict(entries[idx]) if idx is not None else {}
            if entry_id:
                base["id"] = entry_id
            elif "id" not in base:
                base["id"] = f"wb_{uuid4().hex[:8]}"
            base["title"] = title
            base["content"] = content
            for field in ("category", "keywords", "always_on", "enabled", "priority"):
                if field in args and args[field] is not None:
                    base[field] = args[field]
            if idx is not None:
                entries[idx] = base
            else:
                entries.append(base)
            _, wdata, w_err = await self._request_json(
                client, "PATCH", f"/api/projects/{slug}", json_body={"worldbook": entries}
            )
            if not w_err and isinstance(wdata, dict):
                return _text_result({"ok": True, "entry": base, "worldbook_count": len(entries)})
            return _text_result(wdata, is_error=w_err)

        if name == "update_authors_note":
            _, pdata, p_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if p_err:
                return _text_result(pdata, is_error=True)
            proj_obj = pdata.get("project", pdata) if isinstance(pdata, dict) else {}
            cur_note = dict(proj_obj.get("authors_note") or {})
            for field in ("content", "enabled", "depth", "plain_text_only"):
                if field in args and args[field] is not None:
                    cur_note[field] = args[field]
            patch_body: dict[str, Any] = {"authors_note": cur_note}
            if "suggest_story_options" in args and args["suggest_story_options"] is not None:
                patch_body["suggest_story_options"] = bool(args["suggest_story_options"])
            _, udata, u_err = await self._request_json(
                client, "PATCH", f"/api/projects/{slug}", json_body=patch_body
            )
            if not u_err and isinstance(udata, dict):
                return _text_result(
                    {
                        "ok": True,
                        "authors_note": udata.get("project", {}).get("authors_note", cur_note),
                        "suggest_story_options": udata.get("project", {}).get("suggest_story_options"),
                    }
                )
            return _text_result(udata, is_error=u_err)

        if name == "render_cast_sheet":
            profile_id = str(args.get("profile_id") or "").strip()
            if not profile_id:
                raise ValueError("profile_id is required")
            payload = {
                "generate": True,
                **{k: v for k, v in args.items() if k not in {"slug", "profile_id"} and v is not None},
            }
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/cast/{profile_id}/sheet", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "add_page":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=128, name="page_number")
            payload = {
                k: v for k, v in args.items() if k not in {"slug", "page_number"} and v is not None
            }
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/pages/{page_num}", json_body=payload or None
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {"ok": True, "page_number": (data.get("page") or {}).get("page_number", page_num)}
            return _text_result(data, is_error=is_err)

        if name == "update_page_slots":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=128, name="page_number")
            payload = {
                k: v for k, v in args.items() if k not in {"slug", "page_number"} and v is not None
            }
            _, data, is_err = await self._request_json(
                client, "PATCH", f"/api/projects/{slug}/pages/{page_num}", json_body=payload
            )
            if not is_err and isinstance(data, dict) and isinstance(data.get("page"), dict):
                pg = data["page"]
                data = {
                    "ok": True,
                    "page_number": pg.get("page_number"),
                    "template_id": pg.get("template_id"),
                    "scene_header": pg.get("scene_header"),
                    "slots": {sid: _compact_slot(s) for sid, s in (pg.get("slots") or {}).items()},
                }
            return _text_result(data, is_error=is_err)

        if name == "render_slot":
            slot_id = str(args.get("slot_id") or "").strip()
            if not slot_id:
                raise ValueError("slot_id is required")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/render", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "inpaint_slot":
            slot_id = str(args.get("slot_id") or "").strip()
            if not slot_id:
                raise ValueError("slot_id is required")
            payload: dict[str, Any] = {}
            aliases = {
                "mask_base64": "mask_b64",
                "prompt_override": "prompt",
                "denoise_strength": "strength",
            }
            for k, v in args.items():
                if k in {"slug", "slot_id"} or v is None:
                    continue
                target_k = aliases.get(k, k)
                payload.setdefault(target_k, v)
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/inpaint", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "switch_take":
            slot_id = str(args.get("slot_id") or "").strip()
            render_id = str(args.get("render_id") or "").strip()
            if not slot_id or not render_id:
                raise ValueError("slot_id and render_id are required")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client,
                "POST",
                f"/api/projects/{slug}/slots/{slot_id}/active-render",
                json_body=payload,
            )
            if not is_err and isinstance(data, dict) and isinstance(data.get("project"), dict):
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "composite_page":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=128, name="page_number")
            payload = {
                k: v for k, v in args.items() if k not in {"slug", "page_number"} and v is not None
            }
            _, data, is_err = await self._request_json(
                client,
                "POST",
                f"/api/projects/{slug}/pages/{page_num}/composite",
                json_body=payload or None,
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "run_page_critic":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=128, name="page_number")
            payload = {"use_vlm": bool(args.get("use_vlm", True))}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/pages/{page_num}/critic", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "auto_polish_page":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=128, name="page_number")
            payload: dict[str, Any] = {
                "use_vlm": bool(args.get("use_vlm", False)),
                "save_snapshot": bool(args.get("save_snapshot", True)),
                "heal_ocr_baked_text": bool(args.get("heal_ocr_baked_text", False)),
            }
            if args.get("ocr_heal_engine_id"):
                payload["ocr_heal_engine_id"] = str(args["ocr_heal_engine_id"]).strip()
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/pages/{page_num}/auto-polish", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "inspect_image":
            rel_path = _validate_rel_path(str(args.get("rel_path") or ""))
            max_dim = _clamp_int(args.get("max_dim"), default=1024, lo=128, hi=2048, name="max_dim")
            resp = await client.get(f"/api/projects/{slug}/files/{rel_path}", headers=AGENT_HEADERS)
            if resp.status_code >= 400:
                return _text_result(
                    {
                        "ok": False,
                        "status_code": resp.status_code,
                        "detail": _extract_error_detail(resp),
                    },
                    is_error=True,
                )
            try:
                with Image.open(io.BytesIO(resp.content)) as im:
                    orig_w, orig_h = im.size
                    rgb = im.convert("RGB")
                    if max(rgb.size) > max_dim:
                        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                    out_w, out_h = rgb.size
                    buf = io.BytesIO()
                    rgb.save(buf, format="PNG")
                    png_bytes = buf.getvalue()
            except UnidentifiedImageError as exc:
                raise ValueError(f"File {rel_path!r} is not a supported image") from exc
            b64 = base64.b64encode(png_bytes).decode("ascii")
            meta = {
                "ok": True,
                "slug": slug,
                "rel_path": rel_path,
                "original_size": [orig_w, orig_h],
                "returned_size": [out_w, out_h],
                "bytes": len(png_bytes),
            }
            return {
                "content": [
                    {"type": "text", "text": json.dumps(meta)},
                    {"type": "image", "data": b64, "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "export_issue":
            fmt = str(args.get("format") or "pdf").strip().lower()
            if fmt not in {"pdf", "cbz", "webtoon"}:
                raise ValueError("format must be 'pdf', 'cbz', or 'webtoon'")
            body: dict[str, Any] = {}
            if args.get("page_numbers") is not None:
                body["page_numbers"] = args["page_numbers"]
            if fmt == "webtoon" and args.get("webtoon_mode"):
                body["mode"] = str(args["webtoon_mode"])
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/export/{fmt}", json_body=body or None
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "update_project":
            nullable_fields = {
                "default_image_engine_id",
                "default_writer_engine_id",
                "cast_sheet_engine_id",
                "cast_sheet_model",
                "style_preset",
            }
            payload = {
                k: v
                for k, v in args.items()
                if k != "slug" and (v is not None or k in nullable_fields)
            }
            _, data, is_err = await self._request_json(
                client, "PATCH", f"/api/projects/{slug}", json_body=payload
            )
            if not is_err and isinstance(data, dict) and isinstance(data.get("project"), dict):
                data = {"ok": data.get("ok", True), "project": _summarize_project(data["project"])}
            return _text_result(data, is_error=is_err)

        if name == "delete_project":
            _, data, is_err = await self._request_json(client, "DELETE", f"/api/projects/{slug}")
            return _text_result(data, is_error=is_err)

        if name == "delete_page":
            raw_page = args.get("page_number")
            if isinstance(raw_page, bool) or not isinstance(raw_page, int) or raw_page < 1:
                raise ValueError("page_number must be an integer >= 1")
            _, data, is_err = await self._request_json(
                client, "DELETE", f"/api/projects/{slug}/pages/{raw_page}"
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "run_slot_qa":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/qa", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "autofix_slot":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/autofix", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "lock_slot":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/lock", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "crop_slot":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/crop", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "lint_script":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/script/lint", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "list_locations":
            _, data, is_err = await self._request_json(client, "GET", f"/api/projects/{slug}/locations")
            return _text_result(data, is_error=is_err)

        if name == "upsert_location":
            loc_name = str(args.get("name") or "").strip()
            if not loc_name:
                raise ValueError("name is required")
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            payload["name"] = loc_name
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/locations", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "delete_location":
            location_id = _validate_identifier(args.get("location_id"), name="location_id")
            _, data, is_err = await self._request_json(
                client, "DELETE", f"/api/projects/{slug}/locations/{location_id}"
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "render_location_sheet":
            location_id = _validate_identifier(args.get("location_id"), name="location_id")
            payload = {
                k: v for k, v in args.items() if k not in {"slug", "location_id"} and v is not None
            }
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/locations/{location_id}/sheet", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "get_chapter_outline":
            _, data, is_err = await self._request_json(
                client, "GET", f"/api/projects/{slug}/chapter/outline"
            )
            return _text_result(data, is_error=is_err)

        if name == "put_chapter_outline":
            scenes = args.get("scenes")
            if not isinstance(scenes, list):
                raise ValueError("scenes must be an array")
            _, data, is_err = await self._request_json(
                client,
                "PUT",
                f"/api/projects/{slug}/chapter/outline",
                json_body={"scenes": scenes},
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "get_chapter_continuity":
            _, data, is_err = await self._request_json(
                client, "GET", f"/api/projects/{slug}/chapter/continuity"
            )
            return _text_result(data, is_error=is_err)

        if name == "put_chapter_continuity":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "PUT", f"/api/projects/{slug}/chapter/continuity", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "start_chapter":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/chapter/start", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "get_chapter_status":
            _, data, is_err = await self._request_json(
                client, "GET", f"/api/projects/{slug}/chapter/status"
            )
            return _text_result(data, is_error=is_err)

        if name == "pause_chapter":
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/chapter/pause"
            )
            return _text_result(data, is_error=is_err)

        if name == "resume_chapter":
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/chapter/resume"
            )
            return _text_result(data, is_error=is_err)

        if name == "greenlight_chapter":
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/chapter/greenlight"
            )
            return _text_result(data, is_error=is_err)

        if name == "cancel_chapter":
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/chapter/cancel"
            )
            return _text_result(data, is_error=is_err)

        if name == "clone_chapter":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/clone-chapter", json_body=payload
            )
            if not is_err and isinstance(data, dict) and isinstance(data.get("project"), dict):
                data = {**data, "project": _summarize_project(data["project"])}
            return _text_result(data, is_error=is_err)

        if name == "get_playback_script":
            qparams = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "GET", f"/api/projects/{slug}/playback/script", params=qparams or None
            )
            return _text_result(data, is_error=is_err)

        if name == "synthesize_playback":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/playback/synthesize", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "auto_cast_voices":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/playback/auto-cast-voices", json_body=payload
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "apply_style_preset":
            preset = str(args.get("style_preset") or "").strip()
            if not preset:
                raise ValueError("style_preset is required")
            _, data, is_err = await self._request_json(
                client,
                "PATCH",
                f"/api/projects/{slug}",
                json_body={"style_preset": preset},
            )
            if not is_err and isinstance(data, dict) and isinstance(data.get("project"), dict):
                data = {**data, "project": _summarize_project(data["project"])}
            return _text_result(data, is_error=is_err)

        if name == "render_page":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=500, name="page_number")
            only_missing = bool(args.get("only_missing", True))
            req_slots = args.get("slot_ids")
            async_mode = bool(args.get("async_mode", False))
            _, proj_data, p_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if p_err or not isinstance(proj_data, dict):
                return _text_result(proj_data, is_error=True)
            proj_obj = proj_data.get("project") if isinstance(proj_data.get("project"), dict) else proj_data
            target_page = next((p for p in (proj_obj.get("pages") or []) if p.get("page_number") == page_num), None)
            if target_page is None:
                return _text_result({"ok": False, "error": f"Page {page_num} not found"}, is_error=True)
            slots_dict = target_page.get("slots") or {}
            chosen_ids = (
                [str(s).strip() for s in req_slots if str(s).strip() in slots_dict]
                if isinstance(req_slots, list) and req_slots
                else list(slots_dict.keys())
            )
            results: list[dict[str, Any]] = []
            for sid in chosen_ids:
                sdata = slots_dict[sid]
                if only_missing and sdata.get("active_render_id"):
                    results.append({"slot_id": sid, "skipped": True, "reason": "already_rendered"})
                    continue
                body: dict[str, Any] = {"page_number": page_num, "async_mode": async_mode}
                if args.get("engine_id"):
                    body["engine_id"] = str(args["engine_id"]).strip()
                if args.get("model"):
                    body["model"] = str(args["model"]).strip()
                _, rdata, r_err = await self._request_json(
                    client, "POST", f"/api/projects/{slug}/slots/{sid}/render", json_body=body
                )
                results.append({"slot_id": sid, "ok": not r_err, "result": _strip_project_blob(rdata)})
                if isinstance(rdata, dict) and rdata.get("approval_needed"):
                    break
            return _text_result({"ok": True, "slug": slug, "page_number": page_num, "results": results})

        if name == "preview_voice":
            text = str(args.get("text") or "").strip()
            if not text:
                raise ValueError("text is required")
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/playback/voice-preview", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "export_audio_drama":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/playback/export-mix", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "export_motion_comic_video":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/export/video", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "run_slot_shootout":
            slot_id = str(args.get("slot_id") or "").strip()
            if not slot_id:
                raise ValueError("slot_id is required")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            payload["async_mode"] = False
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/shootout", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "promote_shootout_winner":
            slot_id = str(args.get("slot_id") or "").strip()
            if not slot_id:
                raise ValueError("slot_id is required")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/shootout/promote", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "script_to_storyboard":
            raw_scenes = args.get("scenes")
            if not isinstance(raw_scenes, list) or not raw_scenes:
                raise ValueError("scenes must be a non-empty list of scene objects")
            if args.get("style_preset"):
                _, sp_data, sp_err = await self._request_json(
                    client,
                    "PATCH",
                    f"/api/projects/{slug}",
                    json_body={"style_preset": str(args["style_preset"]).strip()},
                )
                if sp_err:
                    return _text_result(sp_data, is_error=True)

            _, proj_data, p_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if p_err or not isinstance(proj_data, dict):
                return _text_result(proj_data, is_error=True)
            proj_obj = proj_data.get("project") if isinstance(proj_data.get("project"), dict) else proj_data
            pages_list = list(proj_obj.get("pages") or [])
            replace_empty = bool(args.get("replace_existing_empty", True))
            can_reuse_p1 = False
            if replace_empty and len(pages_list) == 1:
                p1_slots = list((pages_list[0].get("slots") or {}).values())
                has_content = any(
                    s.get("active_render_id")
                    or any(str(c or "").strip() for c in (s.get("chunks") or []))
                    or bool(s.get("balloons"))
                    or bool(s.get("captions"))
                    for s in p1_slots
                )
                can_reuse_p1 = not has_content

            def _pick_tpl(beat_n: int, pacing: str, explicit_tpl: str) -> str:
                if explicit_tpl:
                    return explicit_tpl
                p_low = pacing.lower()
                if beat_n <= 1:
                    return "full_bleed_splash_1panel"
                if beat_n == 2:
                    return "splash_hero_2beat"
                if beat_n == 3:
                    if "reveal" in p_low or "triptych" in p_low:
                        return "dramatic_reveal_triptych_3panel"
                    if "spotlight" in p_low or "character" in p_low:
                        return "character_spotlight_3panel"
                    return "widescreen_3tier_cinema"
                if beat_n == 4:
                    if "flashback" in p_low or "memory" in p_low:
                        return "cinematic_flashback_4panel"
                    if "action" in p_low or "fight" in p_low or "slash" in p_low:
                        return "manga_action_slash_4panel"
                    if "quiet" in p_low or "slow" in p_low:
                        return "silent_decompression_4panel"
                    return "turning_point_4panel"
                if beat_n == 5:
                    if "spiral" in p_low or "reveal" in p_low:
                        return "golden_spiral_5panel"
                    if "dialogue" in p_low or "duel" in p_low:
                        return "dialogue_duel_5panel"
                    if "action" in p_low or "clash" in p_low:
                        return "diagonal_shonen_clash_5panel"
                    return "establishing_5panel"
                if beat_n == 6:
                    if "action" in p_low or "climax" in p_low or "shatter" in p_low:
                        return "kinetic_shatter_6panel"
                    if "parallel" in p_low or "split" in p_low:
                        return "dual_parallel_split_6panel"
                    return "asymmetric_6panel_grid"
                return "cinematic_9panel_grid" if beat_n >= 7 else "establishing_5panel"

            from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

            valid_scenes: list[tuple[int, dict[str, Any], list[dict[str, Any]], str, list[str]]] = []
            for idx, raw_scene in enumerate(raw_scenes[:12]):
                if not isinstance(raw_scene, dict):
                    continue
                beats = [b for b in (raw_scene.get("beats") or []) if isinstance(b, dict)]
                if not beats:
                    continue
                raw_tpl = _pick_tpl(
                    len(beats),
                    str(raw_scene.get("pacing") or ""),
                    str(raw_scene.get("template_id") or "").strip(),
                )
                tpl_id = resolve_template_id(raw_tpl)
                tpl_meta = KOMA_TEMPLATES.get(tpl_id)
                if not isinstance(tpl_meta, dict):
                    raise ValueError(f"Unknown template_id {raw_tpl!r} in scene {idx + 1}")
                tpl_slot_ids = list(tpl_meta.get("slot_ids") or [])
                if len(beats) > len(tpl_slot_ids):
                    raise ValueError(
                        f"Scene {idx + 1} has {len(beats)} beat(s), exceeding template "
                        f"{tpl_id!r}'s {len(tpl_slot_ids)} slot(s) ({tpl_slot_ids}). "
                        "Split into multiple scenes or pick a larger template (up to 9 panels)."
                    )
                valid_scenes.append((idx, raw_scene, beats, tpl_id, tpl_slot_ids))

            if not valid_scenes:
                raise ValueError("scenes must include at least one scene with non-empty beats")

            _STYLE_SYNONYMS = {
                "speech": "speech",
                "dialogue": "speech",
                "normal": "speech",
                "thought": "thought",
                "thinking": "thought",
                "internal": "thought",
                "whisper": "whisper",
                "quiet": "whisper",
                "hushed": "whisper",
                "shout": "shout",
                "yell": "shout",
                "scream": "shout",
            }

            storyboard_pages: list[dict[str, Any]] = []
            reused_p1 = False
            next_new_page_num = max(
                [int(p.get("page_number") or 0) for p in pages_list] + [0]
            ) + 1
            for idx, raw_scene, beats, tpl_id, tpl_slot_ids in valid_scenes:
                scene_title = str(raw_scene.get("title") or f"Scene {idx + 1}").strip()
                scene_loc = str(raw_scene.get("location_id") or "").strip() or None

                if not reused_p1 and can_reuse_p1:
                    reused_p1 = True
                    page_num = int(pages_list[0].get("page_number") or 1)
                else:
                    page_num = next_new_page_num
                    next_new_page_num += 1
                    _, add_data, add_err = await self._request_json(
                        client,
                        "POST",
                        f"/api/projects/{slug}/pages/{page_num}",
                        json_body={"template_id": tpl_id, "scene_header": scene_title},
                    )
                    if add_err or not isinstance(add_data, dict):
                        return _text_result(add_data, is_error=True)
                    created_page = add_data.get("page") if isinstance(add_data.get("page"), dict) else {}
                    page_num = int(created_page.get("page_number") or page_num)

                slots_payload: dict[str, dict[str, Any]] = {}
                for b_idx, beat in enumerate(beats):
                    sid = tpl_slot_ids[b_idx]
                    desc = str(beat.get("description") or "").strip()
                    chunks = [
                        str(beat.get("subject_pose") or desc or "Expressive comic story beat").strip(),
                        str(beat.get("wardrobe_props") or "").strip(),
                        str(beat.get("lighting_mood") or "dramatic cinematic lighting").strip(),
                        str(beat.get("medium_camera") or "clean editorial graphic novel framing").strip(),
                    ]
                    cast_ids = [
                        str(c).strip()
                        for c in (beat.get("cast_ids") or [])
                        if str(c).strip()
                    ]
                    raw_pt = str(beat.get("panel_type") or ("character" if cast_ids else "environment")).strip().lower()
                    panel_type = raw_pt if raw_pt in {"character", "environment"} else ("character" if cast_ids else "environment")
                    balloons: list[dict[str, Any]] = []
                    dlg = str(beat.get("dialogue") or "").strip()
                    if dlg:
                        raw_dstyle = str(beat.get("dialogue_style") or "speech").strip().lower()
                        norm_dstyle = _STYLE_SYNONYMS.get(raw_dstyle, "speech")
                        balloons.append(
                            {
                                "speaker": str(beat.get("speaker") or (cast_ids[0] if cast_ids else "Hero")).strip(),
                                "text": dlg,
                                "style": norm_dstyle,
                                "position": "auto",
                            }
                        )
                    captions: list[dict[str, Any]] = []
                    cap = str(beat.get("caption") or "").strip()
                    if cap:
                        captions.append({"text": cap, "position": "top"})
                    sfx_items: list[dict[str, Any]] = []
                    raw_sfx = str(beat.get("sfx") or "").strip()
                    if raw_sfx:
                        sfx_items.append({"text": raw_sfx, "position": "auto"})
                    slot_entry: dict[str, Any] = {
                        "panel_type": panel_type,
                        "chunks": chunks,
                        "character_profile_ids": cast_ids,
                        "balloons": balloons,
                        "captions": captions,
                        "sfx": sfx_items,
                    }
                    if beat.get("shot_scale"):
                        slot_entry["shot_scale"] = str(beat["shot_scale"]).strip()
                    if beat.get("location_id") or scene_loc:
                        slot_entry["location_id"] = str(beat.get("location_id") or scene_loc).strip()
                    slots_payload[sid] = slot_entry

                _, upd_data, upd_err = await self._request_json(
                    client,
                    "PATCH",
                    f"/api/projects/{slug}/pages/{page_num}",
                    json_body={
                        "template_id": tpl_id,
                        "scene_header": scene_title,
                        "slots": slots_payload,
                    },
                )
                if upd_err:
                    return _text_result(upd_data, is_error=True)
                storyboard_pages.append(
                    {
                        "page_number": page_num,
                        "template_id": tpl_id,
                        "scene_header": scene_title,
                        "slot_count": len(slots_payload),
                    }
                )

            return _text_result(
                {
                    "ok": True,
                    "slug": slug,
                    "pages_storyboarded": len(storyboard_pages),
                    "pages": storyboard_pages,
                }
            )

        if name == "apply_slot_expression_preset":
            slot_id = str(args.get("slot_id") or "").strip()
            if not slot_id:
                raise ValueError("slot_id is required")
            page_num = max(1, int(args.get("page_number") or 1))
            _, proj_data, p_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if p_err or not isinstance(proj_data, dict):
                return _text_result(proj_data, is_error=True)
            proj_obj = proj_data.get("project") if isinstance(proj_data.get("project"), dict) else proj_data
            target_page = next((p for p in (proj_obj.get("pages") or []) if p.get("page_number") == page_num), None)
            if target_page is None:
                return _text_result({"ok": False, "error": f"Page {page_num} not found"}, is_error=True)
            target_slot = (target_page.get("slots") or {}).get(slot_id)
            if not isinstance(target_slot, dict):
                return _text_result({"ok": False, "error": f"Slot {slot_id!r} not found on page {page_num}"}, is_error=True)
            if str(target_slot.get("panel_type") or "character") == "environment":
                return _text_result(
                    {
                        "ok": False,
                        "error": (
                            f"Slot {slot_id!r} has panel_type='environment', which disables character/slot LoRAs. "
                            "Switch panel_type to 'character' first via update_page_slots."
                        ),
                    },
                    is_error=True,
                )

            slider_files = {
                "smile": "smiling_slider_lora_f16.ckpt",
                "surprise": "surprised_look_slider_lora_f16.ckpt",
                "age": "age_slider_lora_f16.ckpt",
                "fix_hands": "fix_hands_slider_lora_f16.ckpt",
                "hyper_8step": "hyper_sdxl_8_step_lora_f16.ckpt",
            }
            managed_set = set(slider_files.values())
            existing_loras = [
                dict(item)
                for item in (target_slot.get("loras") or [])
                if isinstance(item, dict) and str(item.get("file") or "").strip()
            ]
            if bool(args.get("clear_existing_sliders", False)):
                existing_loras = [it for it in existing_loras if str(it.get("file")) not in managed_set]

            def _set_lora_weight(fname: str, weight: float | None) -> None:
                nonlocal existing_loras
                existing_loras = [it for it in existing_loras if str(it.get("file")) != fname]
                if weight is not None and abs(float(weight)) >= 0.01:
                    clamped = round(max(-2.0, min(2.0, float(weight))), 2)
                    existing_loras.append({"file": fname, "weight": clamped, "mode": "all"})

            for key in ("smile", "surprise", "age"):
                if key in args and args[key] is not None:
                    _set_lora_weight(slider_files[key], float(args[key]))
            if "fix_hands" in args and args["fix_hands"] is not None:
                _set_lora_weight(slider_files["fix_hands"], 0.85 if bool(args["fix_hands"]) else None)
            if "hyper_8step" in args and args["hyper_8step"] is not None:
                _set_lora_weight(slider_files["hyper_8step"], 0.80 if bool(args["hyper_8step"]) else None)

            _, upd_data, upd_err = await self._request_json(
                client,
                "PATCH",
                f"/api/projects/{slug}/pages/{page_num}",
                json_body={"slots": {slot_id: {"loras": existing_loras}}},
            )
            if upd_err:
                return _text_result(upd_data, is_error=True)
            persisted_loras = existing_loras
            if isinstance(upd_data, dict) and isinstance(upd_data.get("page"), dict):
                saved_slot = (upd_data["page"].get("slots") or {}).get(slot_id)
                if isinstance(saved_slot, dict) and isinstance(saved_slot.get("loras"), list):
                    persisted_loras = saved_slot["loras"]
            return _text_result(
                {
                    "ok": True,
                    "slug": slug,
                    "page_number": page_num,
                    "slot_id": slot_id,
                    "loras": persisted_loras,
                }
            )

        if name == "get_project_diagnostics":
            _, proj_data, p_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if p_err or not isinstance(proj_data, dict):
                return _text_result(proj_data, is_error=True)
            proj_obj = proj_data.get("project") if isinstance(proj_data.get("project"), dict) else proj_data
            cast_items = list((proj_obj.get("cast") or {}).values())
            cast_with_sheets = sum(1 for c in cast_items if c.get("sheet_paths"))
            total_slots = 0
            rendered_slots = 0
            qa_passed_slots = 0
            pages_diag: list[dict[str, Any]] = []
            for p in proj_obj.get("pages") or []:
                sdict = p.get("slots") or {}
                p_rendered = 0
                p_qa_pass = 0
                for s in sdict.values():
                    total_slots += 1
                    active_id = s.get("active_render_id")
                    if active_id:
                        rendered_slots += 1
                        p_rendered += 1
                        act_r = next((r for r in (s.get("renders") or []) if r.get("render_id") == active_id), None)
                        qa = (act_r or {}).get("qa_report") or {}
                        if qa.get("pass") or qa.get("passed"):
                            qa_passed_slots += 1
                            p_qa_pass += 1
                critic = p.get("critic_report") or {}
                pages_diag.append(
                    {
                        "page_number": p.get("page_number"),
                        "template_id": p.get("template_id"),
                        "rendered": f"{p_rendered}/{len(sdict)}",
                        "qa_passed": f"{p_qa_pass}/{len(sdict)}",
                        "composited": bool(p.get("composite_path")),
                        "critic_score": critic.get("score"),
                        "critic_passed": critic.get("passed"),
                    }
                )
            _, pb_data, pb_err = await self._request_json(client, "GET", f"/api/projects/{slug}/playback/script")
            audio_diag = (
                {
                    "spoken_count": pb_data.get("spoken_count"),
                    "cached_count": pb_data.get("cached_count"),
                    "estimated_duration_sec": pb_data.get("estimated_duration_sec"),
                }
                if (not pb_err and isinstance(pb_data, dict))
                else None
            )
            return _text_result(
                {
                    "ok": True,
                    "slug": slug,
                    "title": proj_obj.get("title"),
                    "render_mode": proj_obj.get("render_mode"),
                    "reading_direction": proj_obj.get("reading_direction"),
                    "cast_sheets": f"{cast_with_sheets}/{len(cast_items)}",
                    "slots_rendered": f"{rendered_slots}/{total_slots}",
                    "slots_qa_passed": f"{qa_passed_slots}/{total_slots}",
                    "pages": pages_diag,
                    "audio": audio_diag,
                    "exports": {
                        "pdf_path": proj_obj.get("pdf_path"),
                        "cbz_path": proj_obj.get("cbz_path"),
                        "webtoon_zip_path": proj_obj.get("webtoon_zip_path"),
                    },
                }
            )

        raise ValueError(f"Unhandled tool {name!r}")

    async def read_resource(self, uri: str) -> dict[str, Any] | None:
        client = await self._get_client()
        if uri == "panelpress://catalog/styles":
            _, data, is_err = await self._request_json(client, "GET", "/api/style-presets")
            return None if is_err else {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}]}
        if uri == "panelpress://catalog/templates":
            _, data, is_err = await self._request_json(client, "GET", "/api/health")
            payload = {"templates": (data or {}).get("koma_templates", {})} if isinstance(data, dict) else {}
            return None if is_err else {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(payload, indent=2)}]}
        if uri == "panelpress://catalog/craft":
            _, data, is_err = await self._request_json(client, "GET", "/api/craft/recipes")
            return None if is_err else {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}]}
        if uri == "panelpress://projects":
            _, data, is_err = await self._request_json(client, "GET", "/api/projects")
            return None if is_err else {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}]}
        if uri.startswith("panelpress://projects/"):
            raw_slug = uri.removeprefix("panelpress://projects/").strip()
            try:
                clean_slug = validate_slug(raw_slug)
            except ValueError:
                return None
            _, data, is_err = await self._request_json(client, "GET", f"/api/projects/{clean_slug}")
            if is_err or not isinstance(data, dict):
                return None
            proj_obj = data.get("project") if isinstance(data.get("project"), dict) else data
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(_summarize_project(proj_obj), indent=2)}]}
        return None

    def get_prompt(self, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        if name == "create_comic_issue":
            concept = str(args.get("concept") or "An atmospheric sci-fi mystery").strip()
            style = str(args.get("style_preset") or "ligne_claire_euro").strip()
            pages = str(args.get("pages") or "3").strip()
            return {
                "description": f"Create a {pages}-page comic in style '{style}'",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Create a polished {pages}-page comic issue for: {concept}.\n"
                                f"1. Call list_engines(probe=true), list_styles, and list_templates.\n"
                                f"2. Create project and apply style_preset='{style}'.\n"
                                "3. Upsert Cast Bible entries and render QA-verified turnaround sheets first.\n"
                                "4. Populate layouts via update_page_slots (using dynamic SFX sfx_style & concise 4-13 word balloons).\n"
                                "5. Run lint_script -> render_page -> composite_page -> run_page_critic -> inspect_image on every page.\n"
                                "6. Export 300 DPI PDF, auto_cast_voices, and export_audio_drama."
                            ),
                        },
                    }
                ],
            }
        if name == "visual_style_shootout":
            prompt = str(args.get("prompt") or "Detective standing in sunlit clocktower plaza").strip()
            eng = str(args.get("engine_id") or "local-drawthings").strip()
            return {
                "description": "Compare checkpoints and styles on a shared prompt",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Run a visual shootout on engine '{eng}' using prompt: {prompt}.\n"
                                "Call list_engine_models(include_catalog=false), list_styles, and get_craft_recipes, "
                                "render one slot per style/model variant, and compare them visually via inspect_image."
                            ),
                        },
                    }
                ],
            }
        if name == "audit_and_polish_issue":
            slug = str(args.get("slug") or "").strip()
            return {
                "description": f"Audit and polish '{slug}'",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Call get_project_diagnostics(slug='{slug}') and lint_script(slug='{slug}', auto_clean=true). "
                                "Inspect every composited page with inspect_image, fix weak panels/balloons/SFX, re-composite, and re-verify Page Critic >= 90."
                            ),
                        },
                    }
                ],
            }
        if name == "produce_audio_drama":
            slug = str(args.get("slug") or "").strip()
            eng = str(args.get("engine_id") or "").strip()
            return {
                "description": f"Produce mastered Audio Drama for '{slug}'",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Call auto_cast_voices(slug='{slug}') to assign distinct character voices"
                                + (f" targeting engine '{eng}'" if eng else "")
                                + f", verify with get_playback_script(slug='{slug}'), preview leads with preview_voice, "
                                f"and call export_audio_drama(slug='{slug}') to mix dialogue + foley SFX + ducked ambient beds."
                            ),
                        },
                    }
                ],
            }
        return None


async def run_stdio_loop(
    server: PanelPressMCPServer,
    stdin: Any = None,
    stdout: Any = None,
) -> int:
    """Process newline-delimited JSON-RPC 2.0 MCP requests over stdin/stdout."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    try:
        while True:
            raw_line = await asyncio.to_thread(in_stream.readline)
            if not raw_line:
                return 0
            line = raw_line.strip()
            if not line:
                continue
            req_id: Any = None
            try:
                payload = json.loads(line)
                if isinstance(payload, dict):
                    req_id = payload.get("id")
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err_resp) + "\n")
                out_stream.flush()
                continue

            try:
                response = await server.handle_jsonrpc(payload)
            except Exception as exc:  # pragma: no cover - defensive guard
                if isinstance(payload, dict) and req_id is None:
                    continue
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": f"Internal error: {exc}"},
                }
            if response is not None:
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()
    finally:
        await server.aclose()


def build_mcp_server_for_url(url: str) -> PanelPressMCPServer:
    clean_url = url.strip().rstrip("/")
    if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
        raise ValueError("PanelPress MCP --url must start with http:// or https://")

    def _factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=clean_url, headers=_build_client_headers(), timeout=600.0)

    return PanelPressMCPServer(_factory)


def build_mcp_server_for_app(app: Any) -> PanelPressMCPServer:
    state = getattr(app, "state", None)
    cached = getattr(state, "mcp_server", None) if state is not None else None
    if isinstance(cached, PanelPressMCPServer):
        return cached

    def _factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://panelpress.local",
            headers=_build_client_headers(),
            timeout=600.0,
        )

    server = PanelPressMCPServer(_factory)
    if state is not None:
        state.mcp_server = server
    return server


def run_mcp_stdio(
    *,
    url: str | None = None,
    config_path: str | Path | None = None,
    local_config_path: str | Path | None = None,
    projects_dir: str | Path | None = None,
) -> int:
    """Entry point for `panelpress mcp`."""
    if url:
        server = build_mcp_server_for_url(url)
    else:
        from panelpress.app import create_app

        app = create_app(
            config_path=config_path,
            local_config_path=local_config_path,
            projects_dir=projects_dir,
        )
        # Keep stdout strictly reserved for JSON-RPC frames.
        server = build_mcp_server_for_app(app)

    coro = run_stdio_loop(server)
    if inspect.iscoroutine(coro):
        return asyncio.run(coro)
    return 0
