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
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from panelpress import __version__
from panelpress.models import validate_region_box
from panelpress.project_store import validate_slug
from panelpress.templates_meta import KOMA_TEMPLATES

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
    "(create_project -> plan_story_spine -> upsert_cast -> render_cast_sheet -> update_page_slots -> "
    "audit_story_coherence -> rewrite_dialogue_writers_room -> render_slot / inpaint_slot -> "
    "composite_page -> run_page_critic -> inspect_image -> export_issue). "
    "STORY & DIALOGUE DISCIPLINE (works for ANY director model size): ALWAYS lock a concrete Story Spine "
    "and page-to-page Causal Beat Sheet via plan_story_spine before writing or polishing dialogue, then run "
    "audit_story_coherence(use_llm=true) (Cold-Reader Blind Table Read) and audit_dialogue_slop to verify a "
    "first-time reader clearly grasps the stakes, antagonist motive, physical scene transitions, and climax "
    "WITHOUT seeing the synopsis. Never compress dialogue into cryptic 3-word telegram jargon and never copy "
    "Cast Bible sample_lines verbatim; aim for natural 6-12 word conversational exchanges alongside 25-35% silent panels. "
    "Always inspect rendered images visually with inspect_image (or eyeball a "
    "whole page's panels in one call with inspect_page_panels) and check "
    "Page Critic reports before considering a comic publication-ready. Fix lettering surgically "
    "with nudge_lettering (move/resize one balloon/caption/sfx or set a tail; coords are "
    "normalized 0..1 within the panel) and reorder panels with swap_slots, then re-run "
    "composite_page. "
    "If Page Critic reports "
    "cross_panel_consistency_drift (one panel of the same character/scene is brighter or off-color), "
    "do NOT reroll clean art: call match_scene_tones(dry_run=true), then match_scene_tones for real "
    "(non-destructive new takes; undo with switch_take), then composite_page + run_page_critic. "
    "Only diverged groups are graded by default (only_diverged=true); check each group's resolved/hint and "
    "unresolved_groups: a hue/lighting clash needs a reference_panel, a re-render, or manage_waivers, not more grading; "
    "skipped_reason would_worsen means grading would have made the group worse. "
    "Slot reference_images (project-relative cast/location sheet paths set via update_page_slots) "
    "lock identity/props on multi-reference models; a take's reference_images_used shows what was passed. "
    "If your client shows "
    "no image for those tools, pass image_block='resource' (embedded resource) or ask the "
    "server's vision model a focused question with ask_vlm_about_image (may incur per-call "
    "cost on paid engines; use crop_box to zoom). Protected GPU/cloud "
    "engines require human-only UI approval: when a render returns status='approval_needed', "
    "ask the user to click Approve in the PanelPress Engines drawer and wait rather than "
    "attempting to bypass approval."
)


def _compact_critic_payload(data: Any) -> Any:
    """Strip the full page/project objects from a Page Critic result for MCP transport.

    The REST critic response embeds the whole saved page (slots, every render take,
    snapshots), which can exceed 1 MB and get truncated by MCP clients. Agents only
    need the critic report plus a small page pointer; get_project remains available
    for the full page state.
    """
    if not isinstance(data, dict):
        return data
    out = {k: v for k, v in data.items() if k not in ("project", "page")}
    page = data.get("page")
    if isinstance(page, dict):
        out["page"] = {
            "page_number": page.get("page_number"),
            "template_id": page.get("template_id"),
            "composite_path": page.get("composite_path"),
        }
    return out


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
            if "detail" not in data and "retry_after_s" in data:
                return data  # structured rate-limit body ({error, limit, window_s, retry_after_s})
            return data.get("detail") or data.get("error") or data
        return data
    except Exception:
        return (resp.text or f"HTTP {resp.status_code}")[:600]


IMAGE_FORMATS: tuple[str, ...] = ("auto", "jpeg", "webp", "png")
DEFAULT_IMAGE_MAX_BYTES = 400_000
MIN_IMAGE_MAX_BYTES = 50_000
MAX_IMAGE_MAX_BYTES = 3_000_000
IMAGE_MIN_EDGE = 256
IMAGE_QUALITY_LADDER: tuple[int, ...] = (85, 75, 68, 60)
IMAGE_SHRINK_FACTOR = 0.8
_IMAGE_MIME: dict[str, str] = {"jpeg": "image/jpeg", "webp": "image/webp", "png": "image/png"}


def _normalize_image_format(value: Any) -> str:
    fmt = str(value if value is not None else "auto").strip().lower() or "auto"
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt not in IMAGE_FORMATS:
        raise ValueError(f"format must be one of {', '.join(IMAGE_FORMATS)}")
    return fmt


def _flatten_to_rgb(im: Image.Image) -> Image.Image:
    """Return an RGB copy; any transparency is composited over white."""
    if im.mode in {"RGBA", "LA", "PA"} or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")


def _encode_once(rgb: Image.Image, fmt: str, quality: int | None) -> bytes:
    buf = io.BytesIO()
    if fmt == "png":
        rgb.save(buf, format="PNG", optimize=True)
    elif fmt == "webp":
        rgb.save(buf, format="WEBP", quality=int(quality or 80), method=4)
    else:
        rgb.save(buf, format="JPEG", quality=int(quality or 85), optimize=True)
    return buf.getvalue()


def encode_image_for_transport(
    im: Image.Image,
    *,
    fmt: str = "auto",
    max_dim: int = 1024,
    max_bytes: int = DEFAULT_IMAGE_MAX_BYTES,
) -> dict[str, Any]:
    """Encode ``im`` for an MCP image block, stepping down until it fits ``max_bytes``.

    ``fmt``: ``auto`` (JPEG q85) | ``jpeg`` | ``webp`` | ``png``. Transparency is
    flattened over white. The image is first thumbnailed to ``max_dim`` (longest edge,
    never upscaled). If the encoded payload exceeds ``max_bytes``: lossy formats walk the
    quality ladder (85 -> 60), then shrink dimensions by 0.8x per step; png only shrinks.
    The longest edge is never shrunk below ``IMAGE_MIN_EDGE`` (or the starting size if it
    is already smaller). If the floor is hit and the payload is still over budget, the
    smallest attempt is returned with ``within_budget=False``.

    Returns ``data`` (bytes), ``format``, ``mime_type``, ``size`` (w, h), ``bytes``,
    ``quality`` (None for png), ``downscaled_for_transport`` (True when the byte budget
    forced any quality or dimension reduction) and ``within_budget``.
    """
    resolved = _normalize_image_format(fmt)
    out_fmt = "jpeg" if resolved == "auto" else resolved
    lossy = out_fmt != "png"
    budget = int(max_bytes)

    base = _flatten_to_rgb(im)
    if max(base.size) > max_dim:
        base.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    base_w, base_h = base.size
    floor_scale = min(1.0, IMAGE_MIN_EDGE / max(base_w, base_h))

    ladder: tuple[int | None, ...] = IMAGE_QUALITY_LADDER if lossy else (None,)
    scale = 1.0
    stepped = False
    best: tuple[bytes, tuple[int, int], int | None] | None = None
    while True:
        if scale == 1.0:
            candidate = base
        else:
            candidate = base.resize(
                (max(1, round(base_w * scale)), max(1, round(base_h * scale))),
                Image.Resampling.LANCZOS,
            )
        # The quality ladder is walked at full size only; shrunken tries use the lowest rung.
        for q in ladder if scale == 1.0 else ladder[-1:]:
            data = _encode_once(candidate, out_fmt, q)
            if best is None or len(data) < len(best[0]):
                best = (data, candidate.size, q)
            if len(data) <= budget:
                return {
                    "data": data,
                    "format": out_fmt,
                    "mime_type": _IMAGE_MIME[out_fmt],
                    "size": candidate.size,
                    "bytes": len(data),
                    "quality": q,
                    "downscaled_for_transport": stepped,
                    "within_budget": True,
                }
            stepped = True
        if scale <= floor_scale + 1e-9:
            break
        scale = max(floor_scale, scale * IMAGE_SHRINK_FACTOR)

    if best is None:  # unreachable: the loop encodes at least once
        raise RuntimeError("image encoding produced no candidate")
    data, size, q = best
    return {
        "data": data,
        "format": out_fmt,
        "mime_type": _IMAGE_MIME[out_fmt],
        "size": size,
        "bytes": len(data),
        "quality": q,
        "downscaled_for_transport": True,
        "within_budget": False,
    }


_SHEET_BG = (24, 26, 31)
_SHEET_PLACEHOLDER = (92, 96, 104)


def _sheet_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    bundled = Path(__file__).parent / "fonts" / "ComicNeue-Bold.ttf"
    try:
        return ImageFont.truetype(str(bundled), size)
    except Exception:
        return ImageFont.load_default(size=size)


def build_contact_sheet(
    tiles: list[tuple[str, Image.Image | None]],
    *,
    max_dim: int = 1024,
    pad: int = 6,
) -> tuple[Image.Image, int, int]:
    """Tile ``(label, image-or-None)`` pairs into a roughly square grid.

    Columns = ceil(sqrt(n)). Every cell is square so the sheet stays within ``max_dim``
    on its longest edge; images are letterboxed (aspect preserved). A ``None`` image
    renders as a grey placeholder tile with a centered ``no take`` note. The label is
    drawn top-left on a dark backing so it stays legible over any art.
    Returns ``(sheet, columns, rows)``.
    """
    n = len(tiles)
    if n < 1:
        raise ValueError("contact sheet needs at least one tile")
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    longest = max(cols, rows)
    cell = max(64, (max_dim - pad * (longest + 1)) // longest)
    sheet = Image.new(
        "RGB", (cols * cell + pad * (cols + 1), rows * cell + pad * (rows + 1)), _SHEET_BG
    )
    draw = ImageDraw.Draw(sheet)
    font = _sheet_font(max(12, cell // 16))
    note_font = _sheet_font(max(14, cell // 10))

    for idx, (label, tile_img) in enumerate(tiles):
        x0 = pad + (idx % cols) * (cell + pad)
        y0 = pad + (idx // cols) * (cell + pad)
        if tile_img is None:
            draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=_SHEET_PLACEHOLDER)
            nb = draw.textbbox((0, 0), "no take", font=note_font)
            draw.text(
                (x0 + (cell - (nb[2] - nb[0])) // 2 - nb[0], y0 + (cell - (nb[3] - nb[1])) // 2 - nb[1]),
                "no take",
                font=note_font,
                fill=(235, 235, 235),
            )
        else:
            thumb = _flatten_to_rgb(tile_img)
            thumb.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x0 + (cell - thumb.width) // 2, y0 + (cell - thumb.height) // 2))
        lb = draw.textbbox((0, 0), label, font=font)
        draw.rectangle((x0, y0, x0 + (lb[2] - lb[0]) + 10, y0 + (lb[3] - lb[1]) + 8), fill=(0, 0, 0))
        draw.text((x0 + 5 - lb[0], y0 + 3 - lb[1]), label, font=font, fill=(255, 230, 90))
    return sheet, cols, rows


def _image_budget_args(args: dict[str, Any]) -> tuple[str, int]:
    fmt = _normalize_image_format(args.get("format"))
    max_bytes = _clamp_int(
        args.get("max_bytes"),
        default=DEFAULT_IMAGE_MAX_BYTES,
        lo=MIN_IMAGE_MAX_BYTES,
        hi=MAX_IMAGE_MAX_BYTES,
        name="max_bytes",
    )
    return fmt, max_bytes


IMAGE_BLOCK_MODES: tuple[str, ...] = ("image", "resource", "both")
MAX_VLM_QUESTION_CHARS = 1000
_IMAGE_BLOCK_PROP: dict[str, Any] = {
    "type": "string",
    "enum": list(IMAGE_BLOCK_MODES),
    "description": "How the image is returned (default 'image' = native MCP image block). If your client shows no image, use 'resource' (MCP embedded resource with a base64 blob and a panelpress:// URI) or call ask_vlm_about_image. 'both' returns the image block AND the resource, doubling the payload size.",
}


def _image_block_arg(args: dict[str, Any]) -> str:
    mode = str(args.get("image_block") if args.get("image_block") is not None else "image")
    mode = mode.strip().lower() or "image"
    if mode not in IMAGE_BLOCK_MODES:
        raise ValueError(f"image_block must be one of {', '.join(IMAGE_BLOCK_MODES)}")
    return mode


def _image_result(
    meta: dict[str, Any],
    enc: dict[str, Any],
    *,
    image_block: str = "image",
    resource_uri: str | None = None,
) -> dict[str, Any]:
    meta.update(
        {
            "format": enc["format"],
            "mime_type": enc["mime_type"],
            "returned_size": list(enc["size"]),
            "bytes": enc["bytes"],
            "downscaled_for_transport": enc["downscaled_for_transport"],
        }
    )
    if enc["quality"] is not None:
        meta["quality"] = enc["quality"]
    if not enc["within_budget"]:
        meta["within_budget"] = False
    b64 = base64.b64encode(enc["data"]).decode("ascii")
    content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(meta)}]
    if image_block in {"image", "both"}:
        content.append({"type": "image", "data": b64, "mimeType": enc["mime_type"]})
    if image_block in {"resource", "both"}:
        # MCP EmbeddedResource: some clients drop ImageContent but surface embedded blobs.
        content.append(
            {
                "type": "resource",
                "resource": {"uri": resource_uri, "mimeType": enc["mime_type"], "blob": b64},
            }
        )
    return {"content": content, "isError": False}


def _validate_region_box(raw: Any) -> list[float]:
    """Validate a normalized [x0, y0, x1, y1] box (0 <= x0 < x1 <= 1, 0 <= y0 < y1 <= 1)."""
    return validate_region_box(raw, label="region_box")


INPAINT_REGION_NAMES: tuple[str, ...] = ("face", "hands", "upper_half", "lower_half", "full_img2img")
_MASK_OVERLAY_ALPHA = 115  # ~45% red tint


def _overlay_mask_on_render(render: Image.Image, mask_png: bytes) -> Image.Image:
    """Tint ``render`` red (45%) where the mask is > 127 and outline the mask bounding box."""
    base = _flatten_to_rgb(render)
    with Image.open(io.BytesIO(mask_png)) as opened:
        mask = opened.convert("L")
    if mask.size != base.size:
        mask = mask.resize(base.size, Image.Resampling.NEAREST)
    alpha = mask.point([0] * 128 + [_MASK_OVERLAY_ALPHA] * 128)
    base.paste(Image.new("RGB", base.size, (255, 0, 0)), mask=alpha)
    bbox = mask.point([0] * 128 + [255] * 128).getbbox()
    if bbox is not None:
        ImageDraw.Draw(base).rectangle(
            [bbox[0], bbox[1], max(bbox[0], bbox[2] - 1), max(bbox[1], bbox[3] - 1)],
            outline=(255, 235, 0),
            width=max(2, min(base.size) // 256),
        )
    return base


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
        "manage_waivers",
        "Add, list, or remove project waivers for INTENTIONAL Page Critic (scope='critic') or script-lint (scope='lint') findings. A waiver matches an issue when `code` is equal and every optional constraint set (page_number, slot_id, match = case-insensitive substring of the issue message/details/original text, e.g. 'HSSSS-THUNK!') also matches. Waived findings are moved to waived_issues (annotated with the waiver id) instead of being hidden, and are excluded from pass/fail, score, and blocking/warning counts; a lint waiver on non_canonical_sfx also stops auto_clean from rewriting the matched SFX text. `reason` is required. non_ascii_leak lint findings can never be waived (they guard against model token leaks).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "action": {
                "type": "string",
                "enum": ["add", "list", "remove"],
                "description": "Operation to perform on project waivers.",
            },
            "scope": {
                "type": "string",
                "enum": ["critic", "lint"],
                "description": "Required for add; optional filter for list.",
            },
            "code": {"type": "string", "description": "Required for add: exact issue code to waive (e.g. 'awkward_or_misspelled_sfx', 'non_canonical_sfx', 'sfx_per_page_cap')."},
            "page_number": {"type": "integer", "description": "Optional: restrict the waiver to this 1-based page."},
            "slot_id": {"type": "string", "description": "Optional: restrict the waiver to this slot ('s1' or 'p1_s1')."},
            "match": {"type": "string", "description": "Optional case-insensitive substring that must appear in the issue message/details/original text (e.g. 'HSSSS-THUNK!')."},
            "reason": {"type": "string", "description": "Required for add: why this finding is intentional."},
            "waiver_id": {"type": "string", "description": "Required for remove."},
        },
        required=["slug", "action"],
        read_only=False,
        destructive=True,  # action='remove' permanently deletes a waiver record
        idempotent=False,
        open_world=False,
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
            "cadence": {"type": "string", "description": "Voice Fingerprint: sentence rhythm & punctuation cadence (Writers' Room & Audio Acting only)."},
            "subtext_avoidance": {"type": "string", "description": "Voice Fingerprint: what this character talks around or avoids naming directly."},
            "verbal_habits": {"type": "array", "items": {"type": "string"}, "description": "Voice Fingerprint: signature verbal tics or phrasing habits."},
            "never_says": {"type": "array", "items": {"type": "string"}, "description": "Voice Fingerprint: forbidden words/cliches this character never utters."},
            "sample_lines": {"type": "array", "items": {"type": "string"}, "description": "Voice Fingerprint: 1-3 in-character sample dialogue lines."},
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
            "Patch a page's template_id, scene_header, dynamic_gutter_crossing, cover_meta, and/or individual slot prompts and lettering. "
            "Set panel_type='character' (default) with character_profile_ids to enable Cast Bible reference locks, "
            "or panel_type='environment' to disable character locks. "
            "Lettering fields: balloons=[{id, speaker, text, style ('speech'|'thought'|'shout'|'whisper'), "
            "position ('auto'|'top_left'|'top_right'|'bottom_left'|'bottom_right'|'top_center'|'bottom_center'), "
            "coords: [x0,y0,x1,y1], tail_target: [x,y], linked_to: '<partner_balloon_id>', cross_gutter: bool}], "
            "captions=[{text, position ('auto'|'top'|'bottom'|'top_left'|'top_right'|'bottom_left'|'bottom_right'), coords: [x0,y0,x1,y1], cross_gutter: bool}], "
            "sfx=[{text, position, coords: [x,y], color: '#fd79a8', outline_color: '#10131a', "
            "sfx_style ('auto'|'impact_burst'|'kinetic_slant'|'neon_glow'|'noir_ink'|'whisper_float'), "
            "angle (-45..45), scale (0.5..2.0), curve (-1.0..1.0), cross_gutter: bool}]. "
            "COORDS: all lettering coords are normalized 0..1 WITHIN THE PANEL (0,0 = top-left of the slot, "
            "1,1 = bottom-right); balloon/caption coords are a rect [x0,y0,x1,y1], sfx coords are the center point [x,y], "
            "tail_target is the [x,y] point the balloon tail points at. Supplying coords PINS the item there (lock_coords is "
            "set to true automatically unless you pass lock_coords explicitly; an existing object resent with lock_coords=false "
            "keeps its coords ignored, so omit that field or set it true); coords=null returns the item to automatic placement. "
            "Each slot's balloons/captions/sfx lists REPLACE the stored lists; to move or resize a single item without "
            "resending the lists use nudge_lettering. Re-run composite_page afterwards to see changes."
        ),
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "Target 1-based page number."},
            "template_id": {"type": "string", "description": "Optional new Koma-Wari template ID (see list_templates)."},
            "scene_header": {"type": "string", "description": "Optional running folio header."},
            "music_theme": {"type": "string", "description": "Optional per-page musical underscore theme override (see list_audio_catalog; pass 'auto' to clear)."},
            "dynamic_gutter_crossing": {"type": "boolean", "description": "Allow compositor to cross interior panel gutters cleanly with cross_gutter lettering."},
            "cover_meta": {"type": "object", "description": "Optional cover/back-cover metadata fields."},
            "slots": {
                "type": "object",
                "description": (
                    "Map of slot_id ('s1', 's2', ...) to partial updates: chunks[4] "
                    "([subject_pose, wardrobe_props, lighting_mood, medium_camera]), "
                    "panel_type ('character'|'environment'), "
                    "shot_scale ('wide_shot'|'medium_shot'|'medium_close_up'|'close_up'|'extreme_close_up'), "
                    "character_profile_ids (list[str]), character_states (object mapping profile_id -> state_id), "
                    "balloons (list[object], supporting cross_gutter), captions (list[object], supporting cross_gutter), "
                    "sfx (list[object], supporting cross_gutter), breakout_edges (list of 'top'|'bottom'|'left'|'right'), "
                    "breakout_strength (0.0..1.0), breakout_mask_path (optional project-relative PNG mask path), "
                    "crop_center ([x, y] in 0..1), model (str), "
                    "reference_images (list[str] of project-relative image paths, e.g. a cast member's "
                    "sheet_paths entry from get_project or a location sheet render). "
                    "reference_images are always passed to the engine for that slot (even environment panels), "
                    "ahead of auto-resolved cast/location sheets and up to the model's reference cap; they lock "
                    "identity/props/setting on multi-reference-capable models (e.g. flux_3_klein, qwen_image_2.1) "
                    "and are ignored by models without reference support. To see what a take actually used, read "
                    "that PanelRender's reference_images_used / used_reference_labels (render_slot result, or "
                    "get_project with full=true)."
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
        "nudge_lettering",
        (
            "Move/resize ONE balloon, caption, or sfx (or set a balloon's tail_target) without resending the slot's "
            "lettering lists. Select the item with item_id (the id shown in get_project / update_page_slots slot "
            "summaries) or a 0-based index within its kind list. Coordinates are normalized 0..1 within the panel: "
            "balloon/caption rect [x0,y0,x1,y1], sfx center [x,y]. Use ONE of: dx/dy (relative shift, e.g. 0.05 = 5% of "
            "the panel width/height; size is kept and the result is clamped inside the panel), coords (absolute), or "
            "unpin=true (clear coords so the item returns to automatic placement); tail_target [x,y] may accompany any "
            "of them (balloons only). Moving pins the item (lock_coords=true). A relative nudge of an item that has no "
            "stored coords uses its resolved position from the last composite_page; if none is available (never "
            "composited, server restarted) it fails with a clear error - call composite_page first or pass absolute "
            "coords. Allowed on locked slots (lettering is independent of the art lock). Re-run composite_page to see "
            "the result."
        ),
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "kind": {
                "type": "string",
                "enum": ["balloon", "caption", "sfx"],
                "description": "Which lettering list the item lives in.",
            },
            "item_id": {"type": "string", "description": "Item id (Balloon/Caption/SfxItem id). Preferred over index."},
            "index": {"type": "integer", "description": "0-based index within the kind's list (fallback when item_id is unknown)."},
            "dx": {"type": "number", "description": "Relative horizontal shift in panel widths (-1..1); positive moves right."},
            "dy": {"type": "number", "description": "Relative vertical shift in panel heights (-1..1); positive moves down."},
            "coords": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 4,
                "description": "Absolute normalized position: [x0,y0,x1,y1] for balloon/caption, [x,y] center for sfx.",
            },
            "tail_target": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Balloons only: normalized [x,y] point in the panel the tail should point at.",
            },
            "unpin": {
                "type": "boolean",
                "description": "Clear coords so the item returns to automatic placement (cannot combine with dx/dy/coords).",
            },
        },
        required=["slug", "page_number", "slot_id", "kind"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "swap_slots",
        (
            "Swap the CONTENT of two slots on the same page (e.g. 'p2_s1' <-> 'p2_s2') without re-rendering: renders, "
            "active take, prompts/chunks, cast refs, balloons/captions/sfx, crop_center, lock/approval state - everything "
            "except slot_id and panel_id (which belong to the template position; image files stay where they are). "
            "Lettering coords are normalized so they travel with the content. Refuses locked/approved slots unless "
            "allow_locked=true. Takes a page snapshot first (undoable), and clears the page's composite and critic report "
            "as stale - call composite_page afterwards. The response includes aspect_warnings when an image's aspect now "
            "differs >25% from its new slot box (fix with crop_slot crop_center or re-render)."
        ),
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "slot_a": {"type": "string", "description": "First slot ID ('s1') or panel ID ('p2_s1')."},
            "slot_b": {"type": "string", "description": "Second slot ID ('s2') or panel ID ('p2_s2'); must differ from slot_a."},
            "allow_locked": {
                "type": "boolean",
                "description": "Swap even if either slot is locked/approved (lock state travels with the content). Default false.",
            },
        },
        required=["slug", "page_number", "slot_a", "slot_b"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    _tool_spec(
        "render_slot",
        "Render artwork for a single panel slot (pass page_number when slot_id is 's1' etc.). Set async_mode=true for slow local/Tiiny NPU renders (e.g. 5-6 min Qwen-Image-2.1) to receive a job_id immediately and poll via get_job_status. Returns take info or status='approval_needed' if human UI approval is required. Identity/prop/setting locks: the slot's `reference_images` (project-relative paths set via update_page_slots, e.g. a cast sheet or location sheet) are always passed first, then auto-resolved cast/location sheets, capped by the model's reference limit; multi-reference-capable models honor them, others ignore them. The resulting take lists what was passed in its `reference_images_used` / `used_reference_labels`. If the take comes out tonally off versus sibling panels, prefer match_scene_tones over rerolling.",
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
        "Poll an asynchronous render_slot, inpaint_slot, render_cast_sheet, render_location_sheet, run_page_critic, or ask_vlm_about_image job created with async_mode=true.",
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
        "Cancel an active asynchronous render, inpaint, cast-sheet, location-sheet, page-critic (run_page_critic), or ask_vlm_about_image job.",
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
        "Perform localized Directive-5 masked inpainting on a panel's active render. Requires a valid >=64x64 mask with >=100 active pixels (>127 alpha/luma); supply it via mask_b64 / mask_path, or let the server build a feathered mask from `region` (named area) or `region_box` ([x0,y0,x1,y1] normalized 0..1 within the active render). "
        "Mask precedence: mask_b64 > mask_path > region_box/region (a given region is ignored when an explicit mask is present; pass only one of region / region_box). region='full_img2img' runs an unmasked whole-panel img2img denoise pass instead of a localized edit. "
        "RECOMMENDED for small fixes (garbled glyph, door gap, stray hand): first call with region_box + dry_run=true to get the active render with the mask tinted red plus {mask_active_pixels, mask_bbox_px, aligned_size, would_pass_directive5, region_resolved} - nothing is rendered or queued - adjust the box until it hugs the defect, then repeat WITHOUT dry_run using strength ~0.35-0.55 and async_mode=true (poll get_job_status). Tiny boxes can fail Directive 5 (<100 active pixels); dry_run tells you before you commit.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "slot_id": {"type": "string", "description": "Slot ID ('s1') or panel ID ('p1_s1')."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "region": {
                "type": "string",
                "enum": ["face", "hands", "upper_half", "lower_half", "full_img2img"],
                "description": "Named server-built mask area ('face' uses face detection; 'full_img2img' = unmasked whole-panel denoise). For a custom area use region_box instead. Ignored when mask_b64/mask_path is given; do not combine with region_box.",
            },
            "region_box": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Custom edit box [x0, y0, x1, y1], normalized 0..1 of the panel's active render (origin top-left, 0 <= x0 < x1 <= 1, 0 <= y0 < y1 <= 1). Feathered and 64px-aligned by the server. Ignored when mask_b64/mask_path is given; do not combine with region.",
            },
            "dry_run": {
                "type": "boolean",
                "default": False,
                "description": "When true, render and queue NOTHING: return the active render (JPEG image block) with the resulting mask overlaid in red (45% tint) plus JSON meta {mask_active_pixels, mask_bbox_px, aligned_size, would_pass_directive5, region_resolved, region_requested, mask_source}. Uses the same mask builder and Directive 5 validator as the real call and never touches the Protected Node approval gate.",
            },
            "mask_b64": {"type": "string", "description": "Base64-encoded PNG alpha/luma mask (white > 127 = edit area). Takes precedence over mask_path and region/region_box."},
            "mask_path": {"type": "string", "description": "Project-relative mask image path (alternative to mask_b64; takes precedence over region/region_box)."},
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
        "match_scene_tones",
        (
            "Fix Page Critic `cross_panel_consistency_drift` (same character, same scene, one panel brighter/darker/"
            "off-color) WITHOUT rerolling art: grades drifting character panels toward the scene's reference or median "
            "tone (Reinhard mean/std transfer in CIELAB measured on the same face/torso patch the critic uses, applied "
            "to the whole panel; luma-only for bw_manga so grayscale is preserved; image size never changes). Each "
            "graded panel is written as a NEW take (derived_from=<old render_id>, postprocess='tone_match') and made "
            "active; the previous take is kept, so undo any slot with switch_take(old_render_id). Select panels with "
            "`panels` (e.g. ['p1_s1','p1_s2']) or `page_number` (+ `include_adjacent`, default true, the same "
            "neighbour page the critic compares). Optionally pin `reference_panel` (that panel is left untouched and "
            "its tone is the target); otherwise the target is the group's median. Recommended: call with dry_run=true "
            "first to read per-group before/after metrics (the SAME luma_spread/rgb_spread/hue metrics and `diverged` "
            "predicate the critic uses; nothing is written), then call again with dry_run=false, then composite_page "
            "(pages that already had a composite are re-composited automatically) and run_page_critic to confirm. "
            "Locked/approved slots are skipped unless include_locked=true; blueprint-grid placeholder renders are "
            "skipped. By default (only_diverged=true, also for explicit `panels`) only groups the critic would flag "
            "(before.diverged=true) are graded; the rest report skipped_reason='group_not_diverged' and create no takes "
            "(pass only_diverged=false to force). Each group reports graded and resolved (null if not graded; false = "
            "still diverged after grading) plus, when unresolved, a `hint` naming the metric(s) still tripping "
            "(luma/rgb/hue); the response carries unresolved_groups. Mean/std transfer cannot fix a hue/lighting clash "
            "(e.g. cyan vs amber light): then pick a reference_panel with the intended lighting, re-render that panel "
            "with reference_images or an adjusted lighting prompt, or waive via manage_waivers if intentional. If grading "
            "would make a group worse on luma_spread, rgb_spread and max_hue_diff alike, it is not applied "
            "(skipped_reason='would_worsen', graded=false). "
            "Per-slot results report {panel, old_render_id, new_render_id, skipped_reason}. Note: the "
            "compositor still applies its gentle page-level tone harmonizer on top of the matched takes; this only "
            "moves panels toward the page median and does not undo the match."
        ),
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "panels": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Panel refs to match as one set per (character, scene), e.g. ['p1_s1','p1_s2']. Provide this OR page_number.",
            },
            "page_number": {
                "type": "integer",
                "description": "1-based page: auto-select the character panels the critic would group on this page (+ adjacent page). Provide this OR panels.",
            },
            "include_adjacent": {
                "type": "boolean",
                "description": "With page_number: also group with the adjacent page like the critic does (default true).",
            },
            "reference_panel": {
                "type": "string",
                "description": "Optional panel ref (e.g. 'p1_s1') whose tone is the target and which is left unchanged. Default: median of the group.",
            },
            "strength": {
                "type": "number",
                "description": "Blend 0..1 between original (0) and fully graded (1). Default 0.85.",
            },
            "dry_run": {
                "type": "boolean",
                "description": "Compute and report before/after drift metrics without writing files or changing the project (default false).",
            },
            "include_locked": {
                "type": "boolean",
                "description": "Also grade locked/approved slots (default false: they are skipped and reported).",
            },
            "only_diverged": {
                "type": "boolean",
                "description": "Default true: only grade (character, scene) groups the critic would flag (before.diverged=true); other groups' panels are skipped with skipped_reason='group_not_diverged' and no takes are created. Applies to explicit `panels` too. Pass false to force grading of non-diverged groups.",
            },
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=False,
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
        "Run Page Critic checks (balloon/face overlap, tail bounds, reading order, SFX spelling, cross-panel consistency) on a composited page. Set async_mode=true (recommended whenever use_vlm=true) to get a job_id immediately and poll get_job_status; the completed job's result is the critic_report plus a small page pointer (page_number, template_id, composite_path); use get_project for full page state. Findings that are intentional (e.g. a deliberate 'HSSSS-THUNK!' SFX) can be exempted with manage_waivers (scope='critic'); waived findings move to the report's waived_issues / waived_count and no longer affect passed, score, or the per-category booleans.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "use_vlm": {"type": "boolean", "description": "Include online VLM spread inspection when available (default true)."},
            "async_mode": {
                "type": "boolean",
                "description": "Queue the critic in background and immediately return job_id for get_job_status polling (default false; recommended when use_vlm=true to avoid client timeouts).",
            },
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
        "Fetch a rendered panel, cast sheet, audit crop, or composited page from a project and return it as a native image block so you can visually inspect it for defects. "
        "Defaults are tuned for MCP clients with tool-result size limits: format='auto' returns JPEG (q85) and max_bytes (default 400000, clamped 50000..3000000) caps the encoded payload by stepping down quality and then dimensions (meta reports downscaled_for_transport). "
        "Pass format='png' (lossless, larger) when you need to pixel-peep small details, and raise max_bytes if you need more fidelity. "
        "If your client displays no image, pass image_block='resource' (embedded resource) or use ask_vlm_about_image.",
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
            "format": {
                "type": "string",
                "enum": ["auto", "jpeg", "webp", "png"],
                "description": "Image encoding (default 'auto' = JPEG quality ~85). 'png' is lossless; 'webp' is smaller than JPEG on most art.",
            },
            "max_bytes": {
                "type": "integer",
                "description": "Max encoded image bytes (50000..3000000, default 400000). Larger images are re-encoded at lower quality, then downscaled (floor 256px).",
            },
            "image_block": _IMAGE_BLOCK_PROP,
        },
        required=["slug", "rel_path"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "inspect_page_panels",
        "Contact sheet: the fast way to eyeball every panel on a page in ONE call. Tiles each slot's current (active) take for the given page into a labelled grid (slot_id + short take id; unrendered slots show a grey 'no take' tile) and returns one image block plus JSON listing tiles [{slot_id, rel_path, take_id, tile_index}]. "
        "Then call inspect_image with a tile's rel_path for detail. Same transport defaults as inspect_image (format/max_bytes/image_block). Set include_composite=true to append the composited page as an extra tile.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_number": {"type": "integer", "description": "1-based page number."},
            "max_dim": {
                "type": "integer",
                "description": "Longest edge of the contact sheet in px (256..2048, default 1024).",
            },
            "format": {
                "type": "string",
                "enum": ["auto", "jpeg", "webp", "png"],
                "description": "Image encoding (default 'auto' = JPEG quality ~85).",
            },
            "max_bytes": {
                "type": "integer",
                "description": "Max encoded image bytes (50000..3000000, default 400000).",
            },
            "include_composite": {
                "type": "boolean",
                "description": "Append the composited page (when it exists) as an extra final tile (default false).",
            },
            "image_block": _IMAGE_BLOCK_PROP,
        },
        required=["slug", "page_number"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    _tool_spec(
        "ask_vlm_about_image",
        "Ask the server's own vision model a specific question about a project image and get a text answer, for clients that cannot see image blocks (text-only or image-dropping MCP clients). "
        "Target the image with rel_path (e.g. 'pages/page_001.png' or a take path like 'panels/p1_s1_ren_abc.png') OR page_number + slot_id (that slot's active take). "
        "Uses the server's configured vision model (the same engine resolution as run_page_critic with use_vlm=true) and may incur per-call cost on paid engines; prefer ONE focused question per call. "
        "Use crop_box [x0,y0,x1,y1] (normalized 0..1) to zoom in on hands, glyphs/lettering, door gaps, or other small details before the image is sent. "
        "Returns {answer, observations[], confidence ('low'|'medium'|'high'), issues[{kind, location_hint, severity}], vlm_model, image_size_sent, crop_box, elapsed_s}; plain-text model replies fall back to answer with parse_fallback=true. "
        "Read-only: nothing is saved to the project. Fails with a clear error naming the config to set when no vision engine is enabled and online. "
        "Cost guard: rate-limited per project to 30 calls per rolling 60 minutes by default (server.vlm_ask_hourly_limit in studio config or PANELPRESS_VLM_ASK_HOURLY_LIMIT; 0 = unlimited); the 31st call returns an error {error:'vlm_ask_rate_limited', limit, window_s, retry_after_s} - wait retry_after_s rather than retrying, and batch your questions. Invalid requests and 'no vision engine' errors do not count. "
        "Set async_mode=true to get a job_id and poll get_job_status (recommended for slow local models).",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "rel_path": {
                "type": "string",
                "description": "Project-relative image path (e.g. 'pages/page_001.png', 'panels/p1_s1_ren_abc.png'). Omit when using page_number + slot_id.",
            },
            "page_number": {
                "type": "integer",
                "description": "1-based page number (with slot_id: inspect that slot's active take).",
            },
            "slot_id": {"type": "string", "description": "Slot id on page_number (e.g. 's1'); uses its active take."},
            "question": {
                "type": "string",
                "description": "One focused question about the image (max 1000 chars), e.g. 'How many fingers are on the left hand?'.",
            },
            "crop_box": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Optional [x0, y0, x1, y1] normalized 0..1 region to crop and zoom before asking (x0<x1, y0<y1).",
            },
            "async_mode": {
                "type": "boolean",
                "description": "Queue in background and immediately return job_id for get_job_status polling (default false).",
            },
        },
        required=["slug", "question"],
        read_only=True,
        destructive=False,
        idempotent=False,
        open_world=True,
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
        "Lint project panel scripts, balloons, captions, and character/location references; optionally auto-clean non-blocking hygiene issues. Intentional findings (e.g. a stylised SFX that non_canonical_sfx would auto-rewrite) can be waived with manage_waivers (scope='lint', code + match): waived findings are reported in waived_issues, do not count toward blocking/warning totals, and their text is NOT auto-cleaned. non_ascii_leak can never be waived.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "auto_clean": {"type": "boolean", "description": "Automatically clean fixable script issues (default true)."},
            "strict": {"type": "boolean", "description": "Return HTTP 422 if blocking lint issues remain (default false)."},
            "strict_slop_gate": {"type": "boolean", "description": "Treat AI dialogue slop findings as blocking errors (default false)."},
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
            "music_theme": {"type": "string", "description": "Optional musical underscore theme override (see list_audio_catalog)."},
            "dynamic_page_scores": {"type": "boolean", "description": "Automatically crossfade between dramatic-arc or per-page musical score motifs as pages turn (default true)."},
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
        "compose_lyria_score",
        "Compose strictly-instrumental Google Lyria film-score WAV loops for interior comic pages (requires GEMINI_API_KEY). Cached scores are automatically preferred over procedural synthesis in the Cinema Player, Audio Drama WAV, Motion Comic MP4, and Episode Reel exports.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "model": {
                "type": "string",
                "enum": ["lyria-3-clip-preview", "lyria-3-pro-preview", "lyria-3.5", "lyria-4"],
                "description": "Google Lyria model ID (default lyria-3-clip-preview).",
            },
            "page_numbers": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional subset of 1-based page numbers to score (defaults to all interior pages).",
            },
            "themes": {
                "type": "object",
                "description": "Optional map of page number string -> music_theme override.",
            },
            "dynamic_page_scores": {
                "type": "boolean",
                "description": "Use dramatic-arc per-page score motifs when themes are not explicitly overridden (default true).",
            },
            "force": {"type": "boolean", "description": "Regenerate even if a cached Lyria WAV exists (default false)."},
            "custom_prompt": {"type": "string", "description": "Optional instrumental mood/instrumentation direction (vocals automatically banned)."},
        },
        required=["slug"],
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
            "include_music": {"type": "boolean", "description": "Include adaptive procedural musical scene score sidechain-ducked under speech (default true)."},
            "voice_gain": {"type": "number", "description": "Voice mix gain 0.0-2.0 (default 1.0)."},
            "sfx_gain": {"type": "number", "description": "SFX mix gain 0.0-2.0 (default 0.78)."},
            "ambient_gain": {"type": "number", "description": "Ambient bed gain 0.0-1.0 (default 0.24)."},
            "music_gain": {"type": "number", "description": "Musical underscore gain 0.0-1.0 (default 0.22)."},
            "music_theme": {"type": "string", "description": "Optional explicit musical score theme (see list_audio_catalog; auto-inferred from style if omitted)."},
            "dynamic_page_scores": {"type": "boolean", "description": "Automatically crossfade between dramatic-arc or per-page musical score motifs as pages turn (default true)."},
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
            "include_music": {"type": "boolean", "description": "Include adaptive procedural musical score sidechain-ducked beneath speech (default true)."},
            "music_gain": {"type": "number", "description": "Musical score gain 0.0-1.0 (default 0.22)."},
            "music_theme": {"type": "string", "description": "Optional musical underscore theme override (see list_audio_catalog)."},
            "dynamic_page_scores": {"type": "boolean", "description": "Automatically crossfade between dramatic-arc or per-page musical score motifs as pages turn (default true)."},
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
        "Compile structured multi-scene beats or raw screenplay text into Koma-Wari pages in one call, auto-selecting cinematic templates by beat count and pacing, and populating visual chunks, balloons, captions, SFX, and cast locks.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "scenes": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "description": "Ordered scene/page entries: {title?, template_id?, pacing?, location_id?, beats: [{description, subject_pose?, wardrobe_props?, lighting_mood?, medium_camera?, speaker?, dialogue?, dialogue_style?, caption?, sfx?, cast_ids?, panel_type?, shot_scale?}]}.",
                "items": {"type": "object"},
            },
            "script_text": {
                "type": "string",
                "description": "Optional raw screenplay / beat-sheet text (e.g. 'SCENE 1: Rooftop [pacing: action]\\n- Beat | KIRA: \"Go!\" [SFX: WHOOSH]') used when scenes is omitted.",
            },
            "style_preset": {"type": "string", "description": "Optional style preset ID to apply before storyboarding."},
            "replace_existing_empty": {
                "type": "boolean",
                "description": "Reuse Page 1 if it has no rendered panels or dialogue yet (default true).",
            },
            "dry_run": {
                "type": "boolean",
                "description": "Preview planned template assignments without mutating the project (default false).",
            },
        },
        required=["slug"],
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
        "export_episode_reel",
        "Stitch multiple chapters/issues into one continuous H.264/AAC Motion Comic Episode Reel MP4 with animated chapter bumpers and unified time-shifted .srt/.vtt subtitles.",
        {
            "slug": {"type": "string", "description": "Primary project slug where the stitched Episode Reel will be saved under exports/."},
            "chapter_slugs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered list of 1..12 project slugs to stitch (auto-discovers matching series_id chapters if omitted).",
            },
            "aspect_ratio": {"type": "string", "enum": ["landscape", "portrait", "square"], "description": "Output framing (default landscape 1280x720)."},
            "fps": {"type": "integer", "description": "Frame rate 12-30 (default 24)."},
            "burn_subtitles": {"type": "boolean", "description": "Burn lower-third cinema subtitles (default false)."},
            "include_chapter_bumpers": {"type": "boolean", "description": "Insert animated CHAPTER 01/02 divider cards between chapters (default true)."},
            "bumper_sec": {"type": "number", "description": "Bumper duration in seconds 0.8-5.0 (default 2.0)."},
            "include_music": {"type": "boolean", "description": "Include adaptive procedural musical score (default true)."},
            "music_theme": {"type": "string", "description": "Optional musical underscore theme override."},
            "dynamic_page_scores": {"type": "boolean", "description": "Automatically crossfade between dramatic-arc or per-page musical score motifs as pages turn (default true)."},
            "engine_id": {"type": "string", "description": "Optional TTS engine override."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "list_audio_catalog",
        "List all PanelPress foley SFX categories, loopable ambient soundbeds, and adaptive procedural musical score themes (with recommended comic style mappings).",
        {},
        read_only=True,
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
    _tool_spec(
        "auto_polish_issue",
        "Audit and auto-polish every page (or selected pages) of a multi-page comic issue in one pass: lettering/SFX repair, optional OCR baked-text healing, recompositing, and Page Critic scoring.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_numbers": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional list of specific 1-indexed page numbers to polish (defaults to all pages).",
            },
            "use_vlm": {"type": "boolean", "description": "Run VLM Hybrid Page Critic verification on each page (default false)."},
            "heal_ocr_baked_text": {"type": "boolean", "description": "Scan & heal OCR-detected baked text via targeted inpaint/reroll (default false)."},
            "ocr_heal_engine_id": {"type": "string", "description": "Optional image engine ID override for OCR healing."},
            "override_locked": {"type": "boolean", "description": "Allow healing locked/approved slots (default false)."},
            "save_snapshot": {"type": "boolean", "description": "Save pre-polish page snapshots before modifying (default true)."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "export_all_issue_formats",
        "Export a complete multi-page comic issue bundle in one call: 300 DPI Tankobon PDF, ComicInfo.xml CBZ, 800px Webtoon vertical-scroll ZIP, 5-column Continuity Sheet, and optionally Spatial Stereo Audio Drama WAV & Motion Comic MP4.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "page_numbers": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional subset of page numbers (defaults to entire issue).",
            },
            "include_covers": {"type": "boolean", "description": "Include front & back covers in Webtoon vertical scroll (default true)."},
            "include_audio_drama": {"type": "boolean", "description": "Also mix & export full-issue Spatial Stereo Audio Drama WAV (default false)."},
            "include_motion_comic": {"type": "boolean", "description": "Also encode H.264/AAC Motion Comic MP4 + .srt/.vtt subtitles (default false)."},
            "motion_aspect_ratio": {"type": "string", "enum": ["landscape", "portrait", "square"], "description": "Motion Comic aspect preset (default landscape)."},
            "include_title_card": {"type": "boolean", "description": "Include animated title card intro on Motion Comic MP4 (default true)."},
            "include_music": {"type": "boolean", "description": "Include adaptive procedural musical score on audio/video exports (default true)."},
            "music_theme": {"type": "string", "description": "Optional musical score theme override."},
            "dynamic_page_scores": {"type": "boolean", "description": "Automatically crossfade between dramatic-arc or per-page musical score motifs as pages turn (default true)."},
            "tts_engine_id": {"type": "string", "description": "Optional TTS engine override."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "audit_dialogue_slop",
        "Run the deterministic Anti-Slop Dialogue Gate on a project: returns silent panel ratio, median/mean words per balloon, and flagged AI-slop defects without mutating state.",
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
        "plan_story_spine",
        "Pass 1 + Pass 2 Writers' Room scaffold: lock or LLM-synthesize a project's concrete Story Spine (plain-English stakes, protagonist goal/flaw, antagonist plan, climax mechanism, setup/payoff chain) and page-to-page Causal Beat Sheet so any director brain stays coherent.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "engine_id": {"type": "string", "description": "Optional writer LLM engine ID override."},
            "model": {"type": "string", "description": "Optional writer model override."},
            "spine": {"type": "object", "description": "Optional explicit StorySpine object to save directly."},
            "page_beats": {"type": "array", "description": "Optional explicit list of PageCausalBeat objects."},
            "generate_with_llm": {"type": "boolean", "description": "Synthesize missing spine/page_beats via writer LLM (default true)."},
            "fast_local": {"type": "boolean", "description": "Cap thinking tokens & token budget for fast local/NPU writers (auto-enabled on local adapters)."},
            "dry_run": {"type": "boolean", "description": "Preview without saving (default false)."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "audit_story_coherence",
        "Run deterministic Story Coherence checks (sample-line parroting, cryptic telegram fragmentation, speaker-not-in-panel, unbridged scene jumps, missing story spine) plus an optional Cold-Reader Blind Table Read (hiding the synopsis) to test if a first-time reader actually understands the story.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "use_llm": {"type": "boolean", "description": "Run LLM Cold-Reader Blind Table Read in addition to deterministic checks (default false)."},
            "engine_id": {"type": "string", "description": "Optional writer LLM engine ID override for Cold-Reader audit."},
            "model": {"type": "string", "description": "Optional writer model override for Cold-Reader audit."},
            "fast_local": {"type": "boolean", "description": "Cap thinking tokens & token budget for fast local/NPU Cold-Reader audits."},
        },
        required=["slug"],
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=True,
    ),
    _tool_spec(
        "rewrite_dialogue_writers_room",
        "Rewrite an issue's dialogue, captions, and dynamic cross-gutter/breakout cues through the 4-Pass Writers' Room (Story Spine -> Causal Beat Sheet -> Scene-by-Scene Dialogue -> Cold-Reader & Line Editor) while preserving 100% of existing rendered panel artwork.",
        {
            "slug": {"type": "string", "description": "Target project slug."},
            "engine_id": {"type": "string", "description": "Optional writer LLM engine ID override."},
            "model": {"type": "string", "description": "Optional writer model override."},
            "deterministic_only": {"type": "boolean", "description": "Run deterministic line editor (merge ellipsis-split balloons, convert narrator leaks) without calling an LLM (default false)."},
            "dry_run": {"type": "boolean", "description": "Preview before/after audit and proposed dialogue without saving changes (default false)."},
            "max_editor_passes": {"type": "integer", "description": "Max Pass 4 story/line-editor passes (0..4, default 2; capped to 1 when fast_local=true)."},
            "pipeline_mode": {"type": "string", "enum": ["auto", "standard", "full_4pass"], "description": "Writers' Room pipeline mode: 'full_4pass' runs Story Spine -> Causal Beats -> Page-by-Page Dialogue -> Editor; 'standard' runs whole-issue Pass 3+4; 'auto' picks best mode."},
            "run_cold_reader": {"type": "boolean", "description": "Run LLM Cold-Reader Blind Table Read during Pass 4 to catch and repair story confusions automatically (default false)."},
            "fast_local": {"type": "boolean", "description": "Fast local/NPU Writers' Room mode: caps thinking tokens, tightens per-pass max_tokens, and caps Pass 4 to 1 surgical edit pass for predictable local/NPU latency."},
            "async_mode": {"type": "boolean", "description": "Run rewrite in the background and return job_id + poll_url immediately (recommended for slow local NPU/GPU models; poll get_job_status)."},
            "spine": {"type": "object", "description": "Optional StorySpine ({premise, concrete_stakes, human_conflict, protagonist_goal, protagonist_flaw, antagonist_logic, antagonist_plan, irreversible_turn, climax_mechanism, ending_resonance, setup_payoff_chain})."},
        },
        required=["slug"],
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=True,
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
        "uri": "panelpress://catalog/audio",
        "name": "Audio & Musical Score Catalog",
        "description": "All 20 physical-modeling foley SFX categories, 16 ambient soundbeds, and 10 adaptive musical score themes.",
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
                target_eid = _validate_identifier(target_eid, name="engine_id")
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

        if name == "list_audio_catalog":
            _, data, is_err = await self._request_json(client, "GET", "/api/audio/catalog")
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
            if not is_err and isinstance(data, dict) and data.get("kind") == "page_critic":
                data = {**data, "result": _compact_critic_payload(data.get("result"))}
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
            plan_id = _validate_identifier(args.get("plan_id"), name="plan_id")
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
            profile_id = _validate_identifier(args.get("profile_id"), name="profile_id")
            char_name = str(args.get("name") or "").strip()
            if not char_name:
                raise ValueError("name is required")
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
                "cadence",
                "subtext_avoidance",
                "verbal_habits",
                "never_says",
                "sample_lines",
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
            profile_id = _validate_identifier(args.get("profile_id"), name="profile_id")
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
                    "music_theme": pg.get("music_theme"),
                    "slots": {sid: _compact_slot(s) for sid, s in (pg.get("slots") or {}).items()},
                }
            return _text_result(data, is_error=is_err)

        if name == "nudge_lettering":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=128, name="page_number")
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            kind = str(args.get("kind") or "").strip().lower()
            if kind not in {"balloon", "caption", "sfx"}:
                raise ValueError("kind must be one of 'balloon', 'caption', 'sfx'")
            payload = {
                k: v
                for k, v in args.items()
                if k not in {"slug", "page_number", "slot_id", "kind"} and v is not None
            }
            payload["kind"] = kind
            _, data, is_err = await self._request_json(
                client,
                "POST",
                f"/api/projects/{slug}/pages/{page_num}/slots/{slot_id}/lettering/nudge",
                json_body=payload,
            )
            if not is_err:
                data = _strip_project_blob(data)
            return _text_result(data, is_error=is_err)

        if name == "swap_slots":
            page_num = _clamp_int(args.get("page_number"), default=1, lo=1, hi=128, name="page_number")
            slot_a = _validate_identifier(args.get("slot_a"), name="slot_a")
            slot_b = _validate_identifier(args.get("slot_b"), name="slot_b")
            payload = {"slot_a": slot_a, "slot_b": slot_b, "allow_locked": bool(args.get("allow_locked", False))}
            _, data, is_err = await self._request_json(
                client,
                "POST",
                f"/api/projects/{slug}/pages/{page_num}/slots/swap",
                json_body=payload,
            )
            if not is_err and isinstance(data, dict) and isinstance(data.get("slots"), dict):
                data = {
                    **{k: v for k, v in data.items() if k not in {"project", "slots"}},
                    "slots": {sid: _compact_slot(s) for sid, s in data["slots"].items()},
                }
            return _text_result(data, is_error=is_err)

        if name == "render_slot":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/render", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "inpaint_slot":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload: dict[str, Any] = {}
            aliases = {
                "mask_base64": "mask_b64",
                "prompt_override": "prompt",
                "denoise_strength": "strength",
            }
            allowed_inpaint_keys = {
                "page_number",
                "mask_path",
                "mask_data_url",
                "mask_b64",
                "auto_align",
                "prompt",
                "negative_prompt",
                "strength",
                "steps",
                "cfg_scale",
                "seed",
                "engine_id",
                "model",
                "override_locked",
                "async_mode",
                "job_id",
                "region",
                "region_box",
                "dry_run",
            }
            dry_run = bool(args.get("dry_run", False))
            region_name = args.get("region")
            region_box = args.get("region_box")
            if region_name is not None and region_box is not None:
                raise ValueError("Pass only one of region (named area) or region_box ([x0,y0,x1,y1])")
            if region_box is not None:
                payload["region"] = _validate_region_box(region_box)
            elif region_name is not None:
                cleaned_region = str(region_name).strip().lower()
                if cleaned_region not in INPAINT_REGION_NAMES:
                    raise ValueError(
                        f"region must be one of {', '.join(INPAINT_REGION_NAMES)} "
                        "(use region_box for a custom [x0,y0,x1,y1] area)"
                    )
                payload["region"] = cleaned_region
            for k, v in args.items():
                if k in {"slug", "slot_id", "region", "region_box", "dry_run"} or v is None:
                    continue
                target_k = aliases.get(k, k)
                if target_k not in allowed_inpaint_keys:
                    continue
                payload.setdefault(target_k, v)
            if dry_run:
                # Read-only preview: never renders, queues, or consults the approval gate.
                payload.pop("async_mode", None)
                _, prev, prev_err = await self._request_json(
                    client,
                    "POST",
                    f"/api/projects/{slug}/slots/{slot_id}/inpaint/preview",
                    json_body=payload,
                )
                if prev_err or not isinstance(prev, dict):
                    return _text_result(prev, is_error=True)
                mask_b64_png = prev.get("mask_png_b64")
                meta = {
                    k: v for k, v in prev.items() if k not in {"mask_png_b64", "ok"}
                }
                meta = {"ok": True, "slug": slug, **meta}
                image_rel = _validate_rel_path(str(prev.get("image_path") or ""))
                resp = await client.get(f"/api/projects/{slug}/files/{image_rel}", headers=AGENT_HEADERS)
                if resp.status_code >= 400:
                    meta["image_error"] = _extract_error_detail(resp)
                    return _text_result(meta, is_error=True)
                with Image.open(io.BytesIO(resp.content)) as render_im:
                    render_im.load()
                    if mask_b64_png:
                        shown = _overlay_mask_on_render(render_im, base64.b64decode(mask_b64_png))
                    else:
                        shown = _flatten_to_rgb(render_im)
                    enc = encode_image_for_transport(
                        shown, fmt="jpeg", max_dim=1024, max_bytes=DEFAULT_IMAGE_MAX_BYTES
                    )
                return _image_result(meta, enc)
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/inpaint", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "manage_waivers":
            action = str(args.get("action") or "").strip().lower()
            if action not in {"add", "list", "remove"}:
                raise ValueError("action must be one of: add, list, remove")
            scope = args.get("scope")
            if scope is not None and str(scope).strip().lower() not in {"critic", "lint"}:
                raise ValueError("scope must be 'critic' or 'lint'")
            if action == "list":
                params = {"scope": str(scope).strip().lower()} if scope else None
                _, data, is_err = await self._request_json(
                    client, "GET", f"/api/projects/{slug}/waivers", params=params
                )
                return _text_result(data, is_error=is_err)
            if action == "remove":
                waiver_id = str(args.get("waiver_id") or "").strip()
                if not waiver_id:
                    raise ValueError("waiver_id is required for remove")
                waiver_id = _validate_identifier(waiver_id, name="waiver_id")
                _, data, is_err = await self._request_json(
                    client, "DELETE", f"/api/projects/{slug}/waivers/{waiver_id}"
                )
                return _text_result(data, is_error=is_err)
            code = str(args.get("code") or "").strip()
            reason = str(args.get("reason") or "").strip()
            if not scope or not code or not reason:
                raise ValueError("scope, code, and a non-empty reason are required for add")
            body = {"scope": str(scope).strip().lower(), "code": code, "reason": reason}
            for key in ("page_number", "slot_id", "match"):
                if args.get(key) is not None:
                    body[key] = args[key]
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/waivers", json_body=body
            )
            return _text_result(data, is_error=is_err)

        if name == "switch_take":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            render_id = str(args.get("render_id") or "").strip()
            if not render_id:
                raise ValueError("render_id is required")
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

        if name == "match_scene_tones":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            if "page_number" in payload:
                payload["page_number"] = _clamp_int(
                    payload["page_number"], default=1, lo=1, hi=128, name="page_number"
                )
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/tone-match", json_body=payload
            )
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
            payload = {
                "use_vlm": bool(args.get("use_vlm", True)),
                "async_mode": bool(args.get("async_mode", False)),
            }
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/pages/{page_num}/critic", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "critic_report" in data:
                data = _compact_critic_payload(data)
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
            fmt, max_bytes = _image_budget_args(args)
            image_block = _image_block_arg(args)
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
                    enc = encode_image_for_transport(im, fmt=fmt, max_dim=max_dim, max_bytes=max_bytes)
            except UnidentifiedImageError as exc:
                raise ValueError(f"File {rel_path!r} is not a supported image") from exc
            meta = {
                "ok": True,
                "slug": slug,
                "rel_path": rel_path,
                "original_size": [orig_w, orig_h],
            }
            if image_block != "image":
                meta["image_block"] = image_block
            return _image_result(
                meta,
                enc,
                image_block=image_block,
                resource_uri=f"panelpress://projects/{slug}/{rel_path}",
            )

        if name == "inspect_page_panels":
            raw_page = args.get("page_number")
            if isinstance(raw_page, bool) or not isinstance(raw_page, int) or raw_page < 1:
                raise ValueError("page_number must be an integer >= 1 (1-based)")
            max_dim = _clamp_int(args.get("max_dim"), default=1024, lo=256, hi=2048, name="max_dim")
            fmt, max_bytes = _image_budget_args(args)
            image_block = _image_block_arg(args)
            include_composite = bool(args.get("include_composite", False))

            _, proj_data, proj_err = await self._request_json(client, "GET", f"/api/projects/{slug}")
            if proj_err:
                return _text_result(proj_data, is_error=True)
            project = proj_data.get("project") if isinstance(proj_data, dict) else None
            pages = (project or {}).get("pages") or []
            page = next((p for p in pages if p.get("page_number") == raw_page), None)
            if page is None:
                available = sorted(p.get("page_number") for p in pages if p.get("page_number"))
                raise ValueError(f"Page {raw_page} not found in project {slug!r} (pages: {available})")

            # Slot order follows the page template; any slot the template doesn't list goes last.
            slots = page.get("slots") or {}
            template_ids = list((KOMA_TEMPLATES.get(page.get("template_id")) or {}).get("slot_ids") or [])
            ordered_ids = [sid for sid in template_ids if sid in slots]
            ordered_ids += sorted(sid for sid in slots if sid not in ordered_ids)

            entries: list[dict[str, Any]] = []
            for sid in ordered_ids:
                slot = slots[sid]
                active_id = slot.get("active_render_id")
                renders = slot.get("renders") or []
                take = next((r for r in renders if r.get("render_id") == active_id), None)
                if take is None and renders:
                    take = renders[-1]
                entries.append(
                    {
                        "slot_id": sid,
                        "kind": "slot",
                        "rel_path": (take or {}).get("image_path") or None,
                        "take_id": (take or {}).get("render_id"),
                    }
                )
            composite_path = page.get("composite_path")
            if include_composite and composite_path:
                entries.append(
                    {"slot_id": None, "kind": "composite", "rel_path": composite_path, "take_id": None}
                )
            if not entries:
                raise ValueError(f"Page {raw_page} has no slots to display")

            tile_inputs: list[tuple[str, Image.Image | None]] = []
            tiles_meta: list[dict[str, Any]] = []
            for idx, entry in enumerate(entries):
                label = "composite" if entry["kind"] == "composite" else str(entry["slot_id"])
                if entry["take_id"]:
                    label += f" {str(entry['take_id']).removeprefix('ren_')[:6]}"
                tile_img: Image.Image | None = None
                error: str | None = None
                rel = entry["rel_path"]
                if rel:
                    try:
                        rel = _validate_rel_path(str(rel))
                        tresp = await client.get(f"/api/projects/{slug}/files/{rel}", headers=AGENT_HEADERS)
                        if tresp.status_code >= 400:
                            error = f"HTTP {tresp.status_code}"
                        else:
                            tile_img = Image.open(io.BytesIO(tresp.content))
                            tile_img.load()
                    except (ValueError, UnidentifiedImageError, OSError) as exc:
                        tile_img = None
                        error = str(exc)[:200]
                tile_inputs.append((label, tile_img))
                tile_meta: dict[str, Any] = {
                    "tile_index": idx,
                    "slot_id": entry["slot_id"],
                    "kind": entry["kind"],
                    "rel_path": rel or None,
                    "take_id": entry["take_id"],
                }
                if tile_img is None:
                    tile_meta["placeholder"] = "no take"
                    if error:
                        tile_meta["error"] = error
                tiles_meta.append(tile_meta)

            sheet, cols, rows = build_contact_sheet(tile_inputs, max_dim=max_dim)
            enc = encode_image_for_transport(sheet, fmt=fmt, max_dim=max_dim, max_bytes=max_bytes)
            meta = {
                "ok": True,
                "slug": slug,
                "page_number": raw_page,
                "template_id": page.get("template_id"),
                "grid": {"columns": cols, "rows": rows},
                "tiles": tiles_meta,
                "hint": "Call inspect_image with a tile's rel_path to see that panel in detail.",
            }
            if image_block != "image":
                meta["image_block"] = image_block
            return _image_result(
                meta,
                enc,
                image_block=image_block,
                resource_uri=f"panelpress://projects/{slug}/pages/{raw_page}/contact-sheet",
            )

        if name == "ask_vlm_about_image":
            question = str(args.get("question") or "").strip()
            if not question:
                raise ValueError("question is required")
            if len(question) > MAX_VLM_QUESTION_CHARS:
                raise ValueError(f"question must be at most {MAX_VLM_QUESTION_CHARS} characters")
            payload = {"question": question, "async_mode": bool(args.get("async_mode", False))}
            raw_rel = args.get("rel_path")
            has_rel = raw_rel is not None and str(raw_rel).strip() != ""
            if has_rel:
                payload["rel_path"] = _validate_rel_path(str(raw_rel))
            if args.get("page_number") is not None or args.get("slot_id") is not None:
                raw_page = args.get("page_number")
                if isinstance(raw_page, bool) or not isinstance(raw_page, int) or raw_page < 1:
                    raise ValueError("page_number must be an integer >= 1 (1-based)")
                slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
                payload["page_number"] = raw_page
                payload["slot_id"] = slot_id
            if has_rel == ("slot_id" in payload):
                raise ValueError("Provide exactly one of rel_path or (page_number + slot_id)")
            crop = args.get("crop_box")
            if crop is not None:
                if (
                    not isinstance(crop, list)
                    or len(crop) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in crop)
                ):
                    raise ValueError("crop_box must be [x0, y0, x1, y1] (4 numbers, normalized 0..1)")
                payload["crop_box"] = [float(v) for v in crop]
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/vlm/ask", json_body=payload
            )
            return _text_result(data, is_error=is_err)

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

        if name == "compose_lyria_score":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/audio/generate-score", json_body=payload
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

        if name == "export_episode_reel":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/export/episode-reel", json_body=payload
            )
            return _text_result(data, is_error=is_err)

        if name == "run_slot_shootout":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            payload["async_mode"] = False
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/shootout", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "promote_shootout_winner":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
            payload = {k: v for k, v in args.items() if k not in {"slug", "slot_id"} and v is not None}
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/slots/{slot_id}/shootout/promote", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "script_to_storyboard":
            payload = {k: v for k, v in args.items() if k != "slug" and v is not None}
            if not payload.get("scenes") and not str(payload.get("script_text") or "").strip():
                raise ValueError("scenes or script_text is required")
            _, data, is_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/storyboard", json_body=payload
            )
            if not is_err and isinstance(data, dict) and "project" in data:
                data = {k: v for k, v in data.items() if k != "project"}
            return _text_result(data, is_error=is_err)

        if name == "apply_slot_expression_preset":
            slot_id = _validate_identifier(args.get("slot_id"), name="slot_id")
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
            _, diag_data, d_err = await self._request_json(
                client, "GET", f"/api/projects/{slug}/diagnostics"
            )
            if not d_err and isinstance(diag_data, dict):
                return _text_result(diag_data)
            return _text_result(diag_data, is_error=True)

        if name == "auto_polish_issue":
            payload: dict[str, Any] = {
                "use_vlm": bool(args.get("use_vlm", False)),
                "save_snapshot": bool(args.get("save_snapshot", True)),
                "heal_ocr_baked_text": bool(args.get("heal_ocr_baked_text", False)),
                "override_locked": bool(args.get("override_locked", False)),
            }
            if args.get("page_numbers") is not None:
                raw_pages = args["page_numbers"]
                if not isinstance(raw_pages, list):
                    raise ValueError("page_numbers must be an array of integers")
                payload["page_numbers"] = [int(p) for p in raw_pages]
            if args.get("ocr_heal_engine_id"):
                payload["ocr_heal_engine_id"] = str(args["ocr_heal_engine_id"])
            _, p_data, p_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/auto-polish", json_body=payload
            )
            if not p_err and isinstance(p_data, dict):
                return _text_result(_strip_project_blob(p_data))
            return _text_result(p_data, is_error=True)

        if name == "export_all_issue_formats":
            payload = {
                "include_covers": bool(args.get("include_covers", True)),
                "include_audio_drama": bool(args.get("include_audio_drama", False)),
                "include_motion_comic": bool(args.get("include_motion_comic", False)),
                "motion_aspect_ratio": str(args.get("motion_aspect_ratio") or "landscape"),
                "include_title_card": bool(args.get("include_title_card", True)),
                "include_music": bool(args.get("include_music", True)),
            }
            if args.get("page_numbers") is not None:
                raw_pages = args["page_numbers"]
                if not isinstance(raw_pages, list):
                    raise ValueError("page_numbers must be an array of integers")
                payload["page_numbers"] = [int(p) for p in raw_pages]
            if args.get("music_theme"):
                payload["music_theme"] = str(args["music_theme"])
            if args.get("dynamic_page_scores") is not None:
                payload["dynamic_page_scores"] = bool(args["dynamic_page_scores"])
            if args.get("tts_engine_id"):
                payload["tts_engine_id"] = str(args["tts_engine_id"])
            _, e_data, e_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/export/all", json_body=payload
            )
            if not e_err and isinstance(e_data, dict):
                return _text_result(e_data)
            return _text_result(e_data, is_error=True)

        if name == "audit_dialogue_slop":
            _, s_data, s_err = await self._request_json(
                client, "GET", f"/api/projects/{slug}/writers-room/slop-audit"
            )
            return _text_result(s_data, is_error=s_err)

        if name == "plan_story_spine":
            payload: dict[str, Any] = {
                k: v for k, v in args.items() if k != "slug" and v is not None
            }
            _, sp_data, sp_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/writers-room/spine", json_body=payload
            )
            if not sp_err and isinstance(sp_data, dict):
                return _text_result(_strip_project_blob(sp_data))
            return _text_result(sp_data, is_error=sp_err)

        if name == "audit_story_coherence":
            use_llm = bool(args.get("use_llm", False))
            if not use_llm:
                _, c_data, c_err = await self._request_json(
                    client, "GET", f"/api/projects/{slug}/writers-room/story-audit"
                )
                return _text_result(c_data, is_error=c_err)
            payload = {
                "use_llm": True,
                "save": False,
            }
            if args.get("engine_id"):
                payload["engine_id"] = str(args["engine_id"])
            if args.get("model"):
                payload["model"] = str(args["model"])
            if args.get("fast_local") is not None:
                payload["fast_local"] = bool(args["fast_local"])
            _, c_data, c_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/writers-room/story-audit", json_body=payload
            )
            return _text_result(c_data, is_error=c_err)

        if name == "rewrite_dialogue_writers_room":
            payload: dict[str, Any] = {
                k: v for k, v in args.items() if k != "slug" and v is not None
            }
            _, r_data, r_err = await self._request_json(
                client, "POST", f"/api/projects/{slug}/writers-room/rewrite", json_body=payload
            )
            if not r_err and isinstance(r_data, dict):
                return _text_result(_strip_project_blob(r_data))
            return _text_result(r_data, is_error=r_err)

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
        if uri == "panelpress://catalog/audio":
            _, data, is_err = await self._request_json(client, "GET", "/api/audio/catalog")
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
                                "3. Upsert Cast Bible entries (with Voice Fingerprints) and render QA-verified turnaround sheets first.\n"
                                "4. Call plan_story_spine to lock concrete stakes, clear villain motive, setup/payoff, and page-to-page causal bridges.\n"
                                "5. Populate layouts via update_page_slots (clear 6-12 word conversational exchanges, explicit scene bridges, 25-35% silent panels, dynamic SFX).\n"
                                "6. Run audit_story_coherence(use_llm=true) + audit_dialogue_slop; if score < 80 or confusions exist, call rewrite_dialogue_writers_room(pipeline_mode='full_4pass', run_cold_reader=true).\n"
                                "7. Run lint_script -> render_page -> composite_page -> run_page_critic -> inspect_image on every page.\n"
                                "8. Export 300 DPI PDF, auto_cast_voices, and export_audio_drama."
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
                                f"Call get_project_diagnostics(slug='{slug}'), lint_script(slug='{slug}', auto_clean=true), "
                                f"audit_dialogue_slop(slug='{slug}'), and audit_story_coherence(slug='{slug}', use_llm=true). "
                                "If story coherence < 80 or Cold-Reader reports confusions/sample-line parroting, run "
                                f"rewrite_dialogue_writers_room(slug='{slug}', pipeline_mode='full_4pass', run_cold_reader=true). "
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
