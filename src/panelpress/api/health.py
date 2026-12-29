"""Health and capability discovery endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import FileResponse

from panelpress import SCHEMA_VERSION, __version__
from panelpress.adapters.cloud_image import resolve_engine_secret_status
from panelpress.api.responses import (
    FontsListResponse,
    HealthResponse,
    TelemetryClearResponse,
    TelemetryRecentResponse,
)
from panelpress.charsheet_kit import QWEN_21_CHARSHEET_MODEL
from panelpress.compositor.fonts import (
    DEFAULT_DIALOGUE_FONT,
    DEFAULT_SFX_FONT,
    DEFAULT_TITLE_FONT,
    list_bundled_fonts,
    resolve_catalog_font_file,
)
from panelpress.project_store import validate_slug
from panelpress.telemetry import clear_project_studio_events, read_recent_studio_events
from panelpress.templates_meta import TEMPLATE_ALIASES, serialize_koma_templates_metadata

router = APIRouter(tags=["health"])


@router.get("/api/health", response_model=HealthResponse)
def get_health(
    request: Request,
    probe: bool = Query(default=False),
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    cfg = config_manager.load()

    if probe:
        registry.probe_all(cfg.engines)

    engines_payload: list[dict[str, Any]] = []
    for eng in cfg.engines:
        pr = registry.cached_probe(eng)
        approval = registry.get_approval_state(eng)
        sec_env, sec_cfg = resolve_engine_secret_status(eng)
        requires_approval = bool(
            eng.guard_policy and eng.guard_policy.require_human_approval
        )
        engines_payload.append(
            {
                "id": eng.id,
                "name": eng.name,
                "role": eng.role,
                "adapter": eng.adapter,
                "enabled": eng.enabled,
                "status": pr.status,
                "online": pr.online,
                "active_model": pr.active_model,
                "secret_env": sec_env,
                "secret_configured": sec_cfg,
                "requires_human_approval": requires_approval,
                "approval": approval.model_dump(mode="json") if approval else None,
                "active_render": registry.get_active_render(eng.id),
            }
        )

    dot_status = registry.compute_dot_status(cfg.engines, probe_live=False)

    return {
        "ok": True,
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "dot_status": dot_status,
        "engines": engines_payload,
        "koma_templates": serialize_koma_templates_metadata(),
        "template_aliases": dict(TEMPLATE_ALIASES),
        "capabilities": {
            "qwen_charsheet_model": QWEN_21_CHARSHEET_MODEL,
            "script_lint": True,
            "page_critic": True,
            "style_presets": True,
            "audio_drama_dsp": True,
            "motion_comic_video": True,
            "npu_ocr_qa": True,
            "ocr_auto_heal": True,
            "ab_shootout_lab": True,
            "subtitle_sidecars": True,
            "voice_clone_ref_upload": True,
            "script_to_storyboard": True,
            "adaptive_music_score": True,
            "episode_reel_stitcher": True,
            "saliency_balloon_placement": True,
            "storyboard_wizard": True,
            "series_clone": True,
            "open_model_diffusers_worker": True,
            "open_diffusers_quantization": True,
            "issue_diagnostics_cockpit": True,
            "connected_balloons": True,
            "curved_sfx": True,
            "issue_auto_polish": True,
            "export_all_issue_formats": True,
            "spread_reader_rtl": True,
        },
    }


@router.get("/api/telemetry/recent", response_model=TelemetryRecentResponse)
def get_recent_telemetry(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    slug: str | None = Query(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    clean_slug: str | None = None
    if slug is not None and slug.strip():
        try:
            clean_slug = validate_slug(slug)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
    events = read_recent_studio_events(store.projects_dir, limit=limit, slug=clean_slug)
    return {"ok": True, "events": events, "count": len(events)}


@router.delete("/api/telemetry/recent", response_model=TelemetryClearResponse)
def clear_recent_telemetry(
    request: Request,
    slug: str = Query(...),
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    removed = clear_project_studio_events(store.projects_dir, clean_slug)
    return {"ok": True, "slug": clean_slug, "removed": removed}


@router.get("/api/fonts", response_model=FontsListResponse)
def get_fonts() -> dict[str, Any]:
    return {
        "ok": True,
        "fonts": list_bundled_fonts(),
        "defaults": {
            "dialogue_font": DEFAULT_DIALOGUE_FONT,
            "sfx_font": DEFAULT_SFX_FONT,
            "title_font": DEFAULT_TITLE_FONT,
        },
    }


@router.get("/api/fonts/{filename}", response_model=None)
def serve_font_file(filename: str) -> FileResponse:
    font_path = resolve_catalog_font_file(filename)
    if font_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Font file {filename!r} not found",
        )
    return FileResponse(
        path=font_path,
        media_type="font/ttf",
        headers={"Cache-Control": "public, max-age=604800"},
    )
