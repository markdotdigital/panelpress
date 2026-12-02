"""Health and capability discovery endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status

from panelpress import SCHEMA_VERSION, __version__
from panelpress.project_store import validate_slug
from panelpress.telemetry import clear_project_studio_events, read_recent_studio_events
from panelpress.templates_meta import TEMPLATE_ALIASES, serialize_koma_templates_metadata

router = APIRouter(tags=["health"])


@router.get("/api/health")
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
    }


@router.get("/api/telemetry/recent")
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


@router.delete("/api/telemetry/recent")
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
