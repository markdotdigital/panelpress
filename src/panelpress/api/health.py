"""Health and capability discovery endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from panelpress import SCHEMA_VERSION, __version__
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
