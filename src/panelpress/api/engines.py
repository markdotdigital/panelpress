"""Engine registry CRUD, probe, wedged reset, and human-only Protected Node approval endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from panelpress.adapters.cloud_image import (
    resolve_effective_max_refs,
    resolve_engine_secret_status,
)
from panelpress.approval_gate import (
    AgentBoundaryError,
    ApprovalRequiredError,
    HeadroomIneligibleError,
)
from panelpress.config import ConfigWriteError, slugify_engine_id
from panelpress.json_utils import sanitize_for_json, validation_error_detail
from panelpress.model_manager import (
    download_engine_model,
    get_active_downloads,
    list_engine_models,
    load_engine_model,
    unload_engine_model,
)
from panelpress.model_registry import get_model_registry, recommend_models
from panelpress.models import (
    ApprovalRequest,
    EngineConfig,
    EngineCreateRequest,
    EngineModelDownloadRequest,
    EngineModelLoadRequest,
    EngineModelUnloadRequest,
    EnginePatchRequest,
)
from panelpress.onboarding import (
    OnboardingApplyRequest,
    apply_onboarding_plan,
    probe_onboarding_environment,
)

router = APIRouter(tags=["engines"])


def _engine_approval_required_response(exc: ApprovalRequiredError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "ok": False,
            "status": "approval_needed",
            "approval_needed": True,
            "engine_id": exc.engine_id,
            "panel_id": exc.panel_id,
            "job_id": exc.job_id,
            "scope": exc.scope,
            "error": exc.reason,
            "headroom": exc.headroom.model_dump(mode="json") if exc.headroom else None,
            "approval": exc.approval.model_dump(mode="json") if exc.approval else None,
        },
    )


@router.get("/api/engines")
def list_engines(request: Request) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    cfg = config_manager.load()

    items: list[dict[str, Any]] = []
    reg = get_model_registry()
    for eng in cfg.engines:
        pr = registry.cached_probe(eng)
        approval = registry.get_approval_state(eng)
        sec_env, sec_cfg = resolve_engine_secret_status(eng)
        if eng.adapter in {"fal_ai", "gemini_image", "openai_image", "runpod_serverless"}:
            max_refs: int | None = resolve_effective_max_refs(
                eng.default_model, adapter=eng.adapter
            )
        else:
            spec = (
                reg.resolve(eng.default_model, adapter=eng.adapter)
                if eng.default_model
                else None
            )
            max_refs = int(spec.max_refs) if (spec is not None and spec.max_refs > 0) else None
        entry = eng.model_dump(mode="json")
        entry["last_probe"] = pr.model_dump(mode="json")
        entry["approval"] = approval.model_dump(mode="json") if approval else None
        entry["active_render"] = registry.get_active_render(eng.id)
        entry["secret_env"] = sec_env
        entry["secret_configured"] = sec_cfg
        entry["max_refs"] = max_refs
        entry["requires_human_approval"] = bool(
            eng.guard_policy and eng.guard_policy.require_human_approval
        )
        items.append(entry)
    return {"ok": True, "engines": items}


@router.post("/api/engines", status_code=status.HTTP_201_CREATED)
def create_engine(request: Request, body: EngineCreateRequest) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    cfg = config_manager.load()

    engine_id = body.id.strip() if body.id else slugify_engine_id(body.name)
    if any(e.id == engine_id for e in cfg.engines):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Engine with id {engine_id!r} already exists",
        )

    payload = body.model_dump()
    payload["id"] = engine_id
    try:
        engine = EngineConfig.model_validate(payload)
        updated_cfg = config_manager.upsert_engine(engine)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except ConfigWriteError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    saved = next(e for e in updated_cfg.engines if e.id == engine.id)
    return {"ok": True, "engine": saved.model_dump(mode="json")}


@router.patch("/api/engines/{engine_id}")
def patch_engine(
    request: Request,
    engine_id: str,
    body: EnginePatchRequest,
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    try:
        updated_cfg = config_manager.patch_engine(
            engine_id, body.model_dump(exclude_unset=True)
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except ConfigWriteError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    saved = next(e for e in updated_cfg.engines if e.id == engine_id)
    return {"ok": True, "engine": saved.model_dump(mode="json")}


@router.delete("/api/engines/{engine_id}")
def delete_engine(request: Request, engine_id: str) -> dict[str, Any]:
    if engine_id == "blueprint-local":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete built-in 'blueprint-local' fallback engine; disable it via PATCH instead",
        )

    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    try:
        config_manager.delete_engine(engine_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ConfigWriteError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    registry.approval_gate.revoke_approval(
        engine_id, reason="Engine deleted", registry=registry
    )
    registry.remove_cached_probe(engine_id)
    return {"ok": True, "deleted_id": engine_id}


@router.post("/api/engines/{engine_id}/probe")
def probe_engine(request: Request, engine_id: str) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus

    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )

    probe_result = registry.probe(eng)
    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": eng.id,
            "status": probe_result.status,
            "summary": probe_result.error or f"{eng.name} ({probe_result.status})",
        },
    )
    return {"ok": True, "probe": probe_result.model_dump(mode="json")}


@router.post("/api/engines/{engine_id}/reset-wedged")
def reset_engine_wedged(request: Request, engine_id: str) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus

    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )

    registry.clear_wedged(eng.id)
    probe_result = registry.probe(eng)
    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": eng.id,
            "status": probe_result.status,
            "summary": f"{eng.name} wedged state cleared ({probe_result.status})",
        },
    )
    return {
        "ok": True,
        "engine_id": eng.id,
        "wedged": bool(probe_result.wedged),
        "probe": probe_result.model_dump(mode="json"),
    }


def _run_pod_lifecycle(adapter: Any, eng: EngineConfig, action: str) -> dict[str, Any] | None:
    """Invoke optional RunPod Pod start/stop lifecycle hooks without failing approval mutations."""
    pod_id = str((eng.extra or {}).get("runpod_pod_id") or "").strip()
    if not pod_id or adapter is None:
        return None
    fn_name = "bring_up_pod" if action == "up" else "bring_down_pod"
    fn = getattr(adapter, fn_name, None)
    if fn is None:
        return None
    try:
        res = fn(eng)
        return dict(res) if isinstance(res, dict) else {"action": fn_name, "pod_id": pod_id}
    except Exception as exc:
        return {"mode": "runpod_pod", "action": f"{fn_name}_error", "pod_id": pod_id, "error": str(exc)}


@router.post("/api/engines/{engine_id}/approval")
def manage_engine_approval(
    request: Request,
    engine_id: str,
    source: str | None = Query(default=None),
    from_tool: bool = Query(default=False),
    human_confirmed: bool = Query(default=True),
    body: ApprovalRequest = Body(default_factory=ApprovalRequest),
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus
    gate = registry.approval_gate

    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )

    try:
        gate.check_agent_boundary(
            body_source=body.source,
            query_source=source,
            body_granted_by=body.granted_by,
            body_from_tool=body.from_tool,
            query_from_tool=from_tool,
            body_human_confirmed=body.human_confirmed,
            query_human_confirmed=human_confirmed,
            header_showrunner_tool=request.headers.get("x-showrunner-tool"),
            header_agent_caller=request.headers.get("x-agent-caller"),
            header_tool_caller=request.headers.get("x-tool-caller"),
        )
    except AgentBoundaryError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    adapter = registry.get_image_adapter(eng.adapter)
    lifecycle: dict[str, Any] | None = None

    if body.action == "revoke":
        app_state = gate.revoke_approval(
            eng.id,
            reason=body.reason or "Revoked by user",
            registry=registry,
        )
        lifecycle = _run_pod_lifecycle(adapter, eng, "down")
        cached = registry.cached_probe(eng)
        new_status = (
            "wedged"
            if cached.wedged
            else ("approval_needed" if cached.online else cached.status)
        )
        eval_res = (
            gate.evaluate_node_eligibility(
                eng,
                probe_result=cached if cached.status != "unknown" else None,
                wedged_state=registry.get_wedged_state(eng.id),
                force_refresh=True,
            )
            if eng.guard_policy is not None
            else None
        )
        if cached.status != "unknown":
            cached.status = new_status  # type: ignore[assignment]
            cached.headroom = eval_res
    else:
        extend_flag = (
            True
            if body.action == "extend"
            else (bool(body.extend) if body.extend is not None else body.scope == "window")
        )
        try:
            app_state = gate.grant_approval(
                eng,
                scope=body.scope,
                duration_minutes=body.duration_minutes,
                panel_id=body.panel_id,
                job_id=body.job_id,
                granted_by=body.granted_by,
                extend=extend_flag,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc

        cached = registry.cached_probe(eng)
        lifecycle = _run_pod_lifecycle(adapter, eng, "up")
        if (eng.extra or {}).get("runpod_pod_id") and adapter is not None and hasattr(adapter, "bring_down_pod"):
            gate.schedule_expiry_callback(
                eng.id,
                app_state.expires_at,
                lambda e=eng, a=adapter: a.bring_down_pod(e),
            )
        if cached.status == "unknown":
            probe_res = registry.probe(eng)
            new_status = probe_res.status
            eval_res = probe_res.headroom
        else:
            eval_res = (
                gate.evaluate_node_eligibility(
                    eng,
                    probe_result=cached,
                    wedged_state=registry.get_wedged_state(eng.id),
                    force_refresh=True,
                )
                if eng.guard_policy is not None
                else None
            )
            if eval_res is not None:
                new_status = (
                    "wedged"
                    if eval_res.wedged
                    else (
                        "offline"
                        if not cached.online
                        else ("degraded" if not eval_res.eligible else "online")
                    )
                )
                cached.status = new_status  # type: ignore[assignment]
                cached.headroom = eval_res
            else:
                new_status = cached.status

    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": eng.id,
            "status": new_status,
            "summary": f"{eng.name} approval {body.action} ({new_status})",
        },
    )
    out_payload: dict[str, Any] = {
        "ok": True,
        "engine_id": eng.id,
        "approval": app_state.model_dump(mode="json"),
        "headroom": eval_res.model_dump(mode="json") if eval_res else None,
    }
    if lifecycle is not None:
        out_payload["lifecycle"] = lifecycle
    return out_payload


@router.delete("/api/engines/{engine_id}/approval")
def revoke_engine_approval(
    request: Request,
    engine_id: str,
    reason: str = Query(default="Revoked by user"),
    source: str | None = Query(default=None),
    from_tool: bool = Query(default=False),
    human_confirmed: bool = Query(default=True),
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus
    gate = registry.approval_gate

    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )

    try:
        gate.check_agent_boundary(
            query_source=source,
            query_from_tool=from_tool,
            query_human_confirmed=human_confirmed,
            header_showrunner_tool=request.headers.get("x-showrunner-tool"),
            header_agent_caller=request.headers.get("x-agent-caller"),
            header_tool_caller=request.headers.get("x-tool-caller"),
        )
    except AgentBoundaryError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    app_state = gate.revoke_approval(eng.id, reason=reason, registry=registry)
    adapter = registry.get_image_adapter(eng.adapter)
    lifecycle = _run_pod_lifecycle(adapter, eng, "down")
    cached = registry.cached_probe(eng)
    eval_res = (
        gate.evaluate_node_eligibility(
            eng,
            probe_result=cached if cached.status != "unknown" else None,
            wedged_state=registry.get_wedged_state(eng.id),
            force_refresh=True,
        )
        if eng.guard_policy is not None
        else None
    )
    if eval_res is not None:
        new_status = (
            "wedged"
            if eval_res.wedged
            else (
                "offline"
                if not cached.online
                else (
                    "degraded"
                    if not eval_res.eligible
                    else (
                        "approval_needed"
                        if eng.guard_policy and eng.guard_policy.require_human_approval
                        else "online"
                    )
                )
            )
        )
    else:
        new_status = (
            "wedged"
            if cached.wedged
            else ("approval_needed" if cached.online else cached.status)
        )
    if cached.status != "unknown":
        cached.status = new_status  # type: ignore[assignment]
        cached.headroom = eval_res

    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": eng.id,
            "status": new_status,
            "summary": f"{eng.name} approval revoked ({reason})",
        },
    )
    out_payload: dict[str, Any] = {
        "ok": True,
        "engine_id": eng.id,
        "approval": app_state.model_dump(mode="json"),
    }
    if lifecycle is not None:
        out_payload["lifecycle"] = lifecycle
    return out_payload


@router.get("/api/models/registry")
def get_models_registry(
    request: Request,
    asset_kind: str | None = Query(default=None),
    family: str | None = Query(default=None),
    project_slug: str | None = Query(default=None),
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    cfg = config_manager.load()
    studio_overrides = getattr(cfg, "model_registry_overrides", None)
    project_dir = None
    if project_slug:
        project_store = getattr(request.app.state, "project_store", None)
        if project_store is not None:
            try:
                project_dir = project_store.project_dir(project_slug)
            except Exception:
                project_dir = None
    reg = get_model_registry(project_dir=project_dir, studio_overrides=studio_overrides)
    specs = reg.specs
    if asset_kind:
        ak_low = asset_kind.strip().lower()
        specs = [s for s in specs if s.asset_kind.lower() == ak_low]
    if family:
        fam_low = family.strip().lower()
        specs = [s for s in specs if s.family.lower() == fam_low]
    return sanitize_for_json(
        {
            "ok": True,
            "count": len(specs),
            "models": [s.model_dump(mode="json") for s in specs],
        }
    )


@router.get("/api/models/recommend")
def recommend_models_endpoint(
    request: Request,
    genre: str | None = Query(default=None),
    vram_gb: float | None = Query(default=None, ge=0.0),
    runtime: str | None = Query(default=None),
    engine_id: str | None = Query(default=None),
    requires_refs: int = Query(default=0, ge=0),
    requires_inpaint: bool = Query(default=False),
    asset_kind: str = Query(default="checkpoint"),
    include_uninstalled: bool = Query(default=True),
    limit: int = Query(default=25, ge=1, le=200),
    project_slug: str | None = Query(default=None),
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    cfg = config_manager.load()
    studio_overrides = getattr(cfg, "model_registry_overrides", None)

    project_dir = None
    if project_slug:
        project_store = getattr(request.app.state, "project_store", None)
        if project_store is not None:
            try:
                project_dir = project_store.project_dir(project_slug)
            except Exception:
                project_dir = None

    eff_runtime = runtime
    eff_vram = vram_gb
    installed_models: list[str] | None = None
    if engine_id:
        eng = config_manager.get_engine(engine_id)
        if eng is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown engine: {engine_id}",
            )
        if eff_runtime is None:
            eff_runtime = eng.adapter
        probe_res = registry.cached_probe(eng)
        if eff_vram is None and probe_res is not None:
            if probe_res.headroom and probe_res.headroom.memory_available_gb is not None:
                eff_vram = float(probe_res.headroom.memory_available_gb)
            elif isinstance(probe_res.details, dict):
                raw_vram = probe_res.details.get("vram_total_gb") or probe_res.details.get("vram_free_gb")
                if isinstance(raw_vram, (int, float)):
                    eff_vram = float(raw_vram)
        listed = list_engine_models(
            eng,
            registry=registry,
            include_catalog=False,
            include_video=False,
        )
        installed_models = [
            str(m.get("file"))
            for m in listed.get("models") or []
            if isinstance(m, dict) and m.get("installed") and m.get("file")
        ]

    recs = recommend_models(
        genre=genre,
        vram_gb=eff_vram,
        runtime=eff_runtime,
        requires_refs=requires_refs,
        requires_inpaint=requires_inpaint,
        installed_models=installed_models,
        asset_kind=asset_kind,
        include_uninstalled=include_uninstalled,
        limit=limit,
        project_dir=project_dir,
        studio_overrides=studio_overrides,
    )
    return sanitize_for_json(
        {
            "ok": True,
            "genre": genre,
            "vram_gb": eff_vram,
            "runtime": eff_runtime,
            "engine_id": engine_id,
            "recommendations": [r.model_dump(mode="json") for r in recs],
        }
    )


@router.get("/api/engines/{engine_id}/models")
def get_engine_models(
    request: Request,
    engine_id: str,
    include_catalog: bool = Query(default=True),
    include_video: bool = Query(default=False),
    refresh_catalog: bool = Query(default=False),
    genre: str | None = Query(default=None),
    vram_gb: float | None = Query(default=None, ge=0.0),
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )
    eff_vram = vram_gb
    if eff_vram is None:
        probe_res = registry.cached_probe(eng)
        if probe_res is not None:
            if probe_res.headroom and probe_res.headroom.memory_available_gb is not None:
                eff_vram = float(probe_res.headroom.memory_available_gb)
            elif isinstance(probe_res.details, dict):
                raw_vram = probe_res.details.get("vram_total_gb") or probe_res.details.get("vram_free_gb")
                if isinstance(raw_vram, (int, float)):
                    eff_vram = float(raw_vram)
    return list_engine_models(
        eng,
        registry=registry,
        include_catalog=include_catalog,
        include_video=include_video,
        refresh_catalog=refresh_catalog,
        genre=genre,
        vram_gb=eff_vram,
    )


@router.get("/api/engines/{engine_id}/models/downloads")
def get_engine_model_downloads(request: Request, engine_id: str) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )
    return {"ok": True, "engine_id": eng.id, "downloads": get_active_downloads(eng.id)}


@router.post("/api/engines/{engine_id}/models/load")
def load_engine_model_endpoint(
    request: Request,
    engine_id: str,
    body: EngineModelLoadRequest,
) -> Any:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus
    project_store = getattr(request.app.state, "project_store", None)
    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )
    try:
        return load_engine_model(
            eng,
            body,
            config_manager=config_manager,
            registry=registry,
            sse_bus=sse_bus,
            project_store=project_store,
        )
    except ApprovalRequiredError as exc:
        return _engine_approval_required_response(exc)
    except HeadroomIneligibleError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ConfigWriteError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/api/engines/{engine_id}/models/unload")
def unload_engine_model_endpoint(
    request: Request,
    engine_id: str,
    body: EngineModelUnloadRequest | None = Body(default=None),
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus
    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )
    req = body or EngineModelUnloadRequest()
    try:
        return unload_engine_model(
            eng,
            req,
            config_manager=config_manager,
            registry=registry,
            sse_bus=sse_bus,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ConfigWriteError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/api/engines/{engine_id}/models/download")
def download_engine_model_endpoint(
    request: Request,
    engine_id: str,
    body: EngineModelDownloadRequest,
) -> Any:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus
    eng = config_manager.get_engine(engine_id)
    if eng is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown engine: {engine_id}",
        )
    try:
        return download_engine_model(
            eng,
            body,
            config_manager=config_manager,
            registry=registry,
            sse_bus=sse_bus,
        )
    except ApprovalRequiredError as exc:
        return _engine_approval_required_response(exc)
    except HeadroomIneligibleError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ConfigWriteError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Model download failed: {exc}",
        ) from exc


@router.get("/api/onboarding/probe")
def onboarding_probe_endpoint(request: Request) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    return sanitize_for_json(probe_onboarding_environment(config_manager))


@router.post("/api/onboarding/apply")
def onboarding_apply_endpoint(
    request: Request,
    body: OnboardingApplyRequest,
) -> dict[str, Any]:
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    project_store = getattr(request.app.state, "project_store", None)
    sse_bus = request.app.state.sse_bus
    try:
        result = apply_onboarding_plan(
            body,
            config_manager=config_manager,
            engine_registry=registry,
            project_store=project_store,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ConfigWriteError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    for eid, pr in (result.get("probes") or {}).items():
        sse_bus.publish_all(
            "engine.status",
            {
                "engine_id": eid,
                "status": pr.get("status", "unknown"),
                "summary": pr.get("error") or f"{eid} ({pr.get('status', 'unknown')})",
            },
        )
    return sanitize_for_json(result)
