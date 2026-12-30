"""Longform Chapter Engine API routes: chapter runner, location bible, outline, and continuity."""

from __future__ import annotations

import re
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from panelpress.api.errors import CENTRALIZED_ALL_SUBCLASSES, CENTRALIZED_VALUE_EXCEPTIONS
from panelpress.api.responses import (
    AsyncJobOrApprovalResponse,
    ChapterJobResponse,
    ChapterOutlinePutResponse,
    ChapterOutlineResponse,
    ChapterStartResponse,
    ChapterStatusResponse,
    ContinuityPutResponse,
    ContinuityResponse,
    LocationDeleteResponse,
    LocationSheetResponse,
    LocationsListResponse,
    LocationUpsertResponse,
)
from panelpress.chapter_runner import ChapterProductionManager
from panelpress.jobs import get_job_manager
from panelpress.models import ChapterSceneBeat, ContinuityState, LocationProfile
from panelpress.project_store import validate_slug
from panelpress.render_service import EngineUnavailableError, RenderService

router = APIRouter(prefix="/api/projects/{slug}", tags=["chapters"])


def get_chapter_manager(request: Request) -> ChapterProductionManager:
    mgr = getattr(request.app.state, "chapter_manager", None)
    if isinstance(mgr, ChapterProductionManager):
        return mgr
    render_svc = getattr(request.app.state, "render_service", None)
    if not isinstance(render_svc, RenderService):
        render_svc = RenderService(
            config_manager=request.app.state.config_manager,
            project_store=request.app.state.project_store,
            sse_bus=request.app.state.sse_bus,
            engine_registry=request.app.state.engine_registry,
        )
        request.app.state.render_service = render_svc
    mgr = ChapterProductionManager(
        config_manager=request.app.state.config_manager,
        project_store=request.app.state.project_store,
        sse_bus=request.app.state.sse_bus,
        engine_registry=request.app.state.engine_registry,
        render_service=render_svc,
    )
    request.app.state.chapter_manager = mgr
    return mgr


def get_render_service(request: Request) -> RenderService:
    mgr = get_chapter_manager(request)
    return mgr.render_service


class ChapterStartBody(BaseModel):
    routing_mode: Literal["hybrid", "project_default"] = "hybrid"
    engine_id: str | None = None
    cast_sheet_model: str | None = None
    greenlight_checkpoint: bool = False
    pipeline_mode: Literal["overlapped", "sequential"] = "overlapped"
    auto_clean_script: bool = True
    strict_lint: bool = False
    audit_existing_cast_sheets: bool | None = None
    run_writers_room: bool = False
    writers_room_engine_id: str | None = None
    run_qa: bool = True
    max_autofix_per_slot: int = Field(default=1, ge=0, le=2)
    run_audio: bool = True
    export_pdf: bool = True
    force_rerender: bool = False
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)


class LocationUpsertBody(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1)
    visual_description: str = ""
    lighting_mood: str = ""
    ambient_mood: str | None = None
    art_style: str = ""
    notes: str = ""


class LocationSheetBody(BaseModel):
    engine_id: str | None = None
    model: str | None = None
    seed: int | None = None
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=640, ge=256, le=2048)
    async_mode: bool = False
    job_id: str | None = None


class ChapterOutlinePutBody(BaseModel):
    scenes: list[ChapterSceneBeat] = Field(default_factory=list)


class ContinuityPutBody(BaseModel):
    current_time_of_day: str | None = None
    weather: str | None = None
    active_location_id: str | None = None
    character_states: dict[str, str] | None = None
    plot_facts: list[str] | None = None
    last_updated_page: int | None = Field(default=None, ge=1)


@router.get("/chapter/status", response_model=ChapterStatusResponse)
def chapter_status(slug: str, request: Request) -> dict[str, Any]:
    try:
        clean_slug = validate_slug(slug)
        mgr = get_chapter_manager(request)
        job = mgr.get_status(clean_slug)
        return {
            "ok": True,
            "slug": clean_slug,
            "job": job.model_dump(mode="json") if job is not None else None,
        }
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/chapter/start", response_model=ChapterStartResponse)
def chapter_start(
    slug: str,
    request: Request,
    body: ChapterStartBody = Body(default_factory=ChapterStartBody),
) -> dict[str, Any]:
    try:
        clean_slug = validate_slug(slug)
        mgr = get_chapter_manager(request)
        job = mgr.start(
            clean_slug,
            routing_mode=body.routing_mode,
            engine_id=body.engine_id,
            cast_sheet_model=body.cast_sheet_model,
            greenlight_checkpoint=body.greenlight_checkpoint,
            pipeline_mode=body.pipeline_mode,
            auto_clean_script=body.auto_clean_script,
            strict_lint=body.strict_lint,
            audit_existing_cast_sheets=body.audit_existing_cast_sheets,
            run_writers_room=body.run_writers_room,
            writers_room_engine_id=body.writers_room_engine_id,
            run_qa=body.run_qa,
            max_autofix_per_slot=body.max_autofix_per_slot,
            run_audio=body.run_audio,
            export_pdf=body.export_pdf,
            force_rerender=body.force_rerender,
            page_start=body.page_start,
            page_end=body.page_end,
        )
        lint_report = mgr.get_lint_report(job.job_id)
        return {
            "ok": True,
            "slug": clean_slug,
            "job": job.model_dump(mode="json"),
            "lint_report": lint_report.model_dump(mode="json") if lint_report is not None else None,
        }
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/chapter/pause", response_model=ChapterJobResponse)
def chapter_pause(slug: str, request: Request) -> dict[str, Any]:
    try:
        clean_slug = validate_slug(slug)
        mgr = get_chapter_manager(request)
        job = mgr.pause(clean_slug)
        return {"ok": True, "slug": clean_slug, "job": job.model_dump(mode="json")}
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/chapter/resume", response_model=ChapterJobResponse)
def chapter_resume(slug: str, request: Request) -> dict[str, Any]:
    try:
        clean_slug = validate_slug(slug)
        mgr = get_chapter_manager(request)
        job = mgr.resume(clean_slug)
        return {"ok": True, "slug": clean_slug, "job": job.model_dump(mode="json")}
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/chapter/greenlight", response_model=ChapterJobResponse)
def chapter_greenlight(slug: str, request: Request) -> dict[str, Any]:
    try:
        clean_slug = validate_slug(slug)
        mgr = get_chapter_manager(request)
        job = mgr.approve_greenlight(clean_slug)
        return {"ok": True, "slug": clean_slug, "job": job.model_dump(mode="json")}
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/chapter/cancel", response_model=ChapterJobResponse)
def chapter_cancel(slug: str, request: Request) -> dict[str, Any]:
    try:
        clean_slug = validate_slug(slug)
        mgr = get_chapter_manager(request)
        job = mgr.cancel(clean_slug)
        return {"ok": True, "slug": clean_slug, "job": job.model_dump(mode="json")}
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/locations", response_model=LocationsListResponse)
def list_locations(slug: str, request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "ok": True,
        "slug": clean_slug,
        "locations": {k: v.model_dump(mode="json") for k, v in project.locations.items()},
    }


@router.post("/locations", response_model=LocationUpsertResponse, response_model_by_alias=False)
def upsert_location(
    slug: str,
    request: Request,
    body: LocationUpsertBody,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    raw_id = body.id or re.sub(r"[^a-zA-Z0-9_-]+", "_", body.name.strip().lower()).strip("_-")
    if not raw_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Valid location id required")

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)

        existing = project.locations.get(raw_id)
        loc = LocationProfile(
            id=raw_id,
            name=body.name.strip(),
            visual_description=body.visual_description.strip(),
            lighting_mood=body.lighting_mood.strip(),
            ambient_mood=(
                body.ambient_mood
                if body.ambient_mood is not None
                else (existing.ambient_mood if existing else "")
            ).strip(),
            art_style=body.art_style.strip(),
            sheet_paths=list(existing.sheet_paths) if existing else [],
            notes=body.notes.strip(),
        )

        project.locations[raw_id] = loc
        saved = store.save_project(project)
        return {
            "ok": True,
            "slug": clean_slug,
            "location": loc.model_dump(mode="json"),
            "project": saved.model_dump(mode="json"),
        }


@router.delete(
    "/locations/{location_id}",
    response_model=LocationDeleteResponse,
    response_model_by_alias=False,
)
def delete_location(slug: str, location_id: str, request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        if location_id not in project.locations:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Location {location_id!r} not found",
            )
        del project.locations[location_id]
        for pg in project.pages:
            for sl in pg.slots.values():
                if sl.location_id == location_id:
                    sl.location_id = None
        saved = store.save_project(project)
        return {
            "ok": True,
            "slug": clean_slug,
            "deleted_location_id": location_id,
            "project": saved.model_dump(mode="json"),
        }


@router.post(
    "/locations/{location_id}/sheet",
    response_model=LocationSheetResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def generate_location_sheet_endpoint(
    slug: str,
    location_id: str,
    request: Request,
    body: LocationSheetBody = Body(default_factory=LocationSheetBody),
) -> Any:
    try:
        clean_slug = validate_slug(slug)
        svc = get_render_service(request)
        if not body.async_mode:
            return svc.render_location_sheet(
                clean_slug,
                location_id,
                engine_id=body.engine_id,
                model=body.model,
                seed=body.seed,
                width=body.width,
                height=body.height,
                job_id=body.job_id,
            )

        spec = svc.prepare_location_sheet_spec(
            clean_slug,
            location_id,
            engine_id=body.engine_id,
            model=body.model,
            seed=body.seed,
            width=body.width,
            height=body.height,
        )
        job_id = body.job_id or f"ljob_{uuid4().hex[:10]}"
        svc._check_protected_node(
            engine=spec["engine"],
            adapter=spec["adapter"],
            model_name=spec["model"],
            panel_id=spec["panel_id"],
            job_id=job_id,
            slug=spec["clean_slug"],
            slot_id="s1",
            page_number=1,
        )
        mgr = get_job_manager(request)
        mgr.submit(
            job_id,
            meta={
                "kind": "render_location_sheet",
                "slug": spec["clean_slug"],
                "slot_id": "s1",
                "panel_id": spec["panel_id"],
                "page_number": 1,
                "location_id": spec["clean_lid"],
                "engine_id": spec["engine_id"],
                "_adapter_type": spec["engine"].adapter,
            },
            fn=lambda cancel_event: svc.render_location_sheet(
                spec["clean_slug"],
                spec["clean_lid"],
                engine_id=spec["engine_id"],
                model=spec["model"],
                seed=spec["seed"],
                width=body.width,
                height=body.height,
                job_id=job_id,
                cancel_event=cancel_event,
            ),
            thread_name=f"panelpress-loc-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": spec["clean_slug"],
                "location_id": spec["clean_lid"],
                "engine_id": spec["engine_id"],
                "poll_url": f"/api/jobs/{job_id}",
            },
        )
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Location sheet render failed: {exc}",
        ) from exc


@router.get("/chapter/outline", response_model=ChapterOutlineResponse)
def get_chapter_outline(slug: str, request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "ok": True,
        "slug": clean_slug,
        "chapter_outline": [s.model_dump(mode="json") for s in project.chapter_outline],
    }


@router.put(
    "/chapter/outline",
    response_model=ChapterOutlinePutResponse,
    response_model_by_alias=False,
)
def put_chapter_outline(
    slug: str,
    request: Request,
    body: ChapterOutlinePutBody,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        project.chapter_outline = list(body.scenes)
        saved = store.save_project(project)
        return {
            "ok": True,
            "slug": clean_slug,
            "chapter_outline": [s.model_dump(mode="json") for s in saved.chapter_outline],
            "project": saved.model_dump(mode="json"),
        }


@router.get("/chapter/continuity", response_model=ContinuityResponse)
def get_chapter_continuity(slug: str, request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "ok": True,
        "slug": clean_slug,
        "continuity": project.continuity.model_dump(mode="json"),
    }


@router.put(
    "/chapter/continuity",
    response_model=ContinuityPutResponse,
    response_model_by_alias=False,
)
def put_chapter_continuity(
    slug: str,
    request: Request,
    body: ContinuityPutBody,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        cur = project.continuity.model_dump(mode="python")
        if body.current_time_of_day is not None:
            cur["current_time_of_day"] = body.current_time_of_day.strip()
        if body.weather is not None:
            cur["weather"] = body.weather.strip()
        if body.active_location_id is not None:
            cur["active_location_id"] = body.active_location_id.strip() or None
        if body.character_states is not None:
            cur["character_states"] = dict(body.character_states)
        if body.plot_facts is not None:
            cur["plot_facts"] = list(body.plot_facts)
        if body.last_updated_page is not None:
            cur["last_updated_page"] = body.last_updated_page
        project.continuity = ContinuityState.model_validate(cur)
        saved = store.save_project(project)
        return {
            "ok": True,
            "slug": clean_slug,
            "continuity": saved.continuity.model_dump(mode="json"),
            "project": saved.model_dump(mode="json"),
        }
