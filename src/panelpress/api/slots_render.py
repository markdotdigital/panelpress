from __future__ import annotations

import threading
import time
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from panelpress.adapters.tiiny import TiinyBusyError
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
from panelpress.json_utils import sanitize_for_json
from panelpress.models import InpaintRequest, RenderRequest, SlotQaRequest
from panelpress.project_store import (
    AmbiguousSlotError,
    ProjectNotFoundError,
    SlotNotFoundError,
    validate_slug,
)
from panelpress.qa_service import QaImageValidationError, autofix_slot_from_qa, run_slot_qa
from panelpress.render_service import (
    EmptySlotPromptError,
    EngineUnavailableError,
    MaskValidationError,
    RenderCancelledError,
    RenderService,
    SlotLockedError,
    UnknownEngineError,
    is_video_model_name,
)

router = APIRouter(prefix="/api", tags=["render"])


def get_render_service(request: Request) -> RenderService:
    svc = getattr(request.app.state, "render_service", None)
    if isinstance(svc, RenderService):
        return svc
    svc = RenderService(
        config_manager=request.app.state.config_manager,
        project_store=request.app.state.project_store,
        sse_bus=request.app.state.sse_bus,
        engine_registry=request.app.state.engine_registry,
    )
    request.app.state.render_service = svc
    return svc


def _approval_required_response(exc: ApprovalRequiredError) -> JSONResponse:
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


def _get_render_jobs(request: Request) -> tuple[threading.Lock, dict[str, dict[str, Any]]]:
    lock = getattr(request.app.state, "render_jobs_lock", None)
    jobs = getattr(request.app.state, "render_jobs", None)
    if lock is None or jobs is None:
        lock = threading.Lock()
        jobs = {}
        request.app.state.render_jobs_lock = lock
        request.app.state.render_jobs = jobs
    return lock, jobs


@router.get("/jobs/{job_id}")
def get_render_job_status(job_id: str, request: Request) -> dict[str, Any]:
    lock, jobs = _get_render_jobs(request)
    with lock:
        rec = jobs.get(job_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Render job {job_id!r} not found",
            )
        payload = {k: v for k, v in rec.items() if k != "_started_mono"}
        if payload.get("status") == "running" and "_started_mono" in rec:
            payload["elapsed_s"] = round(time.monotonic() - float(rec["_started_mono"]), 2)
    return {"ok": True, **sanitize_for_json(payload)}


@router.post("/projects/{slug}/slots/{slot_id}/render")
def render_slot_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: RenderRequest = Body(default_factory=RenderRequest),
) -> Any:
    try:
        clean_slug = validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        if not resolved_req.async_mode:
            return svc.render_slot(clean_slug, slot_id, resolved_req)

        # Synchronous preflight validation & Protected Node check before queuing async work.
        project = svc.project_store.get_project(clean_slug)
        page, slot = svc.project_store.resolve_slot(
            project, slot_id, page_number=resolved_req.page_number
        )
        if (slot.locked or slot.approval_state == "approved") and not resolved_req.override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to re-render."
            )
        engine, adapter = svc._resolve_engine(resolved_req.engine_id, slot, project)
        explicit_model = resolved_req.model or slot.model
        extra_img_model = (
            str((engine.extra or {}).get("default_image_model") or "").strip() or None
            if engine.role == "both"
            else None
        )
        chosen_model = explicit_model or extra_img_model or engine.default_model
        if engine.adapter == "tiiny_ai" and chosen_model and not svc._is_tiiny_image_model_name(chosen_model):
            chosen_model = None
        if is_video_model_name(chosen_model):
            raise ValueError(
                f"Video model {chosen_model!r} is rejected for still panel rendering"
            )
        if (
            engine.adapter != "blueprint"
            and resolved_req.require_prompt
            and not any(str(c or "").strip() for c in slot.chunks)
        ):
            raise EmptySlotPromptError(
                f"Slot {slot.slot_id!r} on page {page.page_number} has empty prompt chunks; "
                "write panel prompt chunks before rendering."
            )
        job_id = resolved_req.job_id or f"rjob_{uuid4().hex[:10]}"
        svc._check_protected_node(
            engine=engine,
            adapter=adapter,
            model_name=chosen_model,
            panel_id=slot.panel_id,
            job_id=job_id,
            slug=clean_slug,
            slot_id=slot.slot_id,
            page_number=page.page_number,
        )

        lock, jobs = _get_render_jobs(request)
        started_mono = time.monotonic()
        with lock:
            if len(jobs) >= 200:
                completed_keys = [
                    k for k, v in jobs.items() if v.get("status") != "running"
                ]
                for stale_key in completed_keys[: max(1, len(jobs) - 180)]:
                    jobs.pop(stale_key, None)
            jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "slug": clean_slug,
                "slot_id": slot.slot_id,
                "panel_id": slot.panel_id,
                "page_number": page.page_number,
                "engine_id": engine.id,
                "elapsed_s": 0.0,
                "approval_needed": False,
                "result": None,
                "error": None,
                "_started_mono": started_mono,
            }

        sync_req = resolved_req.model_copy(
            update={"job_id": job_id, "async_mode": False, "page_number": page.page_number}
        )

        def _worker() -> None:
            try:
                res = svc.render_slot(clean_slug, slot.slot_id, sync_req)
                elapsed = round(time.monotonic() - started_mono, 2)
                with lock:
                    rec = jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "completed"
                        rec["elapsed_s"] = elapsed
                        rec["result"] = res
            except ApprovalRequiredError as exc:
                elapsed = round(time.monotonic() - started_mono, 2)
                with lock:
                    rec = jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "approval_needed"
                        rec["approval_needed"] = True
                        rec["elapsed_s"] = elapsed
                        rec["error"] = exc.reason
            except Exception as exc:
                elapsed = round(time.monotonic() - started_mono, 2)
                with lock:
                    rec = jobs.get(job_id)
                    if rec is not None:
                        rec["status"] = "failed"
                        rec["elapsed_s"] = elapsed
                        rec["error"] = str(exc)

        threading.Thread(
            target=_worker,
            name=f"panelpress-render-{job_id}",
            daemon=True,
        ).start()
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "slot_id": slot.slot_id,
                "page_number": page.page_number,
                "engine_id": engine.id,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )
    except ApprovalRequiredError as exc:
        return _approval_required_response(exc)
    except (MaskValidationError, EmptySlotPromptError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (
        SlotLockedError,
        HeadroomIneligibleError,
        TiinyBusyError,
        EngineUnavailableError,
        RenderCancelledError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (ProjectNotFoundError, SlotNotFoundError, UnknownEngineError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except (AmbiguousSlotError, ValueError, NotImplementedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Render engine failed: {exc}",
        ) from exc


@router.post("/projects/{slug}/slots/{slot_id}/inpaint")
def inpaint_slot_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: InpaintRequest = Body(default_factory=InpaintRequest),
) -> Any:
    try:
        validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        return svc.inpaint_slot(slug, slot_id, resolved_req)
    except ApprovalRequiredError as exc:
        return _approval_required_response(exc)
    except (MaskValidationError, EmptySlotPromptError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (
        SlotLockedError,
        HeadroomIneligibleError,
        TiinyBusyError,
        EngineUnavailableError,
        RenderCancelledError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (ProjectNotFoundError, SlotNotFoundError, UnknownEngineError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except (AmbiguousSlotError, ValueError, NotImplementedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Inpaint engine failed: {exc}",
        ) from exc


@router.post("/projects/{slug}/slots/{slot_id}/qa")
def qa_slot_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: SlotQaRequest = Body(default_factory=SlotQaRequest),
) -> Any:
    try:
        validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        return run_slot_qa(
            slug=slug,
            slot_id_or_panel_id=slot_id,
            req=resolved_req,
            config_manager=request.app.state.config_manager,
            project_store=request.app.state.project_store,
            engine_registry=request.app.state.engine_registry,
            render_service=svc,
        )
    except ApprovalRequiredError as exc:
        return _approval_required_response(exc)
    except (MaskValidationError, QaImageValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (
        SlotLockedError,
        HeadroomIneligibleError,
        TiinyBusyError,
        EngineUnavailableError,
        RenderCancelledError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (ProjectNotFoundError, SlotNotFoundError, UnknownEngineError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except (AmbiguousSlotError, ValueError, NotImplementedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"QA audit failed: {exc}",
        ) from exc


class SlotAutofixRequest(BaseModel):
    page_number: int | None = None
    engine_id: str | None = None
    override_locked: bool = False


def _handle_slot_autofix(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None,
    body: SlotAutofixRequest,
) -> Any:
    try:
        validate_slug(slug)
        eff_page = body.page_number if body.page_number is not None else page_number
        svc = get_render_service(request)
        return autofix_slot_from_qa(
            slug=slug,
            slot_id_or_panel_id=slot_id,
            page_number=eff_page,
            engine_id=body.engine_id,
            override_locked=body.override_locked,
            config_manager=request.app.state.config_manager,
            project_store=request.app.state.project_store,
            engine_registry=request.app.state.engine_registry,
            render_service=svc,
        )
    except ApprovalRequiredError as exc:
        return _approval_required_response(exc)
    except (MaskValidationError, QaImageValidationError, EmptySlotPromptError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (
        SlotLockedError,
        HeadroomIneligibleError,
        TiinyBusyError,
        EngineUnavailableError,
        RenderCancelledError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (ProjectNotFoundError, SlotNotFoundError, UnknownEngineError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except (AmbiguousSlotError, ValueError, NotImplementedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Auto-fix service failed: {exc}",
        ) from exc


@router.post("/projects/{slug}/slots/{slot_id}/autofix")
def autofix_slot_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: SlotAutofixRequest = Body(default_factory=SlotAutofixRequest),
) -> Any:
    return _handle_slot_autofix(slug, slot_id, request, page_number, body)


@router.post("/projects/{slug}/pages/{page_number}/slots/{slot_id}/autofix")
def autofix_page_slot_endpoint(
    slug: str,
    page_number: int,
    slot_id: str,
    request: Request,
    body: SlotAutofixRequest = Body(default_factory=SlotAutofixRequest),
) -> Any:
    return _handle_slot_autofix(slug, slot_id, request, page_number, body)
