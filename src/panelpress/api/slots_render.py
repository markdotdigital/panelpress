from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from panelpress.api.errors import CENTRALIZED_ALL_SUBCLASSES
from panelpress.api.responses import (
    ApprovalRequiredResponse,
    AsyncJobOrApprovalResponse,
    InpaintPreviewResponse,
    JobCancelResponse,
    JobStatusResponse,
    SlotAutofixResponse,
    SlotInpaintResponse,
    SlotQaResponse,
    SlotRenderResponse,
    SlotShootoutPromoteResponse,
    SlotShootoutResponse,
)
from panelpress.jobs import get_job_manager
from panelpress.models import InpaintRequest, RenderRequest, SlotQaRequest
from panelpress.project_store import resolve_safe_repo_path, validate_slug
from panelpress.qa_service import autofix_slot_from_qa, run_slot_qa
from panelpress.render_service import (
    EmptySlotPromptError,
    EngineUnavailableError,
    MaskValidationError,
    RenderService,
    SlotLockedError,
    is_video_model_name,
    prepare_inpaint_mask_image,
)
from panelpress.shootout_service import (
    SlotShootoutPromoteRequest,
    SlotShootoutRequest,
    promote_shootout_winner,
    run_slot_shootout,
)
from panelpress.style_presets import resolve_style_preset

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


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, response_model_by_alias=False)
def get_render_job_status(job_id: str, request: Request) -> dict[str, Any]:
    mgr = get_job_manager(request)
    payload = mgr.get_status(job_id)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Render job {job_id!r} not found",
        )
    return {"ok": True, **payload}


@router.delete("/jobs/{job_id}", response_model=JobCancelResponse)
def cancel_render_job(job_id: str, request: Request) -> dict[str, Any]:
    mgr = get_job_manager(request)
    res = mgr.cancel(
        job_id,
        engine_registry=request.app.state.engine_registry,
        config_manager=getattr(request.app.state, "config_manager", None),
    )
    if res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Render job {job_id!r} not found",
        )
    return res


@router.post(
    "/projects/{slug}/slots/{slot_id}/render",
    response_model=SlotRenderResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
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

        sync_req = resolved_req.model_copy(
            update={"job_id": job_id, "async_mode": False, "page_number": page.page_number}
        )
        mgr = get_job_manager(request)
        mgr.submit(
            job_id,
            meta={
                "kind": "render_slot",
                "slug": clean_slug,
                "slot_id": slot.slot_id,
                "panel_id": slot.panel_id,
                "page_number": page.page_number,
                "engine_id": engine.id,
                "_adapter_type": engine.adapter,
            },
            fn=lambda cancel_event: svc.render_slot(
                clean_slug, slot.slot_id, sync_req, cancel_event=cancel_event
            ),
            thread_name=f"panelpress-render-{job_id}",
        )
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
    except EngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Render engine failed: {exc}",
        ) from exc


@router.post(
    "/projects/{slug}/slots/{slot_id}/inpaint",
    response_model=SlotInpaintResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def inpaint_slot_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: InpaintRequest = Body(default_factory=InpaintRequest),
) -> Any:
    try:
        clean_slug = validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        if not resolved_req.async_mode:
            return svc.inpaint_slot(clean_slug, slot_id, resolved_req)

        # Synchronous Directive 5 preflight order BEFORE Protected Node or async queue.
        project = svc.project_store.get_project(clean_slug)
        page, slot = svc.project_store.resolve_slot(
            project, slot_id, page_number=resolved_req.page_number
        )
        if (slot.locked or slot.approval_state == "approved") and not resolved_req.override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to inpaint."
            )
        pdir = svc.project_store.project_dir(clean_slug)
        active_ren = next(
            (r for r in slot.renders if r.render_id == slot.active_render_id),
            slot.renders[-1] if slot.renders else None,
        )
        if active_ren is None:
            raise FileNotFoundError(
                f"Slot {slot.panel_id} has no rendered image to inpaint."
            )
        init_path = resolve_safe_repo_path(active_ren.image_path, pdir)
        if init_path is None:
            raise PermissionError("Active render image path escapes project root")
        if not init_path.is_file():
            raise FileNotFoundError(
                f"Active render image not found: {active_ren.image_path}"
            )
        try:
            with Image.open(init_path) as init_im:
                init_im.load()
                width = max(64, (init_im.width // 64) * 64)
                height = max(64, (init_im.height // 64) * 64)
        except (UnidentifiedImageError, OSError) as exc:
            raise MaskValidationError(
                f"Corrupt or unreadable active render image {active_ren.image_path}: {exc}"
            ) from exc

        pending_mask_im: Image.Image | None = None
        try:
            _, _, pending_mask_im = prepare_inpaint_mask_image(
                req=resolved_req,
                pdir=pdir,
                init_image_path=init_path,
                target_width=width,
                target_height=height,
            )
        finally:
            if pending_mask_im is not None:
                pending_mask_im.close()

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

        job_id = resolved_req.job_id or f"ijob_{uuid4().hex[:10]}"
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

        sync_req = resolved_req.model_copy(
            update={"job_id": job_id, "async_mode": False, "page_number": page.page_number}
        )
        mgr = get_job_manager(request)
        mgr.submit(
            job_id,
            meta={
                "kind": "inpaint_slot",
                "slug": clean_slug,
                "slot_id": slot.slot_id,
                "panel_id": slot.panel_id,
                "page_number": page.page_number,
                "engine_id": engine.id,
                "_adapter_type": engine.adapter,
            },
            fn=lambda cancel_event: svc.inpaint_slot(
                clean_slug, slot.slot_id, sync_req, cancel_event=cancel_event
            ),
            thread_name=f"panelpress-inpaint-{job_id}",
        )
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
    except EngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Inpaint engine failed: {exc}",
        ) from exc


@router.post(
    "/projects/{slug}/slots/{slot_id}/inpaint/preview",
    response_model=InpaintPreviewResponse,
    response_model_by_alias=False,
)
def inpaint_preview_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: InpaintRequest = Body(default_factory=InpaintRequest),
) -> Any:
    """Dry-run an inpaint request: build + Directive-5-validate the mask, render nothing.

    Never touches the Protected Node gate, engine resolution, GPU queues, or job manager.
    A mask that a real call would reject with 422 is reported as
    ``would_pass_directive5=false`` (HTTP 200) so callers can iterate on a region first.
    """
    try:
        clean_slug = validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        return svc.preview_inpaint_mask(clean_slug, slot_id, resolved_req)
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post(
    "/projects/{slug}/slots/{slot_id}/qa",
    response_model=SlotQaResponse,
    response_model_by_alias=False,
    responses={202: {"model": ApprovalRequiredResponse}},
)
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
    except EngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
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
    page_number: int | None = Field(default=None, ge=1)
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
    except EngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Auto-fix service failed: {exc}",
        ) from exc


@router.post(
    "/projects/{slug}/slots/{slot_id}/autofix",
    response_model=SlotAutofixResponse,
    response_model_by_alias=False,
    responses={202: {"model": ApprovalRequiredResponse}},
)
def autofix_slot_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: SlotAutofixRequest = Body(default_factory=SlotAutofixRequest),
) -> Any:
    return _handle_slot_autofix(slug, slot_id, request, page_number, body)


@router.post(
    "/projects/{slug}/pages/{page_number}/slots/{slot_id}/autofix",
    response_model=SlotAutofixResponse,
    response_model_by_alias=False,
    responses={202: {"model": ApprovalRequiredResponse}},
)
def autofix_page_slot_endpoint(
    slug: str,
    page_number: int,
    slot_id: str,
    request: Request,
    body: SlotAutofixRequest = Body(default_factory=SlotAutofixRequest),
) -> Any:
    return _handle_slot_autofix(slug, slot_id, request, page_number, body)


@router.post(
    "/projects/{slug}/slots/{slot_id}/shootout",
    response_model=SlotShootoutResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def slot_shootout_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: SlotShootoutRequest = Body(...),
) -> Any:
    try:
        clean_slug = validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        if not resolved_req.async_mode:
            return run_slot_shootout(
                slug=clean_slug,
                slot_id_or_panel_id=slot_id,
                req=resolved_req,
                render_service=svc,
            )

        # Preflight slot, lock, & candidate style validation before submitting background shootout job
        for cand in resolved_req.candidates:
            raw_sp = str(cand.style_preset or "").strip()
            if raw_sp and resolve_style_preset(raw_sp) is None:
                raise ValueError(f"Unknown style_preset {raw_sp!r} in shootout candidate")
        project = svc.project_store.get_project(clean_slug)
        page, slot = svc.project_store.resolve_slot(
            project, slot_id, page_number=resolved_req.page_number
        )
        if (slot.locked or slot.approval_state == "approved") and not resolved_req.override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to run A/B shootout."
            )
        initial_engine_id: str | None = None
        initial_adapter_type: str | None = None
        job_id = f"sjob_{uuid4().hex[:10]}"
        for cand_idx, cand in enumerate(resolved_req.candidates):
            cand_eng, cand_adapter = svc._resolve_engine(cand.engine_id, slot, project)
            cand_model = cand.model or slot.model or cand_eng.default_model
            if is_video_model_name(cand_model):
                raise ValueError(
                    f"Video model {cand_model!r} is rejected for still panel rendering"
                )
            if cand_idx == 0:
                initial_engine_id = cand_eng.id
                initial_adapter_type = cand_eng.adapter
            svc._check_protected_node(
                engine=cand_eng,
                adapter=cand_adapter,
                model_name=cand_model,
                panel_id=slot.panel_id,
                job_id=job_id,
                slug=clean_slug,
                slot_id=slot.slot_id,
                page_number=page.page_number,
            )
        mgr = get_job_manager(request)
        sync_req = resolved_req.model_copy(
            update={"async_mode": False, "page_number": page.page_number}
        )

        def _run_shootout(cancel_event: Any) -> dict[str, Any]:
            def _on_prog(prog: dict[str, Any]) -> None:
                mgr.update_progress(
                    job_id,
                    progress_pct=prog.get("progress_pct"),
                    stage=prog.get("stage"),
                    detail=prog.get("detail"),
                    extra={
                        "candidates_done": prog.get("candidates_done", 0),
                        "candidates_total": prog.get("candidates_total", len(sync_req.candidates)),
                    },
                )

            def _on_eng_start(eng_id: str, adp_type: str) -> None:
                mgr.set_active_engine(job_id, engine_id=eng_id, adapter_type=adp_type)

            return run_slot_shootout(
                slug=clean_slug,
                slot_id_or_panel_id=slot.slot_id,
                req=sync_req,
                render_service=svc,
                cancel_event=cancel_event,
                progress_cb=_on_prog,
                job_id=job_id,
                on_engine_start=_on_eng_start,
            )

        mgr.submit(
            job_id,
            meta={
                "kind": "ab_shootout",
                "slug": clean_slug,
                "slot_id": slot.slot_id,
                "panel_id": slot.panel_id,
                "page_number": page.page_number,
                "engine_id": initial_engine_id,
                "_adapter_type": initial_adapter_type,
                "stage": "queued",
                "detail": f"Queued {len(sync_req.candidates)}-candidate A/B shootout",
            },
            fn=_run_shootout,
            thread_name=f"panelpress-shootout-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "slot_id": slot.slot_id,
                "page_number": page.page_number,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )
    except EngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"A/B shootout failed: {exc}",
        ) from exc


@router.post(
    "/projects/{slug}/slots/{slot_id}/shootout/promote",
    response_model=SlotShootoutPromoteResponse,
    response_model_by_alias=False,
)
def promote_slot_shootout_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: SlotShootoutPromoteRequest = Body(...),
) -> Any:
    try:
        clean_slug = validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        return promote_shootout_winner(
            slug=clean_slug,
            slot_id_or_panel_id=slot_id,
            req=resolved_req,
            render_service=svc,
        )
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
