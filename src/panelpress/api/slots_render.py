from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from panelpress.adapters.tiiny import TiinyBusyError
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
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


@router.post("/projects/{slug}/slots/{slot_id}/render")
def render_slot_endpoint(
    slug: str,
    slot_id: str,
    request: Request,
    page_number: int | None = Query(default=None, ge=1),
    body: RenderRequest = Body(default_factory=RenderRequest),
) -> Any:
    try:
        validate_slug(slug)
        resolved_req = body
        if resolved_req.page_number is None and page_number is not None:
            resolved_req = resolved_req.model_copy(update={"page_number": page_number})
        svc = get_render_service(request)
        return svc.render_slot(slug, slot_id, resolved_req)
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
