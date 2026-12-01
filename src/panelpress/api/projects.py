"""Project, page, slot lock, SSE stream, file serving, and Director Chat endpoints."""

from __future__ import annotations

import asyncio
import mimetypes
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import ValidationError

from panelpress.adapters.tiiny import TiinyBusyError
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
from panelpress.json_utils import validation_error_detail
from panelpress.models import (
    ActionPlan,
    ActionPlanApproveRequest,
    ActionPlanRejectRequest,
    ChatTurn,
    DirectorChatRequest,
    PageCreateRequest,
    PagePatchRequest,
    ProjectCreateRequest,
    ProjectPatchRequest,
    ShowrunnerTurnRequest,
    SlotLockRequest,
)
from panelpress.project_store import (
    ActionPlanNotFoundError,
    ActionPlanStateError,
    AmbiguousSlotError,
    ProjectExistsError,
    ProjectNotFoundError,
    SlotNotFoundError,
    resolve_safe_repo_path,
    validate_slug,
)
from panelpress.qa_service import QaImageValidationError
from panelpress.render_service import (
    EngineUnavailableError,
    MaskValidationError,
    RenderCancelledError,
    RenderService,
    SlotLockedError,
    UnknownEngineError,
)
from panelpress.showrunner import (
    EmptyPromptError,
    approve_plan,
    reject_plan,
    run_showrunner_turn,
)

router = APIRouter(tags=["projects"])


def _get_render_service(request: Request) -> RenderService:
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


@router.get("/api/projects")
def list_projects(request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    return {"ok": True, "projects": store.list_projects()}


@router.post("/api/projects", status_code=status.HTTP_201_CREATED)
def create_project(request: Request, body: ProjectCreateRequest) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.create_project(
            slug=body.slug,
            title=body.title,
            subtitle=body.subtitle,
            issue_badge=body.issue_badge,
            synopsis=body.synopsis,
            autonomy_level=body.autonomy_level,
            default_image_engine_id=body.default_image_engine_id,
            default_writer_engine_id=body.default_writer_engine_id,
            initial_template=body.initial_template,
            page_count=body.page_count,
            include_covers=body.include_covers,
        )
    except ProjectExistsError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {"ok": True, "project": project.model_dump(mode="json")}


@router.get("/api/projects/{slug}")
def get_project(request: Request, slug: str) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"ok": True, "project": project.model_dump(mode="json")}


@router.patch("/api/projects/{slug}")
def patch_project(
    request: Request,
    slug: str,
    body: ProjectPatchRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.patch_project(slug, body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"ok": True, "project": project.model_dump(mode="json")}


@router.post("/api/projects/{slug}/pages/{n}", status_code=status.HTTP_201_CREATED)
def add_or_clone_page(
    request: Request,
    slug: str,
    n: int,
    body: PageCreateRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or PageCreateRequest()
    target_insert = req.insert_at if req.insert_at is not None else (n if n >= 1 else None)
    try:
        if req.clone_from_page is not None:
            page, project = store.clone_page(
                slug,
                req.clone_from_page,
                insert_at=target_insert,
                scene_header=req.scene_header or None,
            )
        else:
            page, project = store.add_page(
                slug,
                template_id=req.template_id,
                scene_header=req.scene_header,
                insert_at=target_insert,
                cover_meta=req.cover_meta,
            )
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "page": page.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.patch("/api/projects/{slug}/pages/{n}")
def patch_page(
    request: Request,
    slug: str,
    n: int,
    body: PagePatchRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        page, project = store.patch_page(slug, n, body)
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SlotNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "page": page.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.delete("/api/projects/{slug}/pages/{n}")
def delete_page(request: Request, slug: str, n: int) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.delete_page(slug, n)
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "deleted_page": n,
        "project": project.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/slots/{slot_id}/lock")
def toggle_slot_lock(
    request: Request,
    slug: str,
    slot_id: str,
    page_number: int | None = Query(default=None, ge=1),
    body: SlotLockRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or SlotLockRequest()
    resolved_page = req.page_number if req.page_number is not None else page_number
    try:
        page, slot, _project = store.toggle_slot_lock(
            slug,
            slot_id,
            page_number=resolved_page,
            locked=req.locked,
            approval_state=req.approval_state,
        )
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SlotNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AmbiguousSlotError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "page_number": page.page_number,
        "slot": slot.model_dump(mode="json"),
    }


@router.get("/api/projects/{slug}/stream")
async def stream_project_events(
    request: Request,
    slug: str,
    last_event_id: int | None = Query(default=None),
) -> StreamingResponse:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus

    try:
        clean_slug = validate_slug(slug)
        store.get_project(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    raw_header_id = request.headers.get("last-event-id")
    parsed_last_id: int | None = last_event_id
    if raw_header_id is not None and raw_header_id.strip() != "":
        try:
            parsed_last_id = int(raw_header_id.strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid Last-Event-ID header",
            ) from exc

    replay, queue, unsubscribe = sse_bus.subscribe(
        clean_slug, last_event_id=parsed_last_id
    )

    async def event_generator():
        try:
            for ev in replay:
                yield ev.format_sse()
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield ev.format_sse()
                except TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            unsubscribe()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/api/projects/{slug}/files/{rel_path:path}")
def serve_project_file(request: Request, slug: str, rel_path: str) -> FileResponse:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        store.get_project(clean_slug)
        pdir = store.project_dir(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    resolved = resolve_safe_repo_path(rel_path, pdir)
    if resolved is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Path escapes project root",
        )
    if not resolved.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")

    media_type, _ = mimetypes.guess_type(str(resolved))
    return FileResponse(
        path=resolved,
        media_type=media_type or "application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/api/projects/{slug}/director/chat")
def director_chat(
    request: Request,
    slug: str,
    body: DirectorChatRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry

    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    user_text = (body.prompt or "").strip()
    if not user_text and body.messages:
        for msg in reversed(body.messages):
            if msg.get("role") == "user" and str(msg.get("content", "")).strip():
                user_text = str(msg["content"]).strip()
                break
    if not user_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Either 'prompt' or a non-empty user message in 'messages' is required",
        )

    cfg = config_manager.load()
    target_engine_id = body.engine_id or project.default_writer_engine_id
    selected_engine = None
    if target_engine_id:
        selected_engine = next(
            (
                e
                for e in cfg.engines
                if e.id == target_engine_id and e.enabled and e.role in {"writer", "both"}
            ),
            None,
        )
    if selected_engine is None:
        selected_engine = next(
            (e for e in cfg.engines if e.enabled and e.role in {"writer", "both"}),
            None,
        )

    mode = "offline_fallback"
    model_name = body.model or (selected_engine.default_model if selected_engine else None) or "offline-preview"
    reasoning: str | None = None
    assistant_content = (
        f"[Director Chat Wave 1 Workbench] Received note for '{project.title}' "
        f"(Autonomy L{body.autonomy_level or project.autonomy_level}): {user_text}. "
        "No writer engine is connected; configure a Writer Brain in Engines to enable live responses."
    )

    if selected_engine is not None:
        writer_adapter = registry.get_writer_adapter(selected_engine.adapter)
        if writer_adapter is not None:
            if body.messages:
                chat_messages = list(body.messages)
                prompt_text = (body.prompt or "").strip()
                if prompt_text:
                    last_msg = chat_messages[-1]
                    if not (
                        last_msg.get("role") == "user"
                        and str(last_msg.get("content", "")).strip() == prompt_text
                    ):
                        chat_messages.append({"role": "user", "content": prompt_text})
            else:
                chat_messages = [{"role": "user", "content": user_text}]
            try:
                reply = writer_adapter.chat(
                    selected_engine,
                    chat_messages,
                    model=body.model,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                )
                assistant_content = str(reply.get("content") or assistant_content)
                reasoning = reply.get("reasoning")
                model_name = str(reply.get("model") or model_name)
                mode = str(reply.get("mode") or selected_engine.adapter)
            except Exception as exc:
                mode = "offline_fallback"
                assistant_content = (
                    f"[Writer fallback — {selected_engine.name} unavailable: {exc}] "
                    f"Recorded prompt for '{project.title}': {user_text}"
                )

    autonomy = body.autonomy_level or project.autonomy_level
    plan_preview = ActionPlan(
        plan_id=f"plan_{uuid4().hex[:8]}",
        summary=f"Slice 3 Preview (non-mutating): inspect page {body.active_page_number or 1} / slot {body.active_slot_id or 'auto'}",
        autonomy_level=autonomy,
        actions=[],
        requires_approval=True,
        approval_reasons=["Wave 1 Director Chat is non-mutating; Slice 3 Showrunner executes plans."],
        status="proposed",
    )

    user_turn = ChatTurn(role="user", content=user_text)
    assistant_turn = ChatTurn(
        role="assistant",
        content=assistant_content,
        model=model_name,
        engine_id=selected_engine.id if selected_engine else None,
        mode=mode,
        reasoning=reasoning,
        plan_id=plan_preview.plan_id,
    )

    with store.get_lock(project.slug):
        fresh = store.get_project(project.slug)
        if body.autonomy_level is not None:
            fresh.autonomy_level = body.autonomy_level
        fresh.chat_history = (fresh.chat_history + [user_turn, assistant_turn])[-60:]
        saved = store.save_project(fresh)

    return {
        "ok": True,
        "turn": assistant_turn.model_dump(mode="json"),
        "mode": mode,
        "model": model_name,
        "content": assistant_content,
        "reasoning": reasoning,
        "plan_preview": plan_preview.model_dump(mode="json"),
        "project": saved.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/showrunner/turn")
def showrunner_turn_endpoint(
    request: Request,
    slug: str,
    body: ShowrunnerTurnRequest,
) -> Any:
    try:
        return run_showrunner_turn(
            slug=slug,
            req=body,
            config_manager=request.app.state.config_manager,
            project_store=request.app.state.project_store,
            sse_bus=request.app.state.sse_bus,
            engine_registry=request.app.state.engine_registry,
            render_service=_get_render_service(request),
        )
    except EmptyPromptError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (MaskValidationError, QaImageValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Showrunner turn failed: {exc}",
        ) from exc


@router.get("/api/projects/{slug}/plans")
def list_action_plans_endpoint(request: Request, slug: str) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        plans = store.list_action_plans(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return {
        "ok": True,
        "plans": [p.model_dump(mode="json") for p in plans],
    }


@router.post("/api/projects/{slug}/plans/{plan_id}/approve")
def approve_action_plan_endpoint(
    request: Request,
    slug: str,
    plan_id: str,
    body: ActionPlanApproveRequest | None = Body(default=None),
) -> Any:
    req = body or ActionPlanApproveRequest()
    try:
        return approve_plan(
            slug=slug,
            plan_id=plan_id,
            req=req,
            config_manager=request.app.state.config_manager,
            project_store=request.app.state.project_store,
            sse_bus=request.app.state.sse_bus,
            engine_registry=request.app.state.engine_registry,
            render_service=_get_render_service(request),
        )
    except ApprovalRequiredError as exc:
        return _approval_required_response(exc)
    except (MaskValidationError, QaImageValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except (
        ActionPlanStateError,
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
    except (
        ProjectNotFoundError,
        ActionPlanNotFoundError,
        SlotNotFoundError,
        UnknownEngineError,
        FileNotFoundError,
    ) as exc:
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
            detail=f"ActionPlan execution failed: {exc}",
        ) from exc


@router.post("/api/projects/{slug}/plans/{plan_id}/reject")
def reject_action_plan_endpoint(
    request: Request,
    slug: str,
    plan_id: str,
    body: ActionPlanRejectRequest | None = Body(default=None),
) -> Any:
    req = body or ActionPlanRejectRequest()
    try:
        return reject_plan(
            slug=slug,
            plan_id=plan_id,
            req=req,
            project_store=request.app.state.project_store,
        )
    except ActionPlanStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (ProjectNotFoundError, ActionPlanNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
