"""Project, page, slot lock, SSE stream, file serving, and Director Chat endpoints."""

from __future__ import annotations

import asyncio
import inspect
import mimetypes
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError

from panelpress.adapters.tiiny import TiinyBusyError
from panelpress.adapters.writer import strip_llm_thinking
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
from panelpress.json_utils import validation_error_detail
from panelpress.models import (
    ActionPlan,
    ActionPlanApproveRequest,
    ActionPlanRejectRequest,
    CastSheetRequest,
    CastTurnaroundRequest,
    ChatClearRequest,
    ChatDistillRequest,
    ChatThreadCreateRequest,
    ChatThreadPatchRequest,
    ChatTurn,
    CloneNextChapterRequest,
    DirectorChatRequest,
    PageCreateRequest,
    PagePatchRequest,
    ProjectCreateRequest,
    ProjectPatchRequest,
    ShowrunnerTurnRequest,
    SlotLockRequest,
)
from panelpress.onboarding import create_or_load_sample_project
from panelpress.project_store import (
    ActionPlanNotFoundError,
    ActionPlanStateError,
    AmbiguousSlotError,
    ChatThreadNotFoundError,
    PendingPlansConflictError,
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
from panelpress.script_lint import lint_project_script
from panelpress.showrunner import (
    EmptyPromptError,
    approve_plan,
    cancel_active_plan,
    cancel_active_turn,
    reject_plan,
    run_showrunner_turn,
)
from panelpress.style_presets import list_style_presets

router = APIRouter(tags=["projects"])


class ScriptLintRequest(BaseModel):
    auto_clean: bool = True
    strict: bool = False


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


def _resolve_default_image_engine_id(
    config_manager: Any, requested_id: str | None
) -> str:
    """Resolve explicit or best-available enabled image engine id for new projects."""
    if isinstance(requested_id, str) and requested_id.strip():
        return requested_id.strip()
    if config_manager is not None:
        try:
            cfg = config_manager.load()
            image_engines = [
                e for e in cfg.engines if e.enabled and e.role in {"image", "both"}
            ]
            for e in image_engines:
                if e.adapter == "draw_things_grpc":
                    return e.id
            for e in image_engines:
                if e.adapter != "blueprint":
                    return e.id
            if image_engines:
                return image_engines[0].id
        except Exception:
            pass
    return "blueprint-local"


def _resolve_default_writer_engine_id(
    config_manager: Any,
    requested_id: str | None,
    explicit_fields: set[str] | frozenset[str] | None = None,
) -> str | None:
    """Resolve explicit or best-available enabled writer/both engine id for new projects."""
    if explicit_fields is not None and "default_writer_engine_id" in explicit_fields:
        return requested_id.strip() if isinstance(requested_id, str) and requested_id.strip() else None
    if isinstance(requested_id, str) and requested_id.strip():
        return requested_id.strip()
    if config_manager is not None:
        try:
            cfg = config_manager.load()
            for e in cfg.engines:
                if e.enabled and e.role in {"writer", "both"} and e.adapter != "blueprint":
                    return e.id
        except Exception:
            pass
    return None


@router.get("/api/style-presets")
def get_style_presets() -> dict[str, Any]:
    return {"ok": True, "presets": list_style_presets()}


@router.get("/api/projects")
def list_projects(request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    return {"ok": True, "projects": store.list_projects()}


@router.post("/api/projects/sample", status_code=status.HTTP_200_OK)
def load_or_create_sample_project(request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    render_service = _get_render_service(request)
    project, created = create_or_load_sample_project(store, render_service)
    return {
        "ok": True,
        "created": created,
        "project": project.model_dump(mode="json"),
    }


@router.post("/api/projects", status_code=status.HTTP_201_CREATED)
def create_project(request: Request, body: ProjectCreateRequest) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = getattr(request.app.state, "config_manager", None)
    resolved_image_engine_id = _resolve_default_image_engine_id(
        config_manager, body.default_image_engine_id
    )
    resolved_writer_engine_id = _resolve_default_writer_engine_id(
        config_manager, body.default_writer_engine_id, body.model_fields_set
    )
    try:
        project = store.create_project(
            slug=body.slug,
            title=body.title,
            subtitle=body.subtitle,
            issue_badge=body.issue_badge,
            synopsis=body.synopsis,
            autonomy_level=body.autonomy_level,
            default_image_engine_id=resolved_image_engine_id,
            default_writer_engine_id=resolved_writer_engine_id,
            initial_template=body.initial_template,
            page_count=body.page_count,
            include_covers=body.include_covers,
            render_mode=body.render_mode,
            reading_direction=body.reading_direction,
            narrator_voice_description=body.narrator_voice_description,
            telemetry_enabled=body.telemetry_enabled,
            dialogue_font=body.dialogue_font,
            sfx_font=body.sfx_font,
            title_font=body.title_font,
            style_preset=body.style_preset,
            page_chrome=body.page_chrome,
            tone_harmonization=body.tone_harmonization,
            explicit_fields=body.model_fields_set,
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
    except (ProjectNotFoundError, ChatThreadNotFoundError) as exc:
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
    except (ProjectNotFoundError, ChatThreadNotFoundError) as exc:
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

    try:
        saved = store.append_chat_turns(
            project.slug,
            [user_turn, assistant_turn],
            thread_id=body.thread_id,
            autonomy_level=body.autonomy_level,
        )
    except ChatThreadNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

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
    except (ProjectNotFoundError, ChatThreadNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Showrunner turn failed: {exc}",
        ) from exc


@router.post("/api/projects/{slug}/showrunner/cancel")
def cancel_showrunner_turn_endpoint(
    slug: str,
    body: dict[str, Any] | None = Body(default=None),
) -> dict[str, Any]:
    raw_tid = body.get("turn_id") if isinstance(body, dict) else None
    turn_id = str(raw_tid).strip() if isinstance(raw_tid, str) and raw_tid.strip() else None
    try:
        count = cancel_active_turn(slug, turn_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return {
        "ok": True,
        "cancelled": count > 0,
        "cancelled_count": count,
    }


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
    except (ProjectNotFoundError, ChatThreadNotFoundError) as exc:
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


@router.post("/api/projects/{slug}/plans/{plan_id}/cancel")
def cancel_action_plan_endpoint(
    request: Request,
    slug: str,
    plan_id: str,
) -> dict[str, Any]:
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    cancelled = cancel_active_plan(clean_slug, plan_id)
    return {"ok": True, "plan_id": plan_id, "cancelled": cancelled}


@router.get("/api/projects/{slug}/chat/threads")
def list_chat_threads_endpoint(request: Request, slug: str) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {
        "ok": True,
        "threads": [t.model_dump(mode="json") for t in project.chat_threads],
        "active_thread_id": project.active_thread_id,
        "director_notes": project.director_notes,
    }


@router.post("/api/projects/{slug}/chat/threads", status_code=status.HTTP_201_CREATED)
def create_chat_thread_endpoint(
    request: Request,
    slug: str,
    body: ChatThreadCreateRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or ChatThreadCreateRequest()
    try:
        thread, project = store.create_chat_thread(
            slug, title=req.title, switch=req.switch
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {
        "ok": True,
        "thread": thread.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.patch("/api/projects/{slug}/chat/threads/{thread_id}")
def patch_chat_thread_endpoint(
    request: Request,
    slug: str,
    thread_id: str,
    body: ChatThreadPatchRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        thread, project = store.update_chat_thread(
            slug, thread_id, title=body.title, activate=body.activate
        )
    except (ProjectNotFoundError, ChatThreadNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {
        "ok": True,
        "thread": thread.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.delete("/api/projects/{slug}/chat/threads/{thread_id}")
def delete_chat_thread_endpoint(
    request: Request,
    slug: str,
    thread_id: str,
    expire_pending_plans: bool = Query(default=True),
) -> Any:
    store = request.app.state.project_store
    try:
        project = store.delete_chat_thread(
            slug, thread_id, expire_pending_plans=expire_pending_plans
        )
    except PendingPlansConflictError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc), "pending_plan_ids": exc.pending_plan_ids},
        )
    except (ProjectNotFoundError, ChatThreadNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"ok": True, "deleted_thread_id": thread_id, "project": project.model_dump(mode="json")}


@router.post("/api/projects/{slug}/chat/clear")
def clear_chat_endpoint(
    request: Request,
    slug: str,
    body: ChatClearRequest | None = Body(default=None),
) -> Any:
    store = request.app.state.project_store
    req = body or ChatClearRequest()
    try:
        summary, project = store.clear_chat_thread(
            slug,
            thread_id=req.thread_id,
            turn_id=req.turn_id,
            expire_pending_plans=req.expire_pending_plans,
        )
    except PendingPlansConflictError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc), "pending_plan_ids": exc.pending_plan_ids},
        )
    except (ProjectNotFoundError, ChatThreadNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {**summary, "project": project.model_dump(mode="json")}


@router.post("/api/projects/{slug}/chat/threads/{thread_id}/distill")
def distill_chat_thread_endpoint(
    request: Request,
    slug: str,
    thread_id: str,
    body: ChatDistillRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    req = body or ChatDistillRequest()
    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    target_thread = next(
        (t for t in project.chat_threads if t.thread_id == thread_id),
        None,
    )
    if target_thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat thread {thread_id!r} not found",
        )

    cfg = config_manager.load()
    target_eid = req.engine_id or project.default_writer_engine_id
    selected_engine = next(
        (
            e
            for e in cfg.engines
            if e.id == target_eid and e.enabled and e.role in {"writer", "both"}
        ),
        None,
    )
    if selected_engine is None:
        selected_engine = next(
            (e for e in cfg.engines if e.enabled and e.role in {"writer", "both"}),
            None,
        )

    distilled = ""
    mode = "deterministic_fallback"
    if selected_engine is not None and target_thread.messages:
        writer_adapter = registry.get_writer_adapter(selected_engine.adapter)
        if writer_adapter is not None:
            transcript_lines = [
                f"{m.role.upper()}: {m.content.strip()[:400]}"
                for m in target_thread.messages[-20:]
                if m.content.strip()
            ]
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Extract at most 5 concise, durable comic art-direction bullets from the "
                        "following production chat thread (wardrobe rules, lighting, style, continuity). "
                        "Output ONLY plain '- ...' bullet lines."
                    ),
                },
                {
                    "role": "user",
                    "content": "\n".join(transcript_lines),
                },
            ]
            try:
                reply = writer_adapter.chat(
                    selected_engine,
                    messages,
                    model=req.model,
                    temperature=0.2,
                    max_tokens=512,
                )
                clean_txt, _ = strip_llm_thinking(str(reply.get("content") or ""))
                clean_txt = clean_txt.strip()
                if clean_txt:
                    distilled = clean_txt
                    mode = str(reply.get("mode") or selected_engine.adapter)
            except Exception:
                distilled = ""

    if not distilled:
        bullets: list[str] = []
        for turn in target_thread.messages[-12:]:
            if turn.role == "user" and turn.content.strip():
                bullets.append(f"- {turn.content.strip()[:160]}")
        for plan in project.action_plans[-6:]:
            if plan.status == "applied" and plan.summary.strip():
                bullets.append(f"- Applied: {plan.summary.strip()[:160]}")
        distilled = "\n".join(bullets[:5]) if bullets else "- (No notes distilled)"

    if req.append and project.director_notes.strip():
        combined = f"{project.director_notes.strip()}\n{distilled}".strip()
    else:
        combined = distilled.strip()

    saved = store.patch_project(slug, ProjectPatchRequest(director_notes=combined[:4000]))
    return {
        "ok": True,
        "thread_id": thread_id,
        "mode": mode,
        "distilled": distilled,
        "director_notes": saved.director_notes,
        "project": saved.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/cast/{profile_id}/sheet/preview")
def preview_cast_sheet_prompt(
    request: Request,
    slug: str,
    profile_id: str,
    body: CastSheetRequest,
) -> Any:
    render_service = _get_render_service(request)
    try:
        return render_service.preview_cast_sheet(
            slug,
            profile_id,
            engine_id=body.engine_id,
            model=body.model,
            use_qwen_charsheet=body.use_qwen_charsheet,
            seed=body.seed,
            sheet_layout=body.sheet_layout,
            pose_preset=body.pose_preset,
            use_pose_controlnet=body.use_pose_controlnet,
            art_style=body.art_style,
            sheet_notes=body.sheet_notes,
            custom_prompt=body.custom_prompt,
            custom_negative=body.custom_negative,
            width=body.width,
            height=body.height,
            reference_image_path=body.reference_image_path,
            member_override=body.member_override,
        )
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (UnknownEngineError, KeyError, ProjectNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/projects/{slug}/cast/{profile_id}/sheet/turnaround")
def build_stitched_cast_turnaround(
    request: Request,
    slug: str,
    profile_id: str,
    body: CastTurnaroundRequest,
) -> Any:
    render_service = _get_render_service(request)
    try:
        return render_service.render_stitched_turnaround(
            slug,
            profile_id,
            hero_image_path=body.hero_image_path,
            engine_id=body.engine_id,
            model=body.model,
            art_style=body.art_style,
            sheet_notes=body.sheet_notes,
            pose_preset=body.pose_preset,
            seed=body.seed,
            allow_insufficient_override=body.allow_insufficient_override,
        )
    except ApprovalRequiredError as exc:
        return _approval_required_response(exc)
    except (HeadroomIneligibleError, RenderCancelledError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (UnknownEngineError, KeyError, ProjectNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/projects/{slug}/cast/{profile_id}/sheet")
def pin_or_generate_cast_sheet(
    request: Request,
    slug: str,
    profile_id: str,
    body: CastSheetRequest,
) -> Any:
    store = request.app.state.project_store
    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if profile_id not in project.cast:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cast profile {profile_id!r} not found",
        )

    if body.generate:
        render_service = _get_render_service(request)
        try:
            cast_kwargs: dict[str, Any] = {
                "engine_id": body.engine_id,
                "model": body.model,
                "seed": body.seed,
                "sheet_layout": body.sheet_layout,
                "pose_preset": body.pose_preset,
                "use_pose_controlnet": body.use_pose_controlnet,
                "art_style": body.art_style,
                "sheet_notes": body.sheet_notes,
                "custom_prompt": body.custom_prompt,
                "custom_negative": body.custom_negative,
                "width": body.width,
                "height": body.height,
                "reference_image_path": body.reference_image_path,
                "auto_qa": body.auto_qa,
                "auto_heal": body.auto_heal,
                "use_vlm_qa": body.use_vlm_qa,
            }
            try:
                sig = inspect.signature(render_service.render_cast_sheet)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                if accepts_var_kw or "use_qwen_charsheet" in sig.parameters:
                    cast_kwargs["use_qwen_charsheet"] = body.use_qwen_charsheet
                if accepts_var_kw or "max_heal_attempts" in sig.parameters:
                    cast_kwargs["max_heal_attempts"] = body.max_heal_attempts
            except (TypeError, ValueError):
                pass
            return render_service.render_cast_sheet(
                slug,
                profile_id,
                **cast_kwargs,
            )
        except ApprovalRequiredError as exc:
            return _approval_required_response(exc)
        except (HeadroomIneligibleError, RenderCancelledError) as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except EngineUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
        except (UnknownEngineError, KeyError, ProjectNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    raw_path = (body.image_path or "").strip()
    if not raw_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either image_path or generate=true is required",
        )
    pdir = store.project_dir(slug)
    resolved = resolve_safe_repo_path(raw_path, pdir)
    if resolved is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="image_path escapes project root",
        )
    if not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Reference image not found: {raw_path}",
        )
    rel_path = str(resolved.relative_to(pdir.resolve()))
    with store.get_lock(slug):
        fresh = store.get_project(slug)
        member = fresh.cast.get(profile_id)
        if member is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast profile {profile_id!r} not found",
            )
        member.sheet_paths = [
            rel_path,
            *[sp for sp in (member.sheet_paths or []) if sp != rel_path],
        ]
        if (
            member.latest_sheet_qa is not None
            and (member.latest_sheet_qa.sheet_path or "").lstrip("/") != rel_path.lstrip("/")
        ):
            member.latest_sheet_qa = None
        saved = store.save_project(fresh)
        saved_member = saved.cast[profile_id]
    return {
        "ok": True,
        "profile_id": profile_id,
        "sheet_path": rel_path,
        "cast_member": saved_member.model_dump(mode="json"),
        "project": saved.model_dump(mode="json"),
    }


@router.delete("/api/projects/{slug}/cast/{profile_id}/sheet")
def delete_cast_sheet(
    request: Request,
    slug: str,
    profile_id: str,
    image_path: str | None = Query(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            member = fresh.cast.get(profile_id)
            if member is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Cast profile {profile_id!r} not found",
                )
            if image_path is not None and image_path.strip():
                target = image_path.strip().lstrip("/")
                member.sheet_paths = [
                    sp for sp in (member.sheet_paths or []) if sp.lstrip("/") != target
                ]
                if (
                    member.latest_sheet_qa is not None
                    and member.latest_sheet_qa.sheet_path
                    and member.latest_sheet_qa.sheet_path.lstrip("/") == target
                ):
                    member.latest_sheet_qa = None
            else:
                member.sheet_paths = []
                member.latest_sheet_qa = None
            saved = store.save_project(fresh)
            saved_member = saved.cast[profile_id]
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {
        "ok": True,
        "profile_id": profile_id,
        "cast_member": saved_member.model_dump(mode="json"),
        "project": saved.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/cast/{profile_id}/sheet/qa")
def audit_cast_sheet_endpoint(
    request: Request,
    slug: str,
    profile_id: str,
    body: dict[str, Any] | None = Body(default=None),
) -> dict[str, Any]:
    """Run deterministic + 6-point VLM quality audit on a character's cast sheet."""
    from panelpress.qa_service import QaImageValidationError, audit_cast_sheet_image

    payload = body if isinstance(body, dict) else {}
    store = request.app.state.project_store
    cfg_mgr = request.app.state.config_manager
    reg = request.app.state.engine_registry
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
        member = project.cast.get(profile_id)
        if member is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast profile {profile_id!r} not found",
            )
        raw_sheet = str(payload.get("sheet_path") or "").strip() or (
            member.sheet_paths[0] if member.sheet_paths else ""
        )
        if not raw_sheet:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast profile {profile_id!r} has no cast sheet to audit",
            )
        pdir = store.project_dir(clean_slug)
        resolved = resolve_safe_repo_path(raw_sheet, pdir)
        if resolved is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="sheet_path escapes project root",
            )
        if not resolved.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast sheet image not found: {raw_sheet}",
            )
        report = audit_cast_sheet_image(
            sheet_path=resolved,
            member=member,
            config_manager=cfg_mgr,
            engine_registry=reg,
            use_vlm=bool(payload.get("use_vlm", True)),
            vlm_model=payload.get("vlm_model"),
            vlm_engine_id=payload.get("engine_id"),
            expected_layout=str(payload.get("sheet_layout") or "auto"),
        )
        rel_sheet_path = str(resolved.resolve().relative_to(pdir.resolve()))
        from panelpress.models import CastSheetQaReport

        qa_model = CastSheetQaReport.model_validate(
            {**report, "sheet_path": rel_sheet_path}
        )
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            fresh_member = fresh.cast.get(profile_id)
            if fresh_member is not None and (
                not fresh_member.sheet_paths
                or fresh_member.sheet_paths[0].lstrip("/") == rel_sheet_path.lstrip("/")
            ):
                fresh_member.latest_sheet_qa = qa_model
                saved = store.save_project(fresh)
                saved_member = saved.cast[profile_id]
            else:
                saved = fresh
                saved_member = fresh_member or member
    except HTTPException:
        raise
    except QaImageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "profile_id": profile_id,
        "sheet_path": rel_sheet_path,
        "qa_report": qa_model.model_dump(mode="json"),
        "cast_member": saved_member.model_dump(mode="json"),
        "project": saved.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/script/lint")
def lint_project_script_endpoint(
    request: Request,
    slug: str,
    body: ScriptLintRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or ScriptLintRequest()
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=validation_error_detail(exc),
            ) from exc

        report = lint_project_script(project, auto_clean=req.auto_clean)
        if report.auto_cleaned_count > 0:
            project = store.save_project(project)

        if req.strict and report.blocking_count > 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "message": (
                        f"Script lint found {report.blocking_count} blocking issue(s)."
                    ),
                    "report": report.model_dump(mode="json"),
                },
            )

    return {
        "ok": True,
        "report": report.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/clone-chapter", status_code=status.HTTP_201_CREATED)
def clone_next_chapter_endpoint(
    request: Request,
    slug: str,
    body: CloneNextChapterRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or CloneNextChapterRequest()
    try:
        clean_slug = validate_slug(slug)
        cloned = store.clone_next_chapter(clean_slug, req)
    except ProjectExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=validation_error_detail(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    return {
        "ok": True,
        "source_slug": clean_slug,
        "project": cloned.model_dump(mode="json"),
    }

