"""Project, page, slot lock, SSE stream, file serving, and Director Chat endpoints."""

from __future__ import annotations

import asyncio
import inspect
import mimetypes
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError

from panelpress.adapters.writer import strip_llm_thinking
from panelpress.api.errors import (
    CENTRALIZED_ALL_SUBCLASSES,
    CENTRALIZED_RUNTIME_OS_EXCEPTIONS_NO_PERM,
    CENTRALIZED_VALUE_EXCEPTIONS,
)
from panelpress.api.responses import (
    ActionPlanListResponse,
    ApprovalRequiredResponse,
    ApprovePlanResponse,
    AsyncJobOrApprovalResponse,
    CancelPlanResponse,
    CastMemberUpsertResponse,
    CastSheetPreviewResponse,
    CastSheetQaResponse,
    CastSheetResponse,
    CastTurnaroundResponse,
    ChatClearResponse,
    ChatDistillResponse,
    ChatThreadDeleteResponse,
    ChatThreadResponse,
    ChatThreadsListResponse,
    ChatTurnSwipeResponse,
    CloneChapterResponse,
    DirectorChatResponse,
    PageDeleteResponse,
    PageProjectResponse,
    ProjectDeleteResponse,
    ProjectListResponse,
    ProjectResponse,
    RejectPlanResponse,
    SampleProjectResponse,
    ScriptLintResponse,
    ShowrunnerCancelResponse,
    ShowrunnerTurnResponse,
    SlotLockResponse,
    StylePresetsResponse,
    WaiverDeleteResponse,
    WaiverListResponse,
    WaiverResponse,
    WorldbookPreviewResponse,
)
from panelpress.jobs import get_job_manager
from panelpress.models import (
    ActionPlan,
    ActionPlanApproveRequest,
    ActionPlanRejectRequest,
    CastMemberUpsertRequest,
    CastSheetRequest,
    CastTurnaroundRequest,
    ChatClearRequest,
    ChatDistillRequest,
    ChatSwipeCreateRequest,
    ChatSwipeSelectRequest,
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
    Waiver,
    WorldbookPreviewRequest,
)
from panelpress.onboarding import create_or_load_sample_project
from panelpress.project_store import (
    ChatThreadNotFoundError,
    ProjectNotFoundError,
    SwipeNotAllowedError,
    resolve_safe_repo_path,
    validate_slug,
)
from panelpress.render_service import (
    EngineUnavailableError,
    RenderService,
)
from panelpress.script_lint import lint_project_script
from panelpress.showrunner import (
    approve_plan,
    build_worldbook_scan_text,
    cancel_active_plan,
    cancel_active_turn,
    has_active_turn_or_plan,
    reject_plan,
    run_showrunner_turn,
    select_triggered_worldbook_entries,
    swipe_showrunner_turn,
)
from panelpress.style_presets import list_style_presets
from panelpress.waivers import validate_waiver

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


@router.get("/api/style-presets", response_model=StylePresetsResponse)
def get_style_presets() -> dict[str, Any]:
    return {"ok": True, "presets": list_style_presets()}


@router.get("/api/projects", response_model=ProjectListResponse)
def list_projects(request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    return {"ok": True, "projects": store.list_projects()}


@router.post(
    "/api/projects/sample",
    status_code=status.HTTP_200_OK,
    response_model=SampleProjectResponse,
    response_model_by_alias=False,
)
def load_or_create_sample_project(request: Request) -> dict[str, Any]:
    store = request.app.state.project_store
    render_service = _get_render_service(request)
    project, created = create_or_load_sample_project(store, render_service)
    return {
        "ok": True,
        "created": created,
        "project": project.model_dump(mode="json"),
    }


@router.post(
    "/api/projects",
    status_code=status.HTTP_201_CREATED,
    response_model=ProjectResponse,
    response_model_by_alias=False,
)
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
            writing_pacing=body.writing_pacing,
            default_image_engine_id=resolved_image_engine_id,
            default_writer_engine_id=resolved_writer_engine_id,
            default_tts_engine_id=body.default_tts_engine_id,
            cast_sheet_engine_id=body.cast_sheet_engine_id,
            cast_sheet_model=body.cast_sheet_model,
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
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {"ok": True, "project": project.model_dump(mode="json")}


@router.get(
    "/api/projects/{slug}",
    response_model=ProjectResponse,
    response_model_by_alias=False,
)
def get_project(request: Request, slug: str) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"ok": True, "project": project.model_dump(mode="json")}


@router.patch(
    "/api/projects/{slug}",
    response_model=ProjectResponse,
    response_model_by_alias=False,
)
def patch_project(
    request: Request,
    slug: str,
    body: ProjectPatchRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.patch_project(slug, body)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"ok": True, "project": project.model_dump(mode="json")}


@router.delete("/api/projects/{slug}", response_model=ProjectDeleteResponse)
def delete_project_endpoint(request: Request, slug: str) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    chapter_mgr = getattr(request.app.state, "chapter_manager", None)
    if chapter_mgr is not None:
        try:
            ch_job = chapter_mgr.get_status(clean_slug)
        except ProjectNotFoundError:
            ch_job = None
        if ch_job is not None and getattr(ch_job, "status", None) == "running":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot delete project while a chapter production job is running; cancel it first",
            )

    if get_job_manager(request).has_running_for_slug(clean_slug):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete project while a render job is running; cancel it first",
        )

    if has_active_turn_or_plan(clean_slug):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete project while an active Showrunner turn/plan is running; cancel it first",
        )

    try:
        deleted_slug = store.delete_project(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    meta_cache = getattr(request.app.state, "page_composite_meta", None)
    if isinstance(meta_cache, dict):
        stale_keys = [
            k
            for k in list(meta_cache.keys())
            if isinstance(k, tuple) and len(k) >= 1 and k[0] == clean_slug
        ]
        for k in stale_keys:
            meta_cache.pop(k, None)

    return {"ok": True, "deleted_slug": deleted_slug}


@router.put(
    "/api/projects/{slug}/cast/{profile_id}",
    response_model=CastMemberUpsertResponse,
    response_model_by_alias=False,
)
def upsert_cast_member_endpoint(
    request: Request,
    slug: str,
    profile_id: str,
    body: CastMemberUpsertRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        member, project = store.upsert_cast_member(slug, profile_id, body)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "ok": True,
        "profile_id": profile_id,
        "cast_member": member.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/pages/{n}",
    status_code=status.HTTP_201_CREATED,
    response_model=PageProjectResponse,
    response_model_by_alias=False,
)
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
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "page": page.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.patch(
    "/api/projects/{slug}/pages/{n}",
    response_model=PageProjectResponse,
    response_model_by_alias=False,
)
def patch_page(
    request: Request,
    slug: str,
    n: int,
    body: PagePatchRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        page, project = store.patch_page(slug, n, body)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # Slot lettering / template edits invalidate the cached last-composite layout (the
    # nudge path also fingerprint-checks, this just frees the stale entry eagerly).
    meta_cache = getattr(request.app.state, "page_composite_meta", None)
    if isinstance(meta_cache, dict):
        meta_cache.pop((slug, n), None)

    return {
        "ok": True,
        "page": page.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.delete(
    "/api/projects/{slug}/pages/{n}",
    response_model=PageDeleteResponse,
    response_model_by_alias=False,
)
def delete_page(request: Request, slug: str, n: int) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.delete_page(slug, n)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "deleted_page": n,
        "project": project.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/slots/{slot_id}/lock",
    response_model=SlotLockResponse,
    response_model_by_alias=False,
)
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
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "ok": True,
        "page_number": page.page_number,
        "slot": slot.model_dump(mode="json"),
    }


@router.get("/api/projects/{slug}/stream", response_model=None)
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


@router.get("/api/projects/{slug}/files/{rel_path:path}", response_model=None)
def serve_project_file(request: Request, slug: str, rel_path: str) -> FileResponse:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        store.get_project(clean_slug)
        pdir = store.project_dir(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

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


@router.post(
    "/api/projects/{slug}/director/chat",
    response_model=DirectorChatResponse,
    response_model_by_alias=False,
)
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

    user_text = (body.prompt or "").strip()
    if not user_text and body.messages:
        for msg in reversed(body.messages):
            if msg.get("role") == "user" and str(msg.get("content", "")).strip():
                user_text = str(msg["content"]).strip()
                break
    if not user_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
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

    saved = store.append_chat_turns(
        project.slug,
        [user_turn, assistant_turn],
        thread_id=body.thread_id,
        autonomy_level=body.autonomy_level,
    )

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


@router.post(
    "/api/projects/{slug}/showrunner/turn",
    response_model=ShowrunnerTurnResponse,
    response_model_by_alias=False,
)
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
            detail=f"Showrunner turn failed: {exc}",
        ) from exc


@router.post(
    "/api/projects/{slug}/showrunner/cancel",
    response_model=ShowrunnerCancelResponse,
)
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


@router.get(
    "/api/projects/{slug}/plans",
    response_model=ActionPlanListResponse,
)
def list_action_plans_endpoint(request: Request, slug: str) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        plans = store.list_action_plans(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return {
        "ok": True,
        "plans": [p.model_dump(mode="json") for p in plans],
    }


@router.post(
    "/api/projects/{slug}/plans/{plan_id}/approve",
    response_model=ApprovePlanResponse,
    response_model_by_alias=False,
    responses={202: {"model": ApprovalRequiredResponse}},
)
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
            detail=f"ActionPlan execution failed: {exc}",
        ) from exc


@router.post(
    "/api/projects/{slug}/plans/{plan_id}/reject",
    response_model=RejectPlanResponse,
    response_model_by_alias=False,
)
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
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post(
    "/api/projects/{slug}/plans/{plan_id}/cancel",
    response_model=CancelPlanResponse,
)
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


@router.get(
    "/api/projects/{slug}/chat/threads",
    response_model=ChatThreadsListResponse,
)
def list_chat_threads_endpoint(request: Request, slug: str) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "ok": True,
        "threads": [t.model_dump(mode="json") for t in project.chat_threads],
        "active_thread_id": project.active_thread_id,
        "director_notes": project.director_notes,
    }


@router.post(
    "/api/projects/{slug}/chat/threads",
    status_code=status.HTTP_201_CREATED,
    response_model=ChatThreadResponse,
    response_model_by_alias=False,
)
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
    return {
        "ok": True,
        "thread": thread.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.patch(
    "/api/projects/{slug}/chat/threads/{thread_id}",
    response_model=ChatThreadResponse,
    response_model_by_alias=False,
)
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
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return {
        "ok": True,
        "thread": thread.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
    }


@router.delete(
    "/api/projects/{slug}/chat/threads/{thread_id}",
    response_model=ChatThreadDeleteResponse,
    response_model_by_alias=False,
)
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
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"ok": True, "deleted_thread_id": thread_id, "project": project.model_dump(mode="json")}


@router.post(
    "/api/projects/{slug}/chat/clear",
    response_model=ChatClearResponse,
    response_model_by_alias=False,
)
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
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {**summary, "project": project.model_dump(mode="json")}


@router.post(
    "/api/projects/{slug}/worldbook/preview",
    response_model=WorldbookPreviewResponse,
    response_model_by_alias=False,
)
def preview_worldbook_triggers_endpoint(
    request: Request,
    slug: str,
    body: WorldbookPreviewRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or WorldbookPreviewRequest()
    try:
        project = store.get_project(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    thread_messages: list[ChatTurn] = []
    if req.thread_id:
        match_t = next((t for t in project.chat_threads if t.thread_id == req.thread_id), None)
        if match_t is not None:
            thread_messages = list(match_t.messages)
    elif project.chat_threads:
        match_t = next(
            (t for t in project.chat_threads if t.thread_id == project.active_thread_id),
            project.chat_threads[0],
        )
        thread_messages = list(match_t.messages)

    scan_text = build_worldbook_scan_text(
        project,
        prompt=req.prompt,
        active_page=req.page_number,
        thread_messages=thread_messages,
    )
    matched, used_chars = select_triggered_worldbook_entries(project, scan_text)
    return {
        "ok": True,
        "matched_entries": [e.model_dump(mode="json") for e in matched],
        "matched_ids": [e.id for e in matched],
        "used_chars": used_chars,
        "max_chars": project.worldbook_max_chars,
    }


@router.post(
    "/api/projects/{slug}/chat/threads/{thread_id}/turns/{turn_id}/swipe",
    response_model=ChatTurnSwipeResponse,
    response_model_by_alias=False,
)
def create_chat_turn_swipe_endpoint(
    request: Request,
    slug: str,
    thread_id: str,
    turn_id: str,
    body: ChatSwipeCreateRequest | None = Body(default=None),
) -> dict[str, Any]:
    req = body or ChatSwipeCreateRequest()
    try:
        return swipe_showrunner_turn(
            slug=slug,
            thread_id=thread_id,
            turn_id=turn_id,
            config_manager=request.app.state.config_manager,
            project_store=request.app.state.project_store,
            sse_bus=request.app.state.sse_bus,
            engine_registry=request.app.state.engine_registry,
            render_service=_get_render_service(request),
            engine_id=req.engine_id,
            model=req.model,
            active_page_number=req.active_page_number,
            active_slot_id=req.active_slot_id,
            attach_active_slot_image=req.attach_active_slot_image,
            temperature=req.temperature,
        )
    except SwipeNotAllowedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (ChatThreadNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.patch(
    "/api/projects/{slug}/chat/threads/{thread_id}/turns/{turn_id}/swipe",
    response_model=ChatTurnSwipeResponse,
    response_model_by_alias=False,
)
def select_chat_turn_swipe_endpoint(
    request: Request,
    slug: str,
    thread_id: str,
    turn_id: str,
    body: ChatSwipeSelectRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        turn, project = store.select_chat_turn_swipe(
            slug,
            thread_id=thread_id,
            turn_id=turn_id,
            swipe_index=body.swipe_index,
        )
    except (ChatThreadNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    linked_plan = (
        next((p for p in project.action_plans if p.plan_id == turn.plan_id), None)
        if turn.plan_id
        else None
    )
    return {
        "ok": True,
        "thread_id": thread_id,
        "turn": turn.model_dump(mode="json"),
        "plan": linked_plan.model_dump(mode="json") if linked_plan is not None else None,
        "project": project.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/chat/threads/{thread_id}/distill",
    response_model=ChatDistillResponse,
    response_model_by_alias=False,
)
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


@router.post(
    "/api/projects/{slug}/cast/{profile_id}/sheet/preview",
    response_model=CastSheetPreviewResponse,
)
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
            state_id=body.state_id,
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
    except (*CENTRALIZED_VALUE_EXCEPTIONS, *CENTRALIZED_RUNTIME_OS_EXCEPTIONS_NO_PERM):
        raise
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/api/projects/{slug}/cast/{profile_id}/sheet/turnaround",
    response_model=CastTurnaroundResponse,
    response_model_by_alias=False,
    responses={202: {"model": ApprovalRequiredResponse}},
)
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
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (*CENTRALIZED_VALUE_EXCEPTIONS, *CENTRALIZED_RUNTIME_OS_EXCEPTIONS_NO_PERM):
        raise
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/api/projects/{slug}/cast/{profile_id}/sheet",
    response_model=CastSheetResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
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

    if profile_id not in project.cast:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cast profile {profile_id!r} not found",
        )

    if body.generate:
        clean_slug = project.slug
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
            accepts_var_kw = False
            accepted_params: set[str] = set()
            try:
                sig = inspect.signature(render_service.render_cast_sheet)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                accepted_params = set(sig.parameters.keys())
                if accepts_var_kw or "use_qwen_charsheet" in accepted_params:
                    cast_kwargs["use_qwen_charsheet"] = body.use_qwen_charsheet
                if accepts_var_kw or "max_heal_attempts" in accepted_params:
                    cast_kwargs["max_heal_attempts"] = body.max_heal_attempts
                if body.state_id is not None and (accepts_var_kw or "state_id" in accepted_params):
                    cast_kwargs["state_id"] = body.state_id
            except (TypeError, ValueError):
                pass

            if body.async_mode:
                spec = render_service.build_cast_sheet_spec(
                    clean_slug,
                    profile_id,
                    state_id=body.state_id,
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
                )
                job_id = body.job_id or f"cjob_{uuid4().hex[:10]}"
                render_service._check_protected_node(
                    engine=spec["engine"],
                    adapter=spec["adapter"],
                    model_name=spec["model"],
                    panel_id=spec["panel_id"],
                    job_id=job_id,
                    slug=clean_slug,
                    slot_id=spec["cast_slot_id"],
                    page_number=1,
                )

                def _run_cast_job(cancel_event: Any) -> dict[str, Any]:
                    run_kwargs = dict(cast_kwargs)
                    if accepts_var_kw or "job_id" in accepted_params:
                        run_kwargs["job_id"] = job_id
                    if accepts_var_kw or "cancel_event" in accepted_params:
                        run_kwargs["cancel_event"] = cancel_event
                    return render_service.render_cast_sheet(
                        clean_slug,
                        profile_id,
                        **run_kwargs,
                    )

                mgr = get_job_manager(request)
                mgr.submit(
                    job_id,
                    meta={
                        "kind": "render_cast_sheet",
                        "slug": clean_slug,
                        "slot_id": spec["cast_slot_id"],
                        "panel_id": spec["panel_id"],
                        "page_number": 1,
                        "profile_id": profile_id,
                        "engine_id": spec["engine_id"],
                        "_adapter_type": spec["engine"].adapter,
                    },
                    fn=_run_cast_job,
                    thread_name=f"panelpress-cast-{job_id}",
                )
                return JSONResponse(
                    status_code=status.HTTP_202_ACCEPTED,
                    content={
                        "ok": True,
                        "status": "running",
                        "job_id": job_id,
                        "slug": clean_slug,
                        "profile_id": profile_id,
                        "engine_id": spec["engine_id"],
                        "poll_url": f"/api/jobs/{job_id}",
                    },
                )

            if body.job_id is not None and (accepts_var_kw or "job_id" in accepted_params):
                cast_kwargs["job_id"] = body.job_id
            return render_service.render_cast_sheet(
                slug,
                profile_id,
                **cast_kwargs,
            )
        except EngineUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except (*CENTRALIZED_VALUE_EXCEPTIONS, *CENTRALIZED_RUNTIME_OS_EXCEPTIONS_NO_PERM):
            raise
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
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
    rel_path = resolved.relative_to(pdir.resolve()).as_posix()
    clean_state_id = (body.state_id or "").strip() or None
    with store.get_lock(slug):
        fresh = store.get_project(slug)
        member = fresh.cast.get(profile_id)
        if member is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast profile {profile_id!r} not found",
            )
        if clean_state_id is not None:
            st_obj = (member.wardrobe_states or {}).get(clean_state_id)
            if st_obj is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Wardrobe state {clean_state_id!r} not found for cast profile {profile_id!r}",
                )
            st_obj.sheet_paths = [
                rel_path,
                *[sp for sp in (st_obj.sheet_paths or []) if sp != rel_path],
            ]
            if (
                st_obj.latest_sheet_qa is not None
                and (st_obj.latest_sheet_qa.sheet_path or "").lstrip("/") != rel_path.lstrip("/")
            ):
                st_obj.latest_sheet_qa = None
        else:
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
        "state_id": clean_state_id,
        "sheet_path": rel_path,
        "cast_member": saved_member.model_dump(mode="json"),
        "project": saved.model_dump(mode="json"),
    }


@router.delete(
    "/api/projects/{slug}/cast/{profile_id}/sheet",
    response_model=CastMemberUpsertResponse,
    response_model_by_alias=False,
)
def delete_cast_sheet(
    request: Request,
    slug: str,
    profile_id: str,
    image_path: str | None = Query(default=None),
    state_id: str | None = Query(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    clean_state_id = (state_id or "").strip() or None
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
            if clean_state_id is not None:
                st_obj = (member.wardrobe_states or {}).get(clean_state_id)
                if st_obj is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Wardrobe state {clean_state_id!r} not found for cast profile {profile_id!r}",
                    )
                if image_path is not None and image_path.strip():
                    target = image_path.strip().lstrip("/")
                    st_obj.sheet_paths = [
                        sp for sp in (st_obj.sheet_paths or []) if sp.lstrip("/") != target
                    ]
                    if (
                        st_obj.latest_sheet_qa is not None
                        and st_obj.latest_sheet_qa.sheet_path
                        and st_obj.latest_sheet_qa.sheet_path.lstrip("/") == target
                    ):
                        st_obj.latest_sheet_qa = None
                else:
                    st_obj.sheet_paths = []
                    st_obj.latest_sheet_qa = None
            elif image_path is not None and image_path.strip():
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
    return {
        "ok": True,
        "profile_id": profile_id,
        "cast_member": saved_member.model_dump(mode="json"),
        "project": saved.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/cast/{profile_id}/sheet/qa",
    response_model=CastSheetQaResponse,
    response_model_by_alias=False,
)
def audit_cast_sheet_endpoint(
    request: Request,
    slug: str,
    profile_id: str,
    body: dict[str, Any] | None = Body(default=None),
) -> dict[str, Any]:
    """Run deterministic + 6-point VLM quality audit on a character's cast sheet."""
    from panelpress.qa_service import audit_cast_sheet_image

    payload = body if isinstance(body, dict) else {}
    store = request.app.state.project_store
    cfg_mgr = request.app.state.config_manager
    reg = request.app.state.engine_registry
    clean_state_id = str(payload.get("state_id") or "").strip() or None
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
        member = project.cast.get(profile_id)
        if member is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast profile {profile_id!r} not found",
            )
        eval_member = member
        if clean_state_id is not None:
            st_obj = (member.wardrobe_states or {}).get(clean_state_id)
            if st_obj is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Wardrobe state {clean_state_id!r} not found for cast profile {profile_id!r}",
                )
            raw_sheet = str(payload.get("sheet_path") or "").strip() or (
                st_obj.sheet_paths[0] if st_obj.sheet_paths else ""
            )
            has_st_clothing = bool(st_obj.wardrobe.strip() or st_obj.accessories.strip())
            eval_member = member.model_copy(
                update={
                    "default_wardrobe": (
                        st_obj.wardrobe.strip()
                        if st_obj.wardrobe.strip()
                        else ("" if st_obj.accessories.strip() else member.default_wardrobe)
                    ),
                    "accessories": (
                        st_obj.accessories.strip() if has_st_clothing else member.accessories
                    ),
                    "sheet_notes": ", ".join(
                        p for p in (member.sheet_notes, st_obj.sheet_notes) if p and p.strip()
                    ),
                }
            )
        else:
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
            member=eval_member,
            config_manager=cfg_mgr,
            engine_registry=reg,
            use_vlm=bool(payload.get("use_vlm", True)),
            vlm_model=payload.get("vlm_model"),
            vlm_engine_id=payload.get("engine_id"),
            expected_layout=str(payload.get("sheet_layout") or "auto"),
            render_mode=project.render_mode,
            project=project,
        )
        rel_sheet_path = resolved.resolve().relative_to(pdir.resolve()).as_posix()
        from panelpress.models import CastSheetQaReport

        qa_model = CastSheetQaReport.model_validate(
            {**report, "sheet_path": rel_sheet_path}
        )
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            fresh_member = fresh.cast.get(profile_id)
            if clean_state_id is not None and fresh_member is not None:
                fresh_st = (fresh_member.wardrobe_states or {}).get(clean_state_id)
                if fresh_st is not None and (
                    not fresh_st.sheet_paths
                    or fresh_st.sheet_paths[0].lstrip("/") == rel_sheet_path.lstrip("/")
                ):
                    fresh_st.latest_sheet_qa = qa_model
                    saved = store.save_project(fresh)
                    saved_member = saved.cast[profile_id]
                else:
                    saved = fresh
                    saved_member = fresh_member
            elif fresh_member is not None and (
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
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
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


@router.post(
    "/api/projects/{slug}/script/lint",
    response_model=ScriptLintResponse,
    response_model_by_alias=False,
)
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
        project = store.get_project(clean_slug)

        report = lint_project_script(project, auto_clean=req.auto_clean)
        if report.auto_cleaned_count > 0:
            project = store.save_project(project)

        if req.strict and report.blocking_count > 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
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


class WaiverCreateRequest(BaseModel):
    scope: Literal["critic", "lint"]
    code: str
    reason: str
    page_number: int | None = None
    slot_id: str | None = None
    match: str | None = None


@router.get(
    "/api/projects/{slug}/waivers",
    response_model=WaiverListResponse,
    response_model_by_alias=False,
)
def list_waivers_endpoint(
    request: Request,
    slug: str,
    scope: Literal["critic", "lint"] | None = Query(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    project = store.get_project(clean_slug)
    rows = [w for w in project.waivers if scope is None or w.scope == scope]
    return {"ok": True, "waivers": [w.model_dump(mode="json") for w in rows]}


@router.post(
    "/api/projects/{slug}/waivers",
    status_code=status.HTTP_201_CREATED,
    response_model=WaiverResponse,
    response_model_by_alias=False,
)
def create_waiver_endpoint(
    request: Request,
    slug: str,
    body: WaiverCreateRequest,
) -> dict[str, Any]:
    """Record an intentional-finding waiver (critic or lint). ``non_ascii_leak`` is refused."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        waiver = Waiver(**body.model_dump())
        validate_waiver(waiver)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        project.waivers.append(waiver)
        store.save_project(project)
    return {"ok": True, "waiver": waiver.model_dump(mode="json")}


@router.delete(
    "/api/projects/{slug}/waivers/{waiver_id}",
    response_model=WaiverDeleteResponse,
    response_model_by_alias=False,
)
def delete_waiver_endpoint(
    request: Request,
    slug: str,
    waiver_id: str,
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        target = next((w for w in project.waivers if w.id == waiver_id), None)
        if target is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Waiver {waiver_id!r} not found",
            )
        project.waivers = [w for w in project.waivers if w.id != waiver_id]
        store.save_project(project)
    return {"ok": True, "removed": target.model_dump(mode="json")}


@router.post(
    "/api/projects/{slug}/clone-chapter",
    status_code=status.HTTP_201_CREATED,
    response_model=CloneChapterResponse,
    response_model_by_alias=False,
)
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
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    return {
        "ok": True,
        "source_slug": clean_slug,
        "project": cloned.model_dump(mode="json"),
    }

