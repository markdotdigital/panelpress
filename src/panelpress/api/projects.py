"""Project, page, slot lock, SSE stream, file serving, and Director Chat endpoints."""

from __future__ import annotations

import asyncio
import inspect
import mimetypes
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from panelpress.adapters.tiiny import TiinyBusyError, is_tiiny_art_mode_active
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
    AsyncJobQueuedResponse,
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
    ProjectDiagnosticsResponse,
    ProjectListResponse,
    ProjectResponse,
    RejectPlanResponse,
    SampleProjectResponse,
    ScriptLintResponse,
    ShowrunnerCancelResponse,
    ShowrunnerTurnResponse,
    SlotLockResponse,
    StoryboardBuildResponse,
    StylePresetsResponse,
    WaiverDeleteResponse,
    WaiverListResponse,
    WaiverResponse,
    WorldbookPreviewResponse,
    WritersRoomRewriteResponse,
    WritersRoomSlopAuditResponse,
    WritersRoomSpineResponse,
    WritersRoomStoryAuditResponse,
)
from panelpress.audio_service import build_playback_script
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
from panelpress.script_lint import (
    audit_dialogue_slop,
    audit_story_coherence,
    lint_project_script,
)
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
from panelpress.storyboard_service import scaffold_storyboard_for_project
from panelpress.style_presets import list_style_presets
from panelpress.templates_meta import is_hidden_cover_inset_slot
from panelpress.waivers import validate_waiver
from panelpress.writers_room import (
    PageCausalBeat,
    WritersRoomSpine,
    call_writers_room_adapter_chat,
    deterministic_line_editor,
    is_local_writer_engine,
    plan_story_spine_and_beats_with_llm,
    rewrite_project_dialogue_with_llm,
    run_cold_reader_audit,
    summarize_writers_room_pages,
)

router = APIRouter(tags=["projects"])


class ScriptLintRequest(BaseModel):
    auto_clean: bool = True
    strict: bool = False
    strict_slop_gate: bool = False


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
@router.get("/api/styles", response_model=StylePresetsResponse)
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


@router.get(
    "/api/projects/{slug}/diagnostics",
    response_model=ProjectDiagnosticsResponse,
    response_model_by_alias=False,
)
def get_project_diagnostics_endpoint(request: Request, slug: str) -> dict[str, Any]:
    """Return unified issue readiness, cast/location sheets, per-page QA/OCR/Critic health,
    continuity snapshot, audio readiness, active background jobs, and actionable issues."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    cast_items: list[dict[str, Any]] = []
    missing_cast_ids: list[str] = []
    cast_with_sheets = 0
    for cid, member in project.cast.items():
        has_sheet = bool(member.sheet_paths)
        if has_sheet:
            cast_with_sheets += 1
        else:
            missing_cast_ids.append(cid)
        cast_items.append(
            {
                "id": cid,
                "name": member.name,
                "has_sheet": has_sheet,
                "sheet_count": len(member.sheet_paths),
                "wardrobe_count": len(member.wardrobe_states),
                "voice_engine_id": member.voice_engine_id,
                "voice_id": member.voice_id,
                "has_voice_ref": bool(member.voice_ref_audio_path),
            }
        )

    loc_items: list[dict[str, Any]] = []
    missing_loc_ids: list[str] = []
    loc_with_sheets = 0
    for lid, loc in project.locations.items():
        has_sheet = bool(loc.sheet_paths)
        if has_sheet:
            loc_with_sheets += 1
        else:
            missing_loc_ids.append(lid)
        loc_items.append(
            {
                "id": lid,
                "name": loc.name,
                "has_sheet": has_sheet,
                "sheet_count": len(loc.sheet_paths),
                "ambient_mood": loc.ambient_mood,
            }
        )

    issues: list[dict[str, Any]] = []
    if missing_cast_ids:
        issues.append(
            {
                "severity": "warning",
                "code": "missing_cast_sheets",
                "message": f"{len(missing_cast_ids)} cast member(s) missing reference sheets: {', '.join(missing_cast_ids[:4])}",
                "action_hint": "cast_bible",
            }
        )
    if missing_loc_ids:
        issues.append(
            {
                "severity": "info",
                "code": "missing_location_sheets",
                "message": f"{len(missing_loc_ids)} location(s) missing reference sheets: {', '.join(missing_loc_ids[:4])}",
                "action_hint": "location_bible",
            }
        )

    total_slots = 0
    rendered_slots = 0
    qa_passed_slots = 0
    qa_failed_slots = 0
    ocr_warning_count = 0
    composited_pages = 0
    critic_ok_pages = 0
    pages_diag: list[dict[str, Any]] = []

    for page in project.pages:
        visible_slots = [
            (sid, slot)
            for sid, slot in page.slots.items()
            if not is_hidden_cover_inset_slot(page, sid)
        ]
        p_slots = len(visible_slots)
        p_rendered = 0
        p_qa_pass = 0
        p_locked = 0
        p_ocr_slots: list[dict[str, Any]] = []
        p_balloons = 0
        p_sfx = 0
        page_has_any_render = any(bool(sl.active_render_id) for _, sl in visible_slots)

        for sid, slot in visible_slots:
            total_slots += 1
            if slot.locked:
                p_locked += 1
            p_balloons += len(slot.balloons)
            p_sfx += len(slot.sfx)
            if slot.active_render_id:
                rendered_slots += 1
                p_rendered += 1
                act_r = next(
                    (r for r in slot.renders if r.render_id == slot.active_render_id),
                    None,
                )
                qa = act_r.qa_report if act_r is not None else None
                if qa is not None:
                    if qa.passed:
                        qa_passed_slots += 1
                        p_qa_pass += 1
                    else:
                        qa_failed_slots += 1
                        issues.append(
                            {
                                "severity": "warning",
                                "code": "slot_qa_failed",
                                "page_number": page.page_number,
                                "slot_id": sid,
                                "message": f"Page {page.page_number} {sid.upper()} active render QA failed (score {qa.score}).",
                                "action_hint": "inspect_slot",
                            }
                        )
                    has_ocr_baked = bool(
                        qa.ocr_baked_text_detected
                        or "baked_subtitle_ocr" in (qa.defects or [])
                        or "baked_text_ocr" in (qa.defects or [])
                    )
                    if has_ocr_baked:
                        ocr_warning_count += 1
                        detected_preview = ", ".join(qa.ocr_detected_texts[:3]) or "text"
                        p_ocr_slots.append(
                            {
                                "slot_id": sid,
                                "texts": list(qa.ocr_detected_texts[:6]),
                            }
                        )
                        issues.append(
                            {
                                "severity": "warning",
                                "code": "ocr_baked_text",
                                "page_number": page.page_number,
                                "slot_id": sid,
                                "message": f"Page {page.page_number} {sid.upper()} detected baked-in text ({detected_preview}).",
                                "action_hint": "auto_polish",
                            }
                        )
            else:
                issues.append(
                    {
                        "severity": "error" if page_has_any_render else "info",
                        "code": "slot_unrendered",
                        "page_number": page.page_number,
                        "slot_id": sid,
                        "message": f"Page {page.page_number} {sid.upper()} has no rendered artwork yet.",
                        "action_hint": "render_slot",
                    }
                )

        composited = bool(page.composite_path)
        if composited:
            composited_pages += 1
        elif p_rendered > 0:
            issues.append(
                {
                    "severity": "info",
                    "code": "page_not_composited",
                    "page_number": page.page_number,
                    "message": f"Page {page.page_number} has rendered panels but no composited B5 page yet.",
                    "action_hint": "composite_page",
                }
            )

        critic = page.critic_report
        critic_score = critic.score if critic is not None else None
        critic_passed = critic.passed if critic is not None else None
        if composited and (critic is None or (critic.passed and critic.score >= 80)):
            critic_ok_pages += 1
        elif critic is not None and (not critic.passed or critic.score < 80):
            issues.append(
                {
                    "severity": "error" if not critic.passed else "warning",
                    "code": "page_critic_attention",
                    "page_number": page.page_number,
                    "message": f"Page {page.page_number} Critic score {critic.score}/100 ({'FAIL' if not critic.passed else 'LOW'}).",
                    "action_hint": "auto_polish",
                }
            )

        pages_diag.append(
            {
                "page_number": page.page_number,
                "template_id": page.template_id,
                "scene_header": page.scene_header,
                "rendered": f"{p_rendered}/{p_slots}",
                "qa_passed": f"{p_qa_pass}/{p_slots}",
                "slots_total": p_slots,
                "slots_rendered": p_rendered,
                "slots_qa_passed": p_qa_pass,
                "slots_locked": p_locked,
                "balloon_count": p_balloons,
                "sfx_count": p_sfx,
                "ocr_warnings": len(p_ocr_slots),
                "ocr_warning_slots": p_ocr_slots,
                "composited": composited,
                "critic_score": critic_score,
                "critic_passed": critic_passed,
            }
        )

    audio_diag: dict[str, Any] | None = None
    try:
        pdir = store.project_dir(clean_slug)
        pb = build_playback_script(
            project,
            pdir,
            config_manager=getattr(request.app.state, "config_manager", None),
            engine_registry=getattr(request.app.state, "engine_registry", None),
            readonly=True,
        )
        spoken_count = int(pb.get("spoken_count") or 0)
        cached_count = int(pb.get("cached_count") or 0)
        sfx_cue_count = sum(
            1 for b in (pb.get("beats") or []) if isinstance(b, dict) and b.get("kind") == "sfx"
        )
        ready_pct = (
            round((cached_count / float(spoken_count)) * 100.0, 1)
            if spoken_count > 0
            else 100.0
        )
        audio_diag = {
            "spoken_count": spoken_count,
            "cached_count": cached_count,
            "sfx_cue_count": sfx_cue_count,
            "estimated_duration_sec": pb.get("estimated_duration_sec"),
            "ready_pct": ready_pct,
        }
        if spoken_count > 0 and cached_count < spoken_count:
            issues.append(
                {
                    "severity": "info",
                    "code": "audio_uncached",
                    "message": f"Audio voice cache {cached_count}/{spoken_count} spoken beats synthesized.",
                    "action_hint": "watch_mode",
                }
            )
    except Exception:
        audio_diag = None

    video_exports: list[str] = []
    video_export_items: list[dict[str, Any]] = []
    audio_drama_path: str | None = None
    try:
        exports_dir = store.project_dir(clean_slug) / "exports"
        if exports_dir.is_dir():
            wav_files = sorted(
                exports_dir.glob("*_audio_drama*.wav"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if wav_files:
                audio_drama_path = f"exports/{wav_files[0].name}"
            mp4_files = sorted(
                (p for p in exports_dir.glob("*.mp4") if not p.name.startswith(".")),
                key=lambda p: p.name,
            )
            video_exports = [p.name for p in mp4_files]
            for mp4_p in mp4_files:
                try:
                    st_info = mp4_p.stat()
                    sz = int(st_info.st_size)
                    mtime = float(st_info.st_mtime)
                except OSError:
                    sz = 0
                    mtime = 0.0
                srt_p = mp4_p.with_suffix(".srt")
                vtt_p = mp4_p.with_suffix(".vtt")
                video_export_items.append(
                    {
                        "filename": mp4_p.name,
                        "url": f"/api/projects/{clean_slug}/files/exports/{mp4_p.name}",
                        "srt_url": (
                            f"/api/projects/{clean_slug}/files/exports/{srt_p.name}"
                            if srt_p.is_file()
                            else None
                        ),
                        "vtt_url": (
                            f"/api/projects/{clean_slug}/files/exports/{vtt_p.name}"
                            if vtt_p.is_file()
                            else None
                        ),
                        "is_reel": "_episode_reel_" in mp4_p.name,
                        "size_bytes": sz,
                        "mtime": mtime,
                    }
                )
    except OSError:
        video_exports = []
        video_export_items = []

    active_jobs = get_job_manager(request).list_for_slug(
        clean_slug, include_recent=True, limit=12
    )

    # Weighted readiness score (0..100)
    render_pts = 45.0 * (rendered_slots / float(total_slots)) if total_slots > 0 else 45.0
    total_pages = max(1, len(project.pages))
    comp_pts = 15.0 * (composited_pages / float(total_pages))
    critic_pts = 10.0 * (critic_ok_pages / float(total_pages))
    qa_pts = max(0.0, 15.0 - (5.0 * ocr_warning_count) - (4.0 * qa_failed_slots))
    bible_total = len(cast_items) + len(loc_items)
    bible_pts = (
        10.0 * ((cast_with_sheets + loc_with_sheets) / float(bible_total))
        if bible_total > 0
        else 10.0
    )
    if audio_diag and int(audio_diag.get("spoken_count") or 0) > 0:
        audio_pts = 5.0 * (
            int(audio_diag.get("cached_count") or 0) / float(int(audio_diag["spoken_count"]))
        )
    else:
        audio_pts = 5.0
    readiness_score = int(
        round(max(0.0, min(100.0, render_pts + comp_pts + critic_pts + qa_pts + bible_pts + audio_pts)))
    )

    has_error_issue = any(it.get("severity") == "error" for it in issues)
    if (
        readiness_score >= 90
        and not has_error_issue
        and ocr_warning_count == 0
        and qa_failed_slots == 0
        and rendered_slots == total_slots
        and total_slots > 0
    ):
        diag_status = "ready"
    elif rendered_slots > 0:
        diag_status = "needs_attention"
    else:
        diag_status = "draft"

    # Sort issues: errors first, then warnings, then info
    sev_rank = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda it: (sev_rank.get(str(it.get("severity")), 9), it.get("page_number") or 0))
    issues_total = len(issues)

    cont = project.continuity
    return {
        "ok": True,
        "slug": project.slug,
        "title": project.title,
        "subtitle": project.subtitle,
        "render_mode": project.render_mode,
        "reading_direction": project.reading_direction,
        "style_preset": project.style_preset,
        "autonomy_level": project.autonomy_level,
        "telemetry_enabled": project.telemetry_enabled,
        "readiness_score": readiness_score,
        "status": diag_status,
        "cast_sheets": f"{cast_with_sheets}/{len(cast_items)}",
        "location_sheets": f"{loc_with_sheets}/{len(loc_items)}",
        "slots_rendered": f"{rendered_slots}/{total_slots}",
        "slots_qa_passed": f"{qa_passed_slots}/{total_slots}",
        "ocr_warning_count": ocr_warning_count,
        "cast": {
            "total": len(cast_items),
            "with_sheets": cast_with_sheets,
            "missing_sheet_ids": missing_cast_ids,
            "items": cast_items,
        },
        "locations": {
            "total": len(loc_items),
            "with_sheets": loc_with_sheets,
            "missing_sheet_ids": missing_loc_ids,
            "items": loc_items,
        },
        "pages": pages_diag,
        "continuity": {
            "current_time_of_day": cont.current_time_of_day,
            "weather": cont.weather,
            "active_location_id": cont.active_location_id,
            "character_states": dict(cont.character_states),
            "plot_facts": list(cont.plot_facts[-8:]),
            "plot_facts_count": len(cont.plot_facts),
            "last_updated_page": cont.last_updated_page,
            "chapter_outline_count": len(project.chapter_outline),
        },
        "audio": audio_diag,
        "active_jobs": active_jobs,
        "exports": {
            "pdf_path": project.pdf_path,
            "cbz_path": project.cbz_path,
            "webtoon_zip_path": project.webtoon_zip_path,
            "continuity_sheet_path": project.continuity_sheet_path,
            "audio_drama_path": audio_drama_path,
            "video_exports": video_exports,
            "video_export_items": video_export_items,
            "video_exports_count": len(video_exports),
        },
        "issues_total": issues_total,
        "issues": issues[:25],
    }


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
                music_theme=req.music_theme,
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


_ALLOWED_PROJECT_FILE_SUBDIRS = frozenset(
    {"panels", "crops", "masks", "cast", "locations", "pages", "exports", "audio"}
)


@router.get("/api/projects/{slug}/files/{rel_path:path}", response_model=None)
@router.head(
    "/api/projects/{slug}/files/{rel_path:path}",
    response_model=None,
    include_in_schema=False,
)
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
    try:
        rel_parts = resolved.relative_to(pdir.resolve()).parts
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Path escapes project root",
        ) from exc
    if (
        len(rel_parts) < 2
        or rel_parts[0] not in _ALLOWED_PROJECT_FILE_SUBDIRS
        or any(part.startswith(".") for part in rel_parts)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: only public media subdirectories may be served",
        )
    if not resolved.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")

    media_type, _ = mimetypes.guess_type(str(resolved))
    return FileResponse(
        path=resolved,
        media_type=media_type or "application/octet-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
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

        report = lint_project_script(
            project,
            auto_clean=req.auto_clean,
            strict_slop_gate=req.strict_slop_gate,
        )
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


class StoryboardBuildBody(BaseModel):
    scenes: list[dict[str, Any]] | None = None
    script_text: str | None = Field(default=None, max_length=100_000)
    style_preset: str | None = None
    story_spine: WritersRoomSpine | None = None
    page_beats: list[PageCausalBeat] | None = None
    max_balloons_per_slot: int | None = Field(default=None, ge=1, le=4)
    replace_existing_empty: bool = True
    dry_run: bool = False


@router.post(
    "/api/projects/{slug}/storyboard",
    response_model=StoryboardBuildResponse,
    response_model_by_alias=False,
)
def build_storyboard_endpoint(
    request: Request,
    slug: str,
    body: StoryboardBuildBody,
) -> dict[str, Any]:
    """Parse structured scenes or raw screenplay text and scaffold Koma-Wari pages (or dry-run preview)."""
    store = request.app.state.project_store
    try:
        return scaffold_storyboard_for_project(
            project_store=store,
            slug=slug,
            scenes=body.scenes,
            script_text=body.script_text,
            style_preset=body.style_preset,
            story_spine=body.story_spine,
            page_beats=body.page_beats,
            max_balloons_per_slot=body.max_balloons_per_slot,
            replace_existing_empty=body.replace_existing_empty,
            dry_run=body.dry_run,
        )
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


class WritersRoomRewriteRequest(BaseModel):
    engine_id: str | None = None
    model: str | None = None
    spine: WritersRoomSpine | None = None
    max_editor_passes: int = Field(default=2, ge=0, le=4)
    deterministic_only: bool = False
    dry_run: bool = False
    pipeline_mode: Literal["auto", "standard", "full_4pass"] = "auto"
    run_cold_reader: bool = False
    fast_local: bool | None = None
    async_mode: bool = False


class WritersRoomStoryAuditRequest(BaseModel):
    use_llm: bool = True
    engine_id: str | None = None
    model: str | None = None
    fast_local: bool | None = None
    save: bool = True


class WritersRoomSpineRequest(BaseModel):
    engine_id: str | None = None
    model: str | None = None
    spine: WritersRoomSpine | None = None
    page_beats: list[PageCausalBeat] | None = None
    generate_with_llm: bool = True
    fast_local: bool | None = None
    dry_run: bool = False


@router.get(
    "/api/projects/{slug}/writers-room/slop-audit",
    response_model=WritersRoomSlopAuditResponse,
    response_model_by_alias=False,
)
def writers_room_slop_audit_endpoint(request: Request, slug: str) -> dict[str, Any]:
    """Run the deterministic Anti-Slop Dialogue Gate across the issue without mutating state."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "ok": True,
        "slug": clean_slug,
        "audit": audit_dialogue_slop(project),
    }


@router.get(
    "/api/projects/{slug}/writers-room/story-audit",
    response_model=WritersRoomStoryAuditResponse,
    response_model_by_alias=False,
)
def writers_room_story_audit_get_endpoint(request: Request, slug: str) -> dict[str, Any]:
    """Run deterministic Story Coherence audit + return persisted spine, beats, and latest Cold-Reader audit."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    det = audit_story_coherence(project)
    latest = project.latest_story_audit if isinstance(project.latest_story_audit, dict) else None
    saved_cr = latest.get("cold_reader") if isinstance(latest, dict) else None
    combined_score = int(det["coherence_score"])
    passed = bool(det["passed"])
    clarity_score: int | None = None
    naturalness_score: int | None = None
    if (
        isinstance(saved_cr, dict)
        and "error" not in saved_cr
        and isinstance(saved_cr.get("llm_score"), (int, float))
        and not isinstance(saved_cr.get("llm_score"), bool)
    ):
        llm_score = int(round(float(saved_cr["llm_score"])))
        if isinstance(saved_cr.get("clarity_score"), (int, float)) and not isinstance(
            saved_cr.get("clarity_score"), bool
        ):
            clarity_score = max(0, min(100, int(round(float(saved_cr["clarity_score"])))))
        if isinstance(saved_cr.get("naturalness_score"), (int, float)) and not isinstance(
            saved_cr.get("naturalness_score"), bool
        ):
            naturalness_score = max(0, min(100, int(round(float(saved_cr["naturalness_score"])))))
        combined_score = max(0, min(100, int(round(0.45 * int(det["coherence_score"]) + 0.55 * llm_score))))
        dual_ok = (clarity_score is None or clarity_score >= 78) and (
            naturalness_score is None or naturalness_score >= 78
        )
        passed = bool(combined_score >= 78 and bool(det["passed"]) and llm_score >= 75 and dual_ok)
    return {
        "ok": True,
        "slug": clean_slug,
        "used_llm": False,
        "engine_id": None,
        "model": None,
        "combined_score": combined_score,
        "clarity_score": clarity_score,
        "naturalness_score": naturalness_score,
        "passed": passed,
        "deterministic": det,
        "cold_reader": saved_cr,
        "story_spine": project.story_spine.model_dump(mode="json") if project.story_spine else None,
        "page_beats": [pb.model_dump(mode="json") for pb in (project.page_beats or [])],
    }


@router.post(
    "/api/projects/{slug}/writers-room/story-audit",
    response_model=WritersRoomStoryAuditResponse,
    response_model_by_alias=False,
)
def writers_room_story_audit_post_endpoint(
    request: Request,
    slug: str,
    body: WritersRoomStoryAuditRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Run deterministic Story Coherence + optional LLM Cold-Reader Blind Table Read."""
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    req = body or WritersRoomStoryAuditRequest()

    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    used_llm = False
    used_engine_id: str | None = None
    used_model: str | None = None
    llm_call = None

    if req.use_llm:
        selected_engine, writer_adapter = _resolve_writers_room_engine(
            config_manager,
            registry,
            project,
            req.engine_id,
        )
        if selected_engine is not None and writer_adapter is not None:
            used_llm = True
            used_engine_id = selected_engine.id
            used_model = req.model or selected_engine.default_model
            cr_fast_local = (
                bool(req.fast_local)
                if req.fast_local is not None
                else is_local_writer_engine(selected_engine)
            )

            def _cr_llm_call(system_prompt: str, user_prompt: str) -> str:
                nonlocal used_model
                clean_txt, model_out = call_writers_room_adapter_chat(
                    writer_adapter,
                    selected_engine,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=req.model,
                    temperature=0.25,
                    fast_local=cr_fast_local,
                    pass_kind="cold_reader",
                )
                if model_out:
                    used_model = model_out
                return clean_txt

            llm_call = _cr_llm_call

    try:
        audit_res = run_cold_reader_audit(project, llm_call=llm_call)
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Cold-Reader story audit writer engine error: {exc}",
        ) from exc

    if req.save:
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            fresh.latest_story_audit = {
                **audit_res,
                "used_llm": used_llm,
                "engine_id": used_engine_id,
                "model": used_model,
            }
            store.save_project(fresh)

    return {
        "ok": True,
        "slug": clean_slug,
        "used_llm": used_llm,
        "engine_id": used_engine_id,
        "model": used_model,
        "combined_score": int(audit_res["combined_score"]),
        "clarity_score": audit_res.get("clarity_score"),
        "naturalness_score": audit_res.get("naturalness_score"),
        "passed": bool(audit_res["passed"]),
        "deterministic": audit_res["deterministic"],
        "cold_reader": audit_res.get("cold_reader"),
        "story_spine": project.story_spine.model_dump(mode="json") if project.story_spine else None,
        "page_beats": [pb.model_dump(mode="json") for pb in (project.page_beats or [])],
    }


@router.post(
    "/api/projects/{slug}/writers-room/spine",
    response_model=WritersRoomSpineResponse,
    response_model_by_alias=False,
)
def writers_room_spine_endpoint(
    request: Request,
    slug: str,
    body: WritersRoomSpineRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Lock or LLM-synthesize a project's Story Spine (Pass 1) + Causal Beat Sheet (Pass 2)."""
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    req = body or WritersRoomSpineRequest()

    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    working = project.model_copy(deep=True)
    generated_by_llm = False
    used_engine_id: str | None = None
    used_model: str | None = None

    if req.spine is not None:
        working.story_spine = req.spine
    if req.page_beats is not None:
        working.page_beats = list(req.page_beats)

    needs_llm = req.generate_with_llm and (req.spine is None or req.page_beats is None)
    if needs_llm:
        selected_engine, writer_adapter = _resolve_writers_room_engine(
            config_manager,
            registry,
            working,
            req.engine_id,
        )
        if selected_engine is None or writer_adapter is None:
            if working.story_spine is None and not working.page_beats:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        "No enabled writer LLM engine is available to synthesize Story Spine. "
                        "Provide explicit spine/page_beats or configure a Writer engine."
                    ),
                )
        else:
            generated_by_llm = True
            used_engine_id = selected_engine.id
            used_model = req.model or selected_engine.default_model
            spine_fast_local = (
                bool(req.fast_local)
                if req.fast_local is not None
                else is_local_writer_engine(selected_engine)
            )

            def _spine_llm_call(system_prompt: str, user_prompt: str) -> str:
                nonlocal used_model
                clean_txt, model_out = call_writers_room_adapter_chat(
                    writer_adapter,
                    selected_engine,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=req.model,
                    temperature=0.35,
                    fast_local=spine_fast_local,
                    pass_kind="spine",
                )
                if model_out:
                    used_model = model_out
                return clean_txt

            try:
                plan_story_spine_and_beats_with_llm(
                    working,
                    llm_call=_spine_llm_call,
                    seed_spine=req.spine,
                    seed_page_beats=req.page_beats,
                )
            except CENTRALIZED_ALL_SUBCLASSES:
                raise
            except (RuntimeError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Writers' Room spine engine error: {exc}",
                ) from exc

    saved_payload: dict[str, Any] | None = None
    if not req.dry_run:
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            if working.story_spine is not None:
                fresh.story_spine = working.story_spine
            if working.page_beats:
                fresh.page_beats = list(working.page_beats)
            saved = store.save_project(fresh)
        saved_payload = saved.model_dump(mode="json")

    return {
        "ok": True,
        "slug": clean_slug,
        "generated_by_llm": generated_by_llm,
        "dry_run": req.dry_run,
        "engine_id": used_engine_id,
        "model": used_model,
        "story_spine": working.story_spine.model_dump(mode="json") if working.story_spine else None,
        "page_beats": [pb.model_dump(mode="json") for pb in (working.page_beats or [])],
        "project": saved_payload,
    }


def _resolve_writers_room_engine(
    config_manager: Any,
    registry: Any,
    project: Any,
    requested_engine_id: str | None,
) -> tuple[Any, Any]:
    cfg = config_manager.load()
    art_active = is_tiiny_art_mode_active()

    def _writer_pair(eng: Any) -> tuple[Any, Any] | None:
        if not eng or not eng.enabled or eng.role not in {"writer", "both"} or eng.adapter == "blueprint":
            return None
        adapter = registry.get_writer_adapter(eng.adapter)
        if adapter is None:
            return None
        return eng, adapter

    if requested_engine_id and requested_engine_id.strip():
        req_id = requested_engine_id.strip()
        cand = next((e for e in cfg.engines if e.id == req_id), None)
        pair = _writer_pair(cand)
        if pair is None:
            return None, None
        eng, adapter = pair
        if eng.adapter == "tiiny_ai" and art_active:
            raise TiinyBusyError(
                "Tiiny NPU is currently rendering art; wait for the art job to finish or pass deterministic_only=true."
            )
        return eng, adapter

    tiiny_blocked = False
    ordered_ids: list[str] = []
    if project.default_writer_engine_id:
        ordered_ids.append(project.default_writer_engine_id)
    candidates: list[tuple[Any, Any]] = []
    for eid in ordered_ids:
        cand = next((e for e in cfg.engines if e.id == eid), None)
        pair = _writer_pair(cand)
        if pair is not None:
            candidates.append(pair)
    for e in cfg.engines:
        if e.id in ordered_ids:
            continue
        pair = _writer_pair(e)
        if pair is not None:
            candidates.append(pair)

    for eng, adapter in candidates:
        if eng.adapter == "tiiny_ai" and art_active:
            tiiny_blocked = True
            continue
        return eng, adapter

    if tiiny_blocked:
        raise TiinyBusyError(
            "Tiiny NPU is currently rendering art; wait for the art job to finish or pass deterministic_only=true."
        )
    return None, None


@router.post(
    "/api/projects/{slug}/writers-room/rewrite",
    response_model=WritersRoomRewriteResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobQueuedResponse}},
)
def writers_room_rewrite_endpoint(
    request: Request,
    slug: str,
    body: WritersRoomRewriteRequest | None = Body(default=None),
) -> Any:
    """Rewrite dialogue, captions, and dynamic cross-gutter/breakout cues while preserving all panel art."""
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    registry = request.app.state.engine_registry
    req = body or WritersRoomRewriteRequest()

    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    selected_engine: Any = None
    writer_adapter: Any = None
    if not req.deterministic_only:
        selected_engine, writer_adapter = _resolve_writers_room_engine(
            config_manager,
            registry,
            project,
            req.engine_id,
        )
        if selected_engine is None or writer_adapter is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "No enabled writer LLM engine is available for Writers' Room rewrite. "
                    "Configure a Writer engine or pass deterministic_only=true."
                ),
            )

    def _execute_rewrite(
        *,
        progress_cb: Any | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        working = store.get_project(clean_slug).model_copy(deep=True)
        before_audit = audit_dialogue_slop(working)
        coherence_before = audit_story_coherence(working)
        coherence_after = coherence_before
        cold_reader_after: dict[str, Any] | None = None
        pipeline_mode_used = "deterministic" if req.deterministic_only else req.pipeline_mode
        passes_executed: list[str] = []
        used_engine_id: str | None = None
        used_model: str | None = None
        editor_passes_run = 0
        updated_slots = 0
        merged_splits = 0
        converted_leaks = 0

        if req.deterministic_only:
            det_res = deterministic_line_editor(working)
            after_audit = det_res["slop_audit"]
            coherence_after = audit_story_coherence(working)
            merged_splits = int(det_res.get("merged_ellipsis_splits") or 0)
            converted_leaks = int(det_res.get("converted_narrator_leaks") or 0)
            updated_slots = sum(len(p.slots) for p in working.pages)
            used_model = "deterministic-line-editor"
            passes_executed = ["deterministic_line_editor"]
        else:
            used_engine_id = selected_engine.id
            used_model = req.model or selected_engine.default_model
            rw_fast_local = (
                bool(req.fast_local)
                if req.fast_local is not None
                else (selected_engine.adapter == "tiiny_ai")
            )
            eff_max_editor_passes = req.max_editor_passes
            if (
                req.fast_local is None
                and rw_fast_local
                and "max_editor_passes" not in req.model_fields_set
            ):
                eff_max_editor_passes = 1

            def _llm_call(system_prompt: str, user_prompt: str) -> str:
                nonlocal used_model
                pkind: Literal["spine", "dialogue", "cold_reader"] = "dialogue"
                sys_head = system_prompt[:120].upper()
                if "COLD-READER" in sys_head:
                    pkind = "cold_reader"
                elif "PASS 1" in sys_head or "PASS 2" in sys_head:
                    pkind = "spine"
                clean_txt, model_out = call_writers_room_adapter_chat(
                    writer_adapter,
                    selected_engine,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=req.model,
                    temperature=0.25 if pkind == "cold_reader" else 0.45,
                    fast_local=rw_fast_local,
                    pass_kind=pkind,
                )
                if model_out:
                    used_model = model_out
                return clean_txt

            rw_res = rewrite_project_dialogue_with_llm(
                working,
                llm_call=_llm_call,
                spine=req.spine,
                max_editor_passes=eff_max_editor_passes,
                pipeline_mode=req.pipeline_mode,
                run_cold_reader=req.run_cold_reader,
                fast_local=bool(req.fast_local) if req.fast_local is not None else rw_fast_local,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
            before_audit = rw_res["before"]
            after_audit = rw_res["after"]
            coherence_before = rw_res.get("coherence_before") or coherence_before
            coherence_after = rw_res.get("coherence_after") or audit_story_coherence(working)
            cold_reader_after = rw_res.get("cold_reader_after")
            pipeline_mode_used = str(rw_res.get("pipeline_mode") or req.pipeline_mode)
            passes_executed = list(rw_res.get("passes_executed") or [])
            editor_passes_run = int(rw_res.get("editor_passes_run") or 0)
            updated_slots = int(rw_res.get("updated_slots") or 0)
            merged_splits = int(rw_res.get("merged_ellipsis_splits") or 0)
            converted_leaks = int(rw_res.get("converted_narrator_leaks") or 0)

        saved_project_payload: dict[str, Any] | None = None
        proposed_pages: list[dict[str, Any]] | None = None
        if req.dry_run:
            proposed_pages = summarize_writers_room_pages(working)
        else:
            with store.get_lock(clean_slug):
                fresh = store.get_project(clean_slug)
                work_by_num = {p.page_number: p for p in working.pages}
                for pg in fresh.pages:
                    wpg = work_by_num.get(pg.page_number)
                    if wpg is None:
                        continue
                    pg.dynamic_gutter_crossing = bool(wpg.dynamic_gutter_crossing)
                    for sid, sl in pg.slots.items():
                        wsl = wpg.slots.get(sid)
                        if wsl is None:
                            continue
                        # Strictly preserve all existing renders, locks, and visual chunks
                        sl.balloons = wsl.balloons
                        sl.captions = wsl.captions
                        sl.breakout_edges = list(wsl.breakout_edges)
                        sl.breakout_strength = float(wsl.breakout_strength)
                if working.story_spine is not None:
                    fresh.story_spine = working.story_spine
                if working.page_beats:
                    fresh.page_beats = list(working.page_beats)
                if working.latest_story_audit is not None:
                    fresh.latest_story_audit = working.latest_story_audit
                saved = store.save_project(fresh)
            after_audit = audit_dialogue_slop(saved)
            coherence_after = audit_story_coherence(saved)
            saved_project_payload = saved.model_dump(mode="json")

        return {
            "ok": True,
            "slug": clean_slug,
            "dry_run": req.dry_run,
            "deterministic_only": req.deterministic_only,
            "pipeline_mode": pipeline_mode_used,
            "fast_local": bool(
                req.fast_local
                if req.fast_local is not None
                else (selected_engine is not None and selected_engine.adapter == "tiiny_ai")
            ),
            "passes_executed": passes_executed,
            "engine_id": used_engine_id,
            "model": used_model,
            "editor_passes_run": editor_passes_run,
            "updated_slots": updated_slots,
            "merged_ellipsis_splits": merged_splits,
            "converted_narrator_leaks": converted_leaks,
            "before": before_audit,
            "after": after_audit,
            "coherence_before": coherence_before,
            "coherence_after": coherence_after,
            "cold_reader_after": cold_reader_after,
            "story_spine": working.story_spine.model_dump(mode="json") if working.story_spine else None,
            "page_beats": [pb.model_dump(mode="json") for pb in (working.page_beats or [])],
            "proposed_pages": proposed_pages,
            "project": saved_project_payload,
        }

    if req.async_mode:
        job_id = f"wrjob_{uuid4().hex[:10]}"
        jm = get_job_manager(request)
        engine_label = selected_engine.id if selected_engine is not None else "deterministic"

        def _rewrite_job(cancel_event: Any) -> dict[str, Any]:
            def _progress(pct: float, detail: str) -> None:
                jm.update_progress(
                    job_id,
                    progress_pct=pct,
                    stage="writers_room",
                    detail=detail,
                )

            return _execute_rewrite(progress_cb=_progress, cancel_event=cancel_event)

        jm.submit(
            job_id,
            meta={
                "kind": "writers_room_rewrite",
                "slug": clean_slug,
                "engine_id": engine_label,
                "stage": "writers_room",
                "detail": "Starting 4-Pass Writers' Room...",
            },
            fn=_rewrite_job,
            thread_name=f"panelpress-writers-room-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "engine_id": engine_label,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    try:
        return _execute_rewrite()
    except CENTRALIZED_ALL_SUBCLASSES:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Writers' Room rewrite returned invalid payload: {exc}",
        ) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Writers' Room writer engine error: {exc}",
        ) from exc

