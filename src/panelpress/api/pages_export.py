"""Page composition, 512x512 audit re-crop, 300 DPI Tankobon PDF, and continuity sheet endpoints."""

from __future__ import annotations

import copy
import threading
import time
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError, field_validator

from panelpress.adapters.blueprint import BlueprintAdapter, register_blueprint_adapter
from panelpress.adapters.cloud_image import RenderCancelledError
from panelpress.adapters.registry import EngineRegistry
from panelpress.api.responses import (
    ActiveRenderResponse,
    AsyncJobOrApprovalResponse,
    AsyncJobQueuedResponse,
    ExportAllIssueResponse,
    ExportCbzResponse,
    ExportContinuityResponse,
    ExportEpisodeReelResponse,
    ExportMotionComicResponse,
    ExportPdfResponse,
    ExportWebtoonResponse,
    IssueAutoPolishResponse,
    LetteringNudgeResponse,
    PageAutoPolishResponse,
    PageCompositeResponse,
    PageCriticResponse,
    SceneToneMatchResponse,
    SlotCropResponse,
    SlotsSwapResponse,
)
from panelpress.approval_gate import ApprovalRequiredError
from panelpress.compositor.export import (
    build_comic_info_xml,
    build_continuity_progression_sheet,
    export_project_cbz,
    export_project_pdf,
    export_project_webtoon,
    extract_512_audit_crop,
)
from panelpress.compositor.koma import render_koma_page
from panelpress.compositor.video_export import (
    MotionComicExportError,
    export_episode_reel_video,
    export_motion_comic_video,
    resolve_ffmpeg_binary,
)
from panelpress.jobs import get_job_manager
from panelpress.lettering_edit import (
    LetteringBaseUnavailableError,
    LetteringEditError,
    LetteringItemNotFoundError,
    aspect_warning_for,
    lettering_inputs_fingerprint,
    nudge_lettering_item,
    swap_slot_contents,
)
from panelpress.models import (
    CoverMeta,
    CropRequest,
    InpaintRequest,
    Page,
    PageSnapshot,
    ProjectState,
    Slot,
)
from panelpress.page_critic import (
    audit_composited_page,
    auto_polish_page_state,
    build_ocr_erase_mask_png,
    classify_polish_issue,
)
from panelpress.project_store import (
    ProjectNotFoundError,
    SlotNotFoundError,
    resolve_safe_repo_path,
    validate_slug,
)
from panelpress.scene_tone_service import match_scene_tones
from panelpress.sse import SSE_EVENT_TYPES
from panelpress.telemetry import log_studio_event
from panelpress.templates_meta import (
    KOMA_TEMPLATES,
    PAGE_H,
    PAGE_W,
    is_hidden_cover_inset_slot,
    resolve_template_id,
)

# Key under which composite_page stamps the cached page_composite_meta entry with the
# fingerprint of the composite it describes (see nudge_slot_lettering).
_META_FINGERPRINT_KEY = "_fingerprint"


def _composite_file_fingerprint(rel_path: str | None, path: Path | None) -> list[Any] | None:
    """``[rel_path, mtime_ns, size]`` of a composite file, or ``None`` if it is missing."""
    if not rel_path or path is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    return [rel_path, st.st_mtime_ns, st.st_size]


class PageCompositeBody(BaseModel):
    save_snapshot: bool = False
    scene_header: str | None = None
    music_theme: str | None = None
    cover_meta: CoverMeta | dict[str, Any] | None = None
    dynamic_gutter_crossing: bool | None = None
    slots: dict[str, dict[str, Any]] | None = None
    run_vlm_critic: bool = False

    @field_validator("music_theme", mode="before")
    @classmethod
    def _validate_composite_music_theme(cls, v: Any) -> str | None:
        from panelpress.score_synth import validate_page_music_theme

        return validate_page_music_theme(v)


class PageCriticBody(BaseModel):
    use_vlm: bool = True
    async_mode: bool = False


class PageAutoPolishBody(BaseModel):
    use_vlm: bool = False
    save_snapshot: bool = True
    heal_ocr_baked_text: bool = False
    ocr_heal_engine_id: str | None = None
    override_locked: bool = False
    async_mode: bool = False


class IssueAutoPolishBody(BaseModel):
    page_numbers: list[int] | None = Field(default=None, max_length=64)
    use_vlm: bool = False
    save_snapshot: bool = True
    heal_ocr_baked_text: bool = False
    ocr_heal_engine_id: str | None = None
    override_locked: bool = False
    async_mode: bool = False


class ExportAllIssueBody(BaseModel):
    page_numbers: list[int] | None = Field(default=None, max_length=64)
    # CBZ metadata
    series: str | None = None
    writer: str | None = None
    publisher: str | None = None
    # Webtoon options
    webtoon_width: int = Field(default=800, ge=640, le=1280)
    webtoon_slice_height: int = Field(default=1280, ge=640, le=2560)
    webtoon_mode: Literal["panels", "pages"] = "panels"
    include_covers: bool = True
    # Optional multimedia formats
    include_audio_drama: bool = False
    include_motion_comic: bool = False
    motion_aspect_ratio: Literal["landscape", "portrait", "square"] = "landscape"
    motion_fps: int = Field(default=24, ge=12, le=30)
    burn_subtitles: bool = False
    include_title_card: bool = True
    include_music: bool = True
    music_theme: str | None = None
    dynamic_page_scores: bool = True
    tts_engine_id: str | None = None
    stereo: bool = True
    async_mode: bool = False


class ActiveRenderBody(BaseModel):
    render_id: str
    page_number: int | None = None
    override_locked: bool = False


class SceneToneMatchBody(BaseModel):
    panels: list[str] | None = Field(default=None, max_length=64)
    page_number: int | None = Field(default=None, ge=1)
    include_adjacent: bool = True
    reference_panel: str | None = None
    strength: float = Field(default=0.85, ge=0.0, le=1.0)
    dry_run: bool = False
    include_locked: bool = False
    only_diverged: bool = True


class ExportPdfBody(BaseModel):
    page_numbers: list[int] | None = Field(default=None, max_length=64)


class ExportCbzBody(BaseModel):
    page_numbers: list[int] | None = Field(default=None, max_length=64)
    series: str | None = None
    writer: str | None = None
    publisher: str | None = None


class ExportWebtoonBody(BaseModel):
    page_numbers: list[int] | None = Field(default=None, max_length=64)
    width: int = 800
    slice_height: int = 1280
    gap_px: int = 28
    margin_px: int = 24
    background: str = "#FFFFFF"
    mode: str = "panels"
    include_covers: bool = True


class ExportMotionComicBody(BaseModel):
    aspect_ratio: Literal["landscape", "portrait", "square"] = "landscape"
    fps: int = Field(default=24, ge=12, le=30)
    burn_subtitles: bool = False
    spotlight_dim: float = Field(default=0.34, ge=0.0, le=0.7)
    ken_burns_zoom: float = Field(default=0.06, ge=0.0, le=0.18)
    sfx_shake: bool = True
    include_title_card: bool = False
    title_card_sec: float = Field(default=2.4, ge=0.0, le=6.0)
    voice_mode: Literal["cast", "single"] = "cast"
    include_sfx: bool = True
    include_ambient: bool = True
    include_music: bool = True
    voice_gain: float = Field(default=1.0, ge=0.0, le=2.0)
    sfx_gain: float = Field(default=0.78, ge=0.0, le=2.0)
    ambient_gain: float = Field(default=0.24, ge=0.0, le=1.0)
    music_gain: float = Field(default=0.46, ge=0.0, le=1.0)
    music_theme: str | None = None
    dynamic_page_scores: bool = True
    chapter_music_themes: dict[str, str] | None = None
    beat_gap_sec: float = Field(default=0.34, ge=0.05, le=2.0)
    synthesize_missing: bool = True
    engine_id: str | None = None
    stereo: bool = True
    reverb_amount: float = Field(default=0.18, ge=0.0, le=0.6)
    page_numbers: list[int] | None = Field(default=None, max_length=64)
    async_mode: bool = False


class ExportEpisodeReelBody(BaseModel):
    chapter_slugs: list[str] | None = Field(default=None, max_length=12)
    aspect_ratio: Literal["landscape", "portrait", "square"] = "landscape"
    fps: int = Field(default=24, ge=12, le=30)
    burn_subtitles: bool = False
    spotlight_dim: float = Field(default=0.34, ge=0.0, le=0.7)
    ken_burns_zoom: float = Field(default=0.06, ge=0.0, le=0.18)
    sfx_shake: bool = True
    include_chapter_bumpers: bool = True
    bumper_sec: float = Field(default=2.0, ge=0.8, le=5.0)
    voice_mode: Literal["cast", "single"] = "cast"
    include_sfx: bool = True
    include_ambient: bool = True
    include_music: bool = True
    voice_gain: float = Field(default=1.0, ge=0.0, le=2.0)
    sfx_gain: float = Field(default=0.78, ge=0.0, le=2.0)
    ambient_gain: float = Field(default=0.24, ge=0.0, le=1.0)
    music_gain: float = Field(default=0.46, ge=0.0, le=1.0)
    music_theme: str | None = None
    dynamic_page_scores: bool = True
    chapter_music_themes: dict[str, str] | None = None
    beat_gap_sec: float = Field(default=0.34, ge=0.05, le=2.0)
    synthesize_missing: bool = True
    engine_id: str | None = None
    stereo: bool = True
    reverb_amount: float = Field(default=0.18, ge=0.0, le=0.6)
    async_mode: bool = False


def register_adapters(registry: EngineRegistry) -> BlueprintAdapter:
    """Explicit registration hook for the full BlueprintAdapter."""
    return register_blueprint_adapter(registry)


def _ensure_blueprint_registered(request: Request) -> BlueprintAdapter:
    return register_blueprint_adapter(request.app.state.engine_registry)


router = APIRouter(
    tags=["pages_export"],
    dependencies=[Depends(_ensure_blueprint_registered)],
)


def _file_url(slug: str, rel_path: str, ts_ms: int) -> str:
    clean_rel = rel_path.lstrip("/")
    return f"/api/projects/{slug}/files/{clean_rel}?t={ts_ms}"


def _apply_page_updates(page: Page, req: PageCompositeBody) -> None:
    if req.scene_header is not None:
        page.scene_header = str(req.scene_header)

    if req.music_theme is not None:
        from panelpress.score_synth import validate_page_music_theme

        page.music_theme = validate_page_music_theme(req.music_theme)

    if req.dynamic_gutter_crossing is not None:
        page.dynamic_gutter_crossing = bool(req.dynamic_gutter_crossing)

    if req.cover_meta is not None:
        raw_cm = (
            req.cover_meta.model_dump(mode="python")
            if isinstance(req.cover_meta, CoverMeta)
            else dict(req.cover_meta)
        )
        base_cm = (
            page.cover_meta.model_dump(mode="python")
            if page.cover_meta
            else CoverMeta().model_dump(mode="python")
        )
        base_cm.update(raw_cm)
        page.cover_meta = CoverMeta.model_validate(base_cm)

    if req.slots is not None:
        for sid, slot_patch in req.slots.items():
            if sid not in page.slots:
                raise SlotNotFoundError(
                    f"Slot {sid!r} not found on page {page.page_number}"
                )
            if not isinstance(slot_patch, dict):
                raise ValueError(f"Slot patch for {sid!r} must be an object")
            cur = page.slots[sid].model_dump(mode="python")
            for k, v in slot_patch.items():
                if k in {"slot_id", "panel_id"}:
                    continue
                cur[k] = v
            page.slots[sid] = Slot.model_validate(cur)


def _count_rendered_slots(project: ProjectState, pdir: Path) -> tuple[int, int]:
    total_slots = 0
    rendered_count = 0
    panels_dir = pdir / "panels"
    for page in project.pages:
        slot_ids = KOMA_TEMPLATES[page.template_id]["slot_ids"]
        for sid in slot_ids:
            if is_hidden_cover_inset_slot(page, sid):
                continue
            slot = page.slots.get(sid)
            if slot is None:
                continue
            total_slots += 1
            active_render = None
            if slot.active_render_id:
                active_render = next(
                    (r for r in slot.renders if r.render_id == slot.active_render_id),
                    None,
                )
            if active_render is None and slot.renders:
                active_render = slot.renders[-1]

            found = False
            if active_render is not None and active_render.image_path:
                safe = resolve_safe_repo_path(active_render.image_path, pdir)
                if safe is not None and safe.is_file():
                    found = True
            if not found and slot.panel_id:
                fallback = panels_dir / f"panel_{slot.panel_id}.png"
                if fallback.is_file():
                    found = True
            if found:
                rendered_count += 1
    return total_slots, rendered_count


@router.post(
    "/api/projects/{slug}/pages/{n}/composite",
    response_model=PageCompositeResponse,
    response_model_by_alias=False,
)
def composite_page(
    request: Request,
    slug: str,
    n: int,
    body: PageCompositeBody | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus
    req = body or PageCompositeBody()

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    meta_out: dict[str, Any] = {}
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)

        if n < 1 or n > len(project.pages):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {n} not found in project {clean_slug!r}",
            )

        working = project.model_copy(deep=True)
        target_page = working.pages[n - 1]
        try:
            _apply_page_updates(target_page, req)
            if req.save_snapshot:
                snap = PageSnapshot(
                    reason="manual",
                    template_id=target_page.template_id,
                    scene_header=target_page.scene_header,
                    cover_meta=copy.deepcopy(target_page.cover_meta),
                    slots=copy.deepcopy(target_page.slots),
                )
                target_page.snapshots = (target_page.snapshots + [snap])[-20:]
            validated = ProjectState.model_validate(working.model_dump(mode="python"))
        except (ValidationError, SlotNotFoundError):
            raise
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        pdir = store.project_dir(clean_slug)
        page_to_render = validated.pages[n - 1]
        page_out = pdir / "pages" / f"page_{n:03d}.png"
        try:
            render_koma_page(
                page_to_render,
                str(page_out),
                comic_title=validated.title,
                project_root=pdir,
                metadata_out=meta_out,
                dialogue_font=validated.dialogue_font,
                sfx_font=validated.sfx_font,
                title_font=validated.title_font,
                render_mode=validated.render_mode,
                reading_direction=validated.reading_direction,
                page_chrome=validated.page_chrome,
                harmonize_tones=validated.tone_harmonization,
                cast_names={cid: m.name for cid, m in validated.cast.items()},
            )
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Corrupt or unreadable panel image during composite: {exc}",
            ) from exc
        rel_composite = f"pages/{page_out.name}"
        page_to_render.composite_path = rel_composite

        meta_cache = getattr(request.app.state, "page_composite_meta", None)
        if not isinstance(meta_cache, dict):
            meta_cache = {}
            request.app.state.page_composite_meta = meta_cache
        cached_meta = dict(meta_out)
        # Fingerprint what this metadata describes so relative nudges can refuse a stale base.
        cached_meta[_META_FINGERPRINT_KEY] = {
            "composite": _composite_file_fingerprint(rel_composite, page_out),
            "inputs": lettering_inputs_fingerprint(page_to_render),
        }
        meta_cache[(clean_slug, n)] = cached_meta

        adjacent_page = (
            validated.pages[n - 2]
            if n > 1
            else (validated.pages[1] if len(validated.pages) > 1 else None)
        )
        critic_report = audit_composited_page(
            page_to_render,
            page_out,
            meta_out,
            adjacent_page=adjacent_page,
            project=validated,
            project_dir=pdir,
            use_vlm=False,
        )
        page_to_render.critic_report = critic_report
        saved = store.save_project(validated)
        updated_page = saved.pages[n - 1]
        page_snap = updated_page.model_copy(deep=True)
        proj_snap = saved.model_copy(deep=True)
        adj_snap = adjacent_page.model_copy(deep=True) if adjacent_page is not None else None

    if req.run_vlm_critic:
        critic_report = audit_composited_page(
            page_snap,
            page_out,
            meta_out,
            adjacent_page=adj_snap,
            project=proj_snap,
            project_dir=pdir,
            config_manager=getattr(request.app.state, "config_manager", None),
            engine_registry=getattr(request.app.state, "engine_registry", None),
            use_vlm=True,
        )
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            if 1 <= n <= len(fresh.pages):
                fresh.pages[n - 1].critic_report = critic_report
                saved = store.save_project(fresh)
                updated_page = saved.pages[n - 1]

    composite_url = _file_url(clean_slug, rel_composite, ts_ms)
    sse_bus.publish(
        clean_slug,
        "page.composited",
        {
            "page_number": n,
            "composite_url": composite_url,
            "updated_at": saved.updated_at,
        },
    )

    return {
        "ok": True,
        "page_number": n,
        "composite_path": rel_composite,
        "composite_url": composite_url,
        "page_url": composite_url,
        "panel_count": int(meta_out.get("panel_count", 0)),
        "panel_lettering": list(meta_out.get("panel_lettering", [])),
        "critic_report": critic_report.model_dump(mode="json"),
        "page": updated_page.model_dump(mode="json"),
    }


PAGE_CRITIC_ENGINE_ID = "page_critic"


def _persist_page_critic(
    store: Any,
    sse_bus: Any,
    clean_slug: str,
    n: int,
    report: Any,
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Save a finished critic report on page ``n``, publish SSE, and build the response dict.

    Shared by the synchronous endpoint and the async job worker. When ``cancel_event`` is
    set before the save, nothing is persisted and ``RenderCancelledError`` is raised.
    """
    with store.get_lock(clean_slug):
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError("Page critic job cancelled before saving report")
        fresh = store.get_project(clean_slug)
        if n < 1 or n > len(fresh.pages):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {n} not found in project {clean_slug!r}",
            )
        fresh.pages[n - 1].critic_report = report
        saved = store.save_project(fresh)
        saved_page = saved.pages[n - 1]

    if "page.critic_completed" in SSE_EVENT_TYPES:
        sse_bus.publish(
            clean_slug,
            "page.critic_completed",
            {
                "page_number": n,
                "passed": report.passed,
                "score": report.score,
                "mode": report.mode,
                "updated_at": saved.updated_at,
            },
        )

    return {
        "ok": True,
        "page_number": n,
        "critic_report": report.model_dump(mode="json"),
        "page": saved_page.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/pages/{n}/critic",
    response_model=PageCriticResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobQueuedResponse}},
)
def run_page_critic_endpoint(
    request: Request,
    slug: str,
    n: int,
    body: PageCriticBody | None = Body(default=None),
) -> Any:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus
    req = body or PageCriticBody()

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)

        if n < 1 or n > len(project.pages):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {n} not found in project {clean_slug!r}",
            )

        pdir = store.project_dir(clean_slug)
        target_page = project.pages[n - 1]
        if target_page.composite_path:
            page_img_path = resolve_safe_repo_path(target_page.composite_path, pdir)
        else:
            page_img_path = resolve_safe_repo_path(f"pages/page_{n:03d}.png", pdir)
        if page_img_path is None or not page_img_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {n} composite image not found; composite the page first",
            )

        page_snap = target_page.model_copy(deep=True)
        proj_snap = project.model_copy(deep=True)
        adj_snap = (
            project.pages[n - 2].model_copy(deep=True)
            if n > 1
            else (project.pages[1].model_copy(deep=True) if len(project.pages) > 1 else None)
        )
        meta_cache = getattr(request.app.state, "page_composite_meta", None)
        meta_out = (
            dict(meta_cache.get((clean_slug, n), {}))
            if isinstance(meta_cache, dict)
            else {}
        )

    # Bind app-state dependencies eagerly so the async worker never touches the
    # Request object after the response has been sent.
    config_manager = getattr(request.app.state, "config_manager", None)
    engine_registry = getattr(request.app.state, "engine_registry", None)
    use_vlm = req.use_vlm

    def _run_audit() -> Any:
        # Run critic (including any online VLM call) OUTSIDE store.get_lock(clean_slug)
        return audit_composited_page(
            page_snap,
            page_img_path,
            meta_out,
            adjacent_page=adj_snap,
            project=proj_snap,
            project_dir=pdir,
            config_manager=config_manager,
            engine_registry=engine_registry,
            use_vlm=use_vlm,
        )

    if req.async_mode:
        job_id = f"pcjob_{uuid4().hex[:10]}"

        def _critic_job(cancel_event: threading.Event) -> dict[str, Any]:
            report = _run_audit()
            return _persist_page_critic(
                store, sse_bus, clean_slug, n, report, cancel_event=cancel_event
            )

        get_job_manager(request).submit(
            job_id,
            meta={
                "kind": "page_critic",
                "slug": clean_slug,
                "page_number": n,
                "engine_id": PAGE_CRITIC_ENGINE_ID,
            },
            fn=_critic_job,
            thread_name=f"panelpress-critic-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "page_number": n,
                "engine_id": PAGE_CRITIC_ENGINE_ID,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    return _persist_page_critic(store, sse_bus, clean_slug, n, _run_audit())


def _execute_auto_polish_page(
    *,
    app_state: Any,
    clean_slug: str,
    n: int,
    req: PageAutoPolishBody,
    render_service: Any | None = None,
    cancel_event: Any | None = None,
    progress_cb: Any | None = None,
    on_engine_start: Any | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    store = app_state.project_store
    sse_bus = app_state.sse_bus
    cfg_mgr = getattr(app_state, "config_manager", None)
    eng_reg = getattr(app_state, "engine_registry", None)
    ts_ms = int(time.time() * 1000)
    ocr_fixes_applied: list[dict[str, Any]] = []
    pre_heal_snapshot_id: str | None = None
    pre_heal_score: int | None = None

    def _emit_prog(pct: float, stage: str, detail: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb({"progress_pct": pct, "stage": stage, "detail": detail})
            except Exception:
                pass

    def _check_cancel(msg: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError(msg)

    _check_cancel("Auto-polish cancelled before start")

    if req.heal_ocr_baked_text:
        from panelpress.model_registry import resolve_model_capability
        from panelpress.models import SlotQaRequest
        from panelpress.qa_service import _run_panel_ocr_audit, autofix_slot_from_qa, run_slot_qa
        from panelpress.render_service import RenderService, is_video_model_name

        r_svc = render_service
        if r_svc is None:
            r_svc = getattr(app_state, "render_service", None)
            if not isinstance(r_svc, RenderService):
                r_svc = RenderService(
                    config_manager=cfg_mgr,
                    project_store=store,
                    sse_bus=sse_bus,
                    engine_registry=eng_reg,
                )
                app_state.render_service = r_svc

        with store.get_lock(clean_slug):
            init_proj = store.get_project(clean_slug)
            if n < 1 or n > len(init_proj.pages):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Page {n} not found in project {clean_slug!r}",
                )
            init_page = init_proj.pages[n - 1]
            pdir_ocr = store.project_dir(clean_slug)
            pre_page_out = pdir_ocr / "pages" / f"page_{n:03d}.png"
            pre_meta: dict[str, Any] = {}
            try:
                render_koma_page(
                    init_page,
                    str(pre_page_out),
                    comic_title=init_proj.title,
                    project_root=pdir_ocr,
                    metadata_out=pre_meta,
                    dialogue_font=init_proj.dialogue_font,
                    sfx_font=init_proj.sfx_font,
                    title_font=init_proj.title_font,
                    render_mode=init_proj.render_mode,
                    reading_direction=init_proj.reading_direction,
                    page_chrome=init_proj.page_chrome,
                    harmonize_tones=init_proj.tone_harmonization,
                    cast_names={cid: m.name for cid, m in init_proj.cast.items()},
                )
                adj_init = (
                    init_proj.pages[n - 2]
                    if n > 1
                    else (init_proj.pages[1] if len(init_proj.pages) > 1 else None)
                )
                pre_rep = audit_composited_page(
                    init_page,
                    pre_page_out,
                    pre_meta,
                    adjacent_page=adj_init,
                    project=init_proj,
                    project_dir=pdir_ocr,
                    use_vlm=False,
                )
                pre_heal_score = int(pre_rep.score)
            except Exception:
                pre_heal_score = None

            slot_targets: list[tuple[str, Slot, Path, Any]] = []
            for sid_k, sl_obj in sorted(init_page.slots.items()):
                if is_hidden_cover_inset_slot(init_page, sid_k):
                    continue
                act_r = next(
                    (r for r in sl_obj.renders if r.render_id == sl_obj.active_render_id),
                    sl_obj.renders[-1] if sl_obj.renders else None,
                )
                if act_r is None or act_r.model == "blueprint-grid-v1":
                    continue
                img_p = resolve_safe_repo_path(act_r.image_path, pdir_ocr)
                if img_p is not None and img_p.is_file():
                    slot_targets.append((sid_k, sl_obj.model_copy(deep=True), img_p, act_r.model_copy(deep=True)))

        total_ocr_targets = max(1, len(slot_targets))
        for idx_t, (sid_k, sl_snap, img_p, act_r) in enumerate(slot_targets):
            _check_cancel("Auto-polish cancelled during OCR scan")
            _emit_prog(
                10.0 + (idx_t / float(total_ocr_targets)) * 55.0,
                "ocr_heal",
                f"Checking OCR baked text on slot {sid_k} ({idx_t + 1}/{len(slot_targets)})",
            )
            if (sl_snap.locked or sl_snap.approval_state == "approved") and not req.override_locked:
                continue
            qa_r = act_r.qa_report
            has_baked = bool(
                qa_r is not None
                and (
                    getattr(qa_r, "ocr_baked_text_detected", False)
                    or "baked_subtitle_ocr" in (qa_r.defects or [])
                    or "baked_text_ocr" in (qa_r.defects or [])
                )
            )
            ocr_boxes: list[Any] = list(getattr(qa_r, "ocr_boxes", None) or []) if qa_r else []
            ocr_texts: list[str] = list(getattr(qa_r, "ocr_detected_texts", None) or []) if qa_r else []

            if (qa_r is None or getattr(qa_r, "ocr_model", None) is None) and cfg_mgr and eng_reg:
                try:
                    ocr_scan = _run_panel_ocr_audit(
                        image_path=img_p,
                        slot=sl_snap,
                        config_manager=cfg_mgr,
                        engine_registry=eng_reg,
                        style_preset=init_proj.style_preset,
                    )
                    if ocr_scan.get("ran") and (
                        ocr_scan.get("has_bottom_subtitle") or ocr_scan.get("has_baked_text")
                    ):
                        has_baked = True
                        ocr_boxes = list(ocr_scan.get("boxes") or [])
                        ocr_texts = list(ocr_scan.get("detected_texts") or [])
                except Exception:
                    pass

            if not has_baked:
                continue

            if pre_heal_score is not None and (qa_r is None or not getattr(qa_r, "ocr_baked_text_detected", False)):
                pre_heal_score = max(0, pre_heal_score - 8)

            if req.save_snapshot and pre_heal_snapshot_id is None:
                with store.get_lock(clean_slug):
                    sp_proj = store.get_project(clean_slug)
                    sp_page = sp_proj.pages[n - 1]
                    pre_snap = PageSnapshot(
                        reason="auto_polish",
                        template_id=sp_page.template_id,
                        scene_header=sp_page.scene_header,
                        cover_meta=copy.deepcopy(sp_page.cover_meta),
                        slots=copy.deepcopy(sp_page.slots),
                    )
                    sp_page.snapshots = (sp_page.snapshots + [pre_snap])[-20:]
                    store.save_project(sp_proj)
                    pre_heal_snapshot_id = pre_snap.snapshot_id

            # Prefer the active render's fast inpaint-capable model when targeting the same engine
            preferred_inpaint_model: str | None = None
            target_heal_engine_id = req.ocr_heal_engine_id
            if (
                not sl_snap.model
                and act_r.model
                and act_r.model != "blueprint-grid-v1"
                and not is_video_model_name(act_r.model)
                and (target_heal_engine_id is None or target_heal_engine_id == act_r.engine_id)
            ):
                cap = resolve_model_capability(act_r.model)
                if cap is None or cap.supports_inpaint:
                    preferred_inpaint_model = act_r.model

            if on_engine_start is not None:
                try:
                    cur_p = store.get_project(clean_slug)
                    eng_obj, _ = r_svc._resolve_engine(target_heal_engine_id, sl_snap, cur_p)
                    on_engine_start(eng_obj.id, eng_obj.adapter)
                except Exception:
                    pass

            healed_via_inpaint = False
            if ocr_boxes:
                try:
                    mask_rel = f"masks/ocr_erase_{sid_k}_{ts_ms}.png"
                    mask_out = pdir_ocr / mask_rel
                    mask_meta = build_ocr_erase_mask_png(img_p, ocr_boxes, mask_out)
                    if mask_meta.get("inpaint_viable"):
                        inp_req = InpaintRequest(
                            page_number=n,
                            mask_path=mask_rel,
                            prompt=(
                                "Seamless clean comic illustration restoration matching surrounding artwork, "
                                "lighting, colors, and brushwork; completely text-free with zero subtitles or lettering."
                            ),
                            negative_prompt=(
                                "subtitles, anime subtitles, english text, japanese text, bottom caption, "
                                "garbled text, speech bubble, watermark, signature, letters"
                            ),
                            strength=0.82,
                            engine_id=target_heal_engine_id,
                            model=preferred_inpaint_model,
                            job_id=job_id,
                            override_locked=req.override_locked,
                            auto_align=True,
                            async_mode=False,
                        )
                        inp_res = r_svc.inpaint_slot(
                            clean_slug, sid_k, inp_req, cancel_event=cancel_event
                        )
                        new_rid = str((inp_res.get("render") or {}).get("render_id") or "")
                        still_baked = False
                        if new_rid and cfg_mgr and eng_reg:
                            qa_after = run_slot_qa(
                                slug=clean_slug,
                                slot_id_or_panel_id=sid_k,
                                req=SlotQaRequest(
                                    page_number=n,
                                    render_id=new_rid,
                                    use_vlm=False,
                                    auto_reroll=False,
                                ),
                                config_manager=cfg_mgr,
                                project_store=store,
                                engine_registry=eng_reg,
                                render_service=r_svc,
                            )
                            still_baked = bool(
                                (qa_after.get("qa_report") or {}).get("ocr_baked_text_detected", False)
                            )
                        if not still_baked and new_rid:
                            healed_via_inpaint = True
                            ocr_fixes_applied.append(
                                {
                                    "slot_id": sid_k,
                                    "action": "heal_baked_text_inpaint",
                                    "before": {"render_id": act_r.render_id, "ocr_texts": ocr_texts[:4]},
                                    "after": {
                                        "render_id": new_rid,
                                        "mask_path": mask_rel,
                                        "model": (inp_res.get("render") or {}).get("model"),
                                        "coverage_ratio": mask_meta["coverage_ratio"],
                                    },
                                    "reason": "Erased OCR-detected baked text/subtitles via targeted Directive-5 inpaint mask.",
                                }
                            )
                        elif new_rid:
                            # Roll back failed inpaint so it never stays active or poisons fallback reroll
                            with store.get_lock(clean_slug):
                                rb_proj = store.get_project(clean_slug)
                                rb_slot = rb_proj.pages[n - 1].slots[sid_k]
                                if any(r.render_id == act_r.render_id for r in rb_slot.renders):
                                    rb_slot.active_render_id = act_r.render_id
                                    store.save_project(rb_proj)
                except (ApprovalRequiredError, RenderCancelledError):
                    raise
                except Exception:
                    healed_via_inpaint = False

            if not healed_via_inpaint and cfg_mgr and eng_reg:
                _check_cancel("Auto-polish cancelled before OCR reroll fallback")
                try:
                    af_res = autofix_slot_from_qa(
                        slug=clean_slug,
                        slot_id_or_panel_id=sid_k,
                        page_number=n,
                        engine_id=target_heal_engine_id,
                        override_locked=req.override_locked,
                        config_manager=cfg_mgr,
                        project_store=store,
                        engine_registry=eng_reg,
                        render_service=r_svc,
                    )
                    if af_res.get("kept_candidate"):
                        ocr_fixes_applied.append(
                            {
                                "slot_id": sid_k,
                                "action": "heal_baked_text_reroll",
                                "before": {"render_id": act_r.render_id, "ocr_texts": ocr_texts[:4]},
                                "after": {
                                    "render_id": af_res.get("final_render_id"),
                                    "applied": list(af_res.get("applied_fixes") or []),
                                },
                                "reason": "Re-rolled panel with anti-subtitle prompt guards after OCR detected baked text.",
                            }
                        )
                except (ApprovalRequiredError, RenderCancelledError):
                    raise
                except Exception:
                    pass

    _check_cancel("Auto-polish cancelled before lettering polish")
    _emit_prog(72.0, "lettering_polish", f"Polishing lettering, bounds & SFX on page {n}")

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        if n < 1 or n > len(project.pages):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {n} not found in project {clean_slug!r}",
            )
        pdir = store.project_dir(clean_slug)
        working = project.model_copy(deep=True)
        target_page = working.pages[n - 1]
        page_out = pdir / "pages" / f"page_{n:03d}.png"
        meta_before: dict[str, Any] = {}
        try:
            render_koma_page(
                target_page,
                str(page_out),
                comic_title=working.title,
                project_root=pdir,
                metadata_out=meta_before,
                dialogue_font=working.dialogue_font,
                sfx_font=working.sfx_font,
                title_font=working.title_font,
                render_mode=working.render_mode,
                reading_direction=working.reading_direction,
                page_chrome=working.page_chrome,
                harmonize_tones=working.tone_harmonization,
                cast_names={cid: m.name for cid, m in working.cast.items()},
            )
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Corrupt or unreadable panel image during auto-polish: {exc}",
            ) from exc

        adjacent_page = (
            working.pages[n - 2]
            if n > 1
            else (working.pages[1] if len(working.pages) > 1 else None)
        )
        before_report = audit_composited_page(
            target_page,
            page_out,
            meta_before,
            adjacent_page=adjacent_page,
            project=working,
            project_dir=pdir,
            use_vlm=False,
        )
        prev_report = (
            target_page.critic_report.model_copy(deep=True)
            if target_page.critic_report is not None
            else None
        )
        # Preserve any existing VLM issues already persisted on the page so auto-polish heals them too
        combined_issues = list(before_report.issues)
        if prev_report and prev_report.issues:
            seen_keys = {(i.code, i.slot_id, i.message) for i in combined_issues}
            for prev_iss in prev_report.issues:
                key = (prev_iss.code, prev_iss.slot_id, prev_iss.message)
                if key not in seen_keys:
                    combined_issues.append(prev_iss)
                    seen_keys.add(key)
        seed_report = before_report.model_copy(update={"issues": combined_issues})
        score_candidates = [int(before_report.score)]
        if prev_report is not None:
            score_candidates.append(int(prev_report.score))
        if pre_heal_score is not None:
            score_candidates.append(int(pre_heal_score))
        before_score = min(score_candidates)

        snapshot_id: str | None = pre_heal_snapshot_id
        snap_candidate = PageSnapshot(
            reason="auto_polish",
            template_id=target_page.template_id,
            scene_header=target_page.scene_header,
            cover_meta=copy.deepcopy(target_page.cover_meta),
            slots=copy.deepcopy(target_page.slots),
        )
        lettering_fixes = auto_polish_page_state(target_page, seed_report)
        fixes_applied = ocr_fixes_applied + lettering_fixes
        if lettering_fixes and req.save_snapshot and snapshot_id is None:
            target_page.snapshots = (target_page.snapshots + [snap_candidate])[-20:]
            snapshot_id = snap_candidate.snapshot_id

        meta_after: dict[str, Any] = meta_before
        if fixes_applied:
            meta_after = {}
            render_koma_page(
                target_page,
                str(page_out),
                comic_title=working.title,
                project_root=pdir,
                metadata_out=meta_after,
                dialogue_font=working.dialogue_font,
                sfx_font=working.sfx_font,
                title_font=working.title_font,
                render_mode=working.render_mode,
                reading_direction=working.reading_direction,
                page_chrome=working.page_chrome,
                harmonize_tones=working.tone_harmonization,
                cast_names={cid: m.name for cid, m in working.cast.items()},
            )

        rel_composite = f"pages/{page_out.name}"
        target_page.composite_path = rel_composite
        meta_cache = getattr(app_state, "page_composite_meta", None)
        if not isinstance(meta_cache, dict):
            meta_cache = {}
            app_state.page_composite_meta = meta_cache
        meta_cache[(clean_slug, n)] = dict(meta_after)

        after_report = audit_composited_page(
            target_page,
            page_out,
            meta_after,
            adjacent_page=adjacent_page,
            project=working,
            project_dir=pdir,
            use_vlm=False,
        )
        # Never erase unresolved VLM visual issues when running fast deterministic polish (use_vlm=False)
        if not req.use_vlm and prev_report is not None and prev_report.mode == "vlm_hybrid":
            if not fixes_applied:
                after_report = prev_report
            else:
                fixed_balloon_slots = {
                    str(f.get("slot_id") or "")
                    for f in fixes_applied
                    if f.get("action") in ("reset_balloon_auto_layout", "relocate_balloon_away_from_face")
                    and f.get("slot_id")
                }
                fixed_sfx_slots = {
                    str(f.get("slot_id") or "")
                    for f in fixes_applied
                    if f.get("action") in ("canonicalize_sfx", "clamp_sfx_safe_bounds")
                    and f.get("slot_id")
                }
                fixed_caption_slots = {
                    str(f.get("slot_id") or "")
                    for f in fixes_applied
                    if f.get("action") == "reset_caption_auto_layout"
                    and f.get("slot_id")
                }
                carried_issues = list(after_report.issues)
                seen_after = {(i.code, i.slot_id, i.message) for i in carried_issues}
                carried_vlm_count = 0
                carried_consistency_drift = False
                for prev_iss in prev_report.issues or []:
                    if (prev_iss.details or {}).get("source") != "vlm_hybrid":
                        continue
                    cat = classify_polish_issue(prev_iss)
                    sid = str(prev_iss.slot_id or "").strip()
                    addressed = (
                        (cat == "balloon" and ((sid in fixed_balloon_slots) if sid else bool(fixed_balloon_slots)))
                        or (cat in ("sfx_spell", "sfx_bounds") and ((sid in fixed_sfx_slots) if sid else bool(fixed_sfx_slots)))
                        or (cat == "caption" and ((sid in fixed_caption_slots) if sid else bool(fixed_caption_slots)))
                    )
                    if addressed:
                        continue
                    key = (prev_iss.code, prev_iss.slot_id, prev_iss.message)
                    if key not in seen_after:
                        carried_issues.append(prev_iss)
                        seen_after.add(key)
                        carried_vlm_count += 1
                        if prev_iss.code == "cross_panel_consistency_drift":
                            carried_consistency_drift = True
                if carried_vlm_count > 0:
                    err_cnt = sum(1 for i in carried_issues if i.severity == "error")
                    warn_cnt = sum(1 for i in carried_issues if i.severity != "error")
                    re_score = max(0, min(100, 100 - err_cnt * 18 - warn_cnt * 8))
                    re_cons_ok = after_report.cross_panel_consistency_ok and (not carried_consistency_drift)
                    re_passed = (
                        after_report.balloon_face_ok
                        and after_report.tail_starburst_bounds_ok
                        and after_report.reading_order_ok
                        and after_report.sfx_spelling_ok
                        and re_cons_ok
                        and err_cnt == 0
                    )
                    after_report = after_report.model_copy(
                        update={
                            "mode": "vlm_hybrid",
                            "vlm_model": prev_report.vlm_model,
                            "issues": carried_issues,
                            "score": re_score,
                            "cross_panel_consistency_ok": re_cons_ok,
                            "passed": re_passed,
                            "notes": (
                                f"{after_report.notes} Preserved {carried_vlm_count} unresolved VLM issue(s); "
                                "re-run Page Critic with VLM to confirm full visual resolution."
                            ).strip(),
                        }
                    )
        target_page.critic_report = after_report
        saved = store.save_project(working)
        updated_page = saved.pages[n - 1]
        page_snap = updated_page.model_copy(deep=True)
        proj_snap = saved.model_copy(deep=True)
        adj_snap = adjacent_page.model_copy(deep=True) if adjacent_page is not None else None

    if req.use_vlm:
        _check_cancel("Auto-polish cancelled before VLM verification")
        _emit_prog(88.0, "vlm_critic", f"Running VLM Page Critic verification on page {n}")
        after_report = audit_composited_page(
            page_snap,
            page_out,
            meta_after,
            adjacent_page=adj_snap,
            project=proj_snap,
            project_dir=pdir,
            config_manager=cfg_mgr,
            engine_registry=eng_reg,
            use_vlm=True,
        )
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            if 1 <= n <= len(fresh.pages):
                fresh.pages[n - 1].critic_report = after_report
                saved = store.save_project(fresh)
                updated_page = saved.pages[n - 1]

    composite_url = _file_url(clean_slug, rel_composite, ts_ms)
    sse_bus.publish(
        clean_slug,
        "page.composited",
        {
            "page_number": n,
            "composite_url": composite_url,
            "updated_at": saved.updated_at,
        },
    )
    _emit_prog(100.0, "completed", f"Auto-polish complete (score {before_score} -> {int(after_report.score)})")
    return {
        "ok": True,
        "page_number": n,
        "before_score": before_score,
        "after_score": int(after_report.score),
        "fixes_applied": fixes_applied,
        "snapshot_id": snapshot_id,
        "composite_path": rel_composite,
        "composite_url": composite_url,
        "critic_report": after_report.model_dump(mode="json"),
        "page": updated_page.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/pages/{n}/auto-polish",
    response_model=PageAutoPolishResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def auto_polish_page_endpoint(
    request: Request,
    slug: str,
    n: int,
    body: PageAutoPolishBody | None = Body(default=None),
) -> Any:
    req = body or PageAutoPolishBody()

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    if req.async_mode:
        store = request.app.state.project_store
        project = store.get_project(clean_slug)
        if n < 1 or n > len(project.pages):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {n} not found in project {clean_slug!r}",
            )
        job_id = f"pjob_{uuid4().hex[:10]}"
        mgr = get_job_manager(request)
        sync_req = req.model_copy(update={"async_mode": False})
        app_state = request.app.state

        def _run_polish(cancel_event: Any) -> dict[str, Any]:
            def _on_prog(prog: dict[str, Any]) -> None:
                mgr.update_progress(
                    job_id,
                    progress_pct=prog.get("progress_pct"),
                    stage=prog.get("stage"),
                    detail=prog.get("detail"),
                )

            def _on_eng_start(eng_id: str, adp_type: str) -> None:
                mgr.set_active_engine(job_id, engine_id=eng_id, adapter_type=adp_type)

            return _execute_auto_polish_page(
                app_state=app_state,
                clean_slug=clean_slug,
                n=n,
                req=sync_req,
                cancel_event=cancel_event,
                progress_cb=_on_prog,
                on_engine_start=_on_eng_start,
                job_id=job_id,
            )

        mgr.submit(
            job_id,
            meta={
                "kind": "auto_polish",
                "slug": clean_slug,
                "page_number": n,
                "stage": "queued",
                "detail": f"Queued auto-polish on page {n}",
            },
            fn=_run_polish,
            thread_name=f"panelpress-polish-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "page_number": n,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    return _execute_auto_polish_page(
        app_state=request.app.state,
        clean_slug=clean_slug,
        n=n,
        req=req,
    )


def _execute_auto_polish_issue(
    *,
    app_state: Any,
    clean_slug: str,
    req: IssueAutoPolishBody,
    cancel_event: Any | None = None,
    progress_cb: Any | None = None,
    on_engine_start: Any | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    store = app_state.project_store
    project = store.get_project(clean_slug)
    if req.page_numbers is not None:
        if not req.page_numbers:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="page_numbers cannot be empty",
            )
        existing = {p.page_number for p in project.pages}
        target_nums: list[int] = []
        seen: set[int] = set()
        for pn in req.page_numbers:
            if pn not in existing:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Page {pn} not found in project {clean_slug!r}",
                )
            if pn not in seen:
                seen.add(pn)
                target_nums.append(pn)
    else:
        target_nums = [p.page_number for p in sorted(project.pages, key=lambda pg: pg.page_number)]

    if not target_nums:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot auto-polish a project with 0 pages",
        )

    page_req = PageAutoPolishBody(
        use_vlm=req.use_vlm,
        save_snapshot=req.save_snapshot,
        heal_ocr_baked_text=req.heal_ocr_baked_text,
        ocr_heal_engine_id=req.ocr_heal_engine_id,
        override_locked=req.override_locked,
        async_mode=False,
    )
    total = len(target_nums)
    page_results: list[dict[str, Any]] = []
    total_fixes = 0
    total_ocr_fixes = 0
    scores: list[int] = []
    all_passed = True

    for idx, pnum in enumerate(target_nums):
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError(f"Issue auto-polish cancelled before page {pnum}")

        def _page_prog(prog: dict[str, Any], _idx: int = idx, _pn: int = pnum) -> None:
            if progress_cb is not None:
                sub_pct = float(prog.get("progress_pct") or 0.0) / 100.0
                overall = ((_idx + sub_pct) / float(total)) * 100.0
                progress_cb(
                    {
                        "progress_pct": round(min(99.0, overall), 1),
                        "stage": f"page_{_pn}_{prog.get('stage') or 'polish'}",
                        "detail": f"Page {_pn} ({_idx + 1}/{total}): {prog.get('detail') or 'polishing'}",
                    }
                )

        res = _execute_auto_polish_page(
            app_state=app_state,
            clean_slug=clean_slug,
            n=pnum,
            req=page_req,
            cancel_event=cancel_event,
            progress_cb=_page_prog,
            on_engine_start=on_engine_start,
            job_id=job_id,
        )
        fixes = list(res.get("fixes_applied") or [])
        ocr_fixes = sum(
            1
            for f in fixes
            if str(f.get("action") or "").startswith("heal_baked_text")
        )
        rep = res.get("critic_report") or {}
        p_passed = bool(rep.get("passed", False))
        p_score = int(res.get("after_score") or rep.get("score") or 0)
        total_fixes += len(fixes)
        total_ocr_fixes += ocr_fixes
        scores.append(p_score)
        if not p_passed:
            all_passed = False
        page_results.append(
            {
                "page_number": pnum,
                "before_score": int(res.get("before_score") or 0),
                "after_score": p_score,
                "passed": p_passed,
                "fixes_count": len(fixes),
                "ocr_fixes_count": ocr_fixes,
                "snapshot_id": res.get("snapshot_id"),
                "composite_url": res.get("composite_url"),
            }
        )

    fresh_proj = store.get_project(clean_slug)
    min_score = min(scores) if scores else 0
    avg_score = round(sum(scores) / float(len(scores)), 1) if scores else 0.0
    if progress_cb is not None:
        progress_cb(
            {
                "progress_pct": 100.0,
                "stage": "completed",
                "detail": (
                    f"Polished {len(page_results)} page(s) · avg {avg_score}/100 · "
                    f"{total_fixes} fix(es)"
                ),
            }
        )
    return {
        "ok": True,
        "slug": clean_slug,
        "pages_polished": len(page_results),
        "page_numbers": target_nums,
        "total_fixes": total_fixes,
        "total_ocr_fixes": total_ocr_fixes,
        "all_passed": all_passed,
        "min_score": min_score,
        "avg_score": avg_score,
        "pages": page_results,
        "project": fresh_proj.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/auto-polish",
    response_model=IssueAutoPolishResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def auto_polish_issue_endpoint(
    request: Request,
    slug: str,
    body: IssueAutoPolishBody | None = Body(default=None),
) -> Any:
    req = body or IssueAutoPolishBody()
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    if req.async_mode:
        store = request.app.state.project_store
        project = store.get_project(clean_slug)
        if not project.pages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot auto-polish a project with 0 pages",
            )
        queued_count = len(project.pages)
        if req.page_numbers is not None:
            if not req.page_numbers:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="page_numbers cannot be empty",
                )
            existing = {p.page_number for p in project.pages}
            deduped_pns: list[int] = []
            seen_pns: set[int] = set()
            for pn in req.page_numbers:
                if pn not in existing:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pn} not found in project {clean_slug!r}",
                    )
                if pn not in seen_pns:
                    seen_pns.add(pn)
                    deduped_pns.append(pn)
            queued_count = len(deduped_pns)
        job_id = f"ipol_{uuid4().hex[:10]}"
        mgr = get_job_manager(request)
        sync_req = req.model_copy(update={"async_mode": False})
        app_state = request.app.state

        def _run_issue_polish(cancel_event: Any) -> dict[str, Any]:
            def _on_prog(prog: dict[str, Any]) -> None:
                mgr.update_progress(
                    job_id,
                    progress_pct=prog.get("progress_pct"),
                    stage=prog.get("stage"),
                    detail=prog.get("detail"),
                )

            def _on_eng_start(eng_id: str, adp_type: str) -> None:
                mgr.set_active_engine(job_id, engine_id=eng_id, adapter_type=adp_type)

            return _execute_auto_polish_issue(
                app_state=app_state,
                clean_slug=clean_slug,
                req=sync_req,
                cancel_event=cancel_event,
                progress_cb=_on_prog,
                on_engine_start=_on_eng_start,
                job_id=job_id,
            )

        mgr.submit(
            job_id,
            meta={
                "kind": "auto_polish_issue",
                "slug": clean_slug,
                "stage": "queued",
                "detail": f"Queued issue-wide auto-polish ({queued_count} page(s))",
            },
            fn=_run_issue_polish,
            thread_name=f"panelpress-issue-polish-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    return _execute_auto_polish_issue(
        app_state=request.app.state,
        clean_slug=clean_slug,
        req=req,
    )


@router.post(
    "/api/projects/{slug}/slots/{slot_id}/crop",
    response_model=SlotCropResponse,
    response_model_by_alias=False,
)
def recrop_slot_audit(
    request: Request,
    slug: str,
    slot_id: str,
    page_number: int | None = Query(default=None, ge=1),
    body: CropRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or CropRequest()
    resolved_page = req.page_number if req.page_number is not None else page_number

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        page, slot = store.resolve_slot(
            project, slot_id, page_number=resolved_page
        )

        target_render = None
        if req.render_id:
            target_render = next(
                (r for r in slot.renders if r.render_id == req.render_id),
                None,
            )
            if target_render is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Render {req.render_id!r} not found in slot {slot.panel_id or slot.slot_id}",
                )
        else:
            if slot.active_render_id:
                target_render = next(
                    (r for r in slot.renders if r.render_id == slot.active_render_id),
                    None,
                )
            if target_render is None and slot.renders:
                target_render = slot.renders[-1]
            if target_render is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Slot {slot.panel_id or slot.slot_id} has no renders to crop",
                )

        pdir = store.project_dir(clean_slug)
        panel_path = resolve_safe_repo_path(target_render.image_path, pdir)
        if panel_path is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Render image path escapes project root",
            )
        if not panel_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Rendered panel file not found: {target_render.image_path}",
            )

        crops_dir = (pdir / "crops").resolve()
        crop_out = resolve_safe_repo_path(
            f"crops/{target_render.render_id}_crop_512.png", pdir
        )
        if crop_out is None or crop_out.parent != crops_dir:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Crop output path escapes project crops directory",
            )
        try:
            extract_512_audit_crop(panel_path, req.crop_center, crop_out)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        rel_crop = f"crops/{crop_out.name}"
        slot.crop_center = req.crop_center
        target_render.crop_512_path = rel_crop
        saved = store.save_project(project)
        updated_page = next(
            p for p in saved.pages if p.page_number == page.page_number
        )
        updated_slot = updated_page.slots[slot.slot_id]

    crop_url = _file_url(clean_slug, rel_crop, ts_ms)
    return {
        "ok": True,
        "page_number": updated_page.page_number,
        "slot_id": updated_slot.slot_id,
        "panel_id": updated_slot.panel_id,
        "render_id": target_render.render_id,
        "crop_center": list(updated_slot.crop_center),
        "crop_512_path": rel_crop,
        "crop_url": crop_url,
        "slot": updated_slot.model_dump(mode="json"),
    }


class LetteringNudgeBody(BaseModel):
    kind: Literal["balloon", "caption", "sfx"]
    item_id: str | None = None
    index: int | None = Field(default=None, ge=0)
    dx: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    dy: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    coords: list[float] | None = None
    tail_target: list[float] | None = None
    unpin: bool = False


class SlotsSwapBody(BaseModel):
    slot_a: str
    slot_b: str
    allow_locked: bool = False


@router.post(
    "/api/projects/{slug}/pages/{n}/slots/{slot_id}/lettering/nudge",
    response_model=LetteringNudgeResponse,
    response_model_by_alias=False,
)
def nudge_slot_lettering(
    request: Request,
    slug: str,
    n: int,
    slot_id: str,
    body: LetteringNudgeBody,
) -> dict[str, Any]:
    """Move/resize ONE balloon/caption/sfx (or set a balloon tail) without resending the lists."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        page, slot = store.resolve_slot(project, slot_id, page_number=n)

        panel_entry: dict[str, Any] | None = None
        stale_reason: str | None = None
        meta_cache = getattr(request.app.state, "page_composite_meta", None)
        cached = meta_cache.get((clean_slug, n)) if isinstance(meta_cache, dict) else None
        if not cached:
            stale_reason = "no composite metadata is cached for this page"
        elif not page.composite_path:
            stale_reason = "the page has no current composite"
        else:
            pdir = store.project_dir(clean_slug)
            fp = cached.get(_META_FINGERPRINT_KEY) or {}
            safe = resolve_safe_repo_path(page.composite_path, pdir)
            cur_fp = _composite_file_fingerprint(page.composite_path, safe)
            if cur_fp is None or fp.get("composite") != cur_fp:
                stale_reason = "the page composite changed since the cached layout was captured"
            elif fp.get("inputs") != lettering_inputs_fingerprint(page):
                stale_reason = (
                    "lettering text/style or the template changed since the last composite"
                )
        if stale_reason is None and cached:
            for entry in cached.get("panel_lettering") or []:
                if isinstance(entry, dict) and entry.get("slot_id") == slot.slot_id:
                    panel_entry = entry
                    break

        try:
            result = nudge_lettering_item(
                page,
                slot,
                kind=body.kind,
                item_id=body.item_id,
                index=body.index,
                dx=body.dx,
                dy=body.dy,
                coords=body.coords,
                tail_target=body.tail_target,
                unpin=body.unpin,
                panel_entry=panel_entry,
                base_unavailable_reason=stale_reason,
            )
        except LetteringItemNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except LetteringBaseUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except LetteringEditError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
            ) from exc

        store.save_project(project)

    return {
        "ok": True,
        "page_number": page.page_number,
        "slot_id": slot.slot_id,
        "panel_id": slot.panel_id,
        **result,
        "hint": "Lettering saved. Call composite_page to re-render the page and see the result.",
    }


@router.post(
    "/api/projects/{slug}/pages/{n}/slots/swap",
    response_model=SlotsSwapResponse,
    response_model_by_alias=False,
)
def swap_page_slots(
    request: Request,
    slug: str,
    n: int,
    body: SlotsSwapBody,
) -> dict[str, Any]:
    """Swap the content (art, prompts, lettering) of two slots on one page without re-rendering."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        page, slot_a = store.resolve_slot(project, body.slot_a, page_number=n)
        _, slot_b = store.resolve_slot(project, body.slot_b, page_number=n)
        if slot_a.slot_id == slot_b.slot_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="slot_a and slot_b must be two different slots",
            )
        if not body.allow_locked:
            locked_ids = [
                s.slot_id
                for s in (slot_a, slot_b)
                if s.locked or s.approval_state == "approved"
            ]
            if locked_ids:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=(
                        f"Slot(s) {', '.join(locked_ids)} on page {n} are locked/approved; "
                        "pass allow_locked=true to swap them anyway (lock state travels with "
                        "the content)."
                    ),
                )

        snap = store._record_page_snapshot_unlocked(project, page.page_number, reason="slot_batch_edit")
        swap_slot_contents(slot_a, slot_b)
        # Composite and critic both describe the pre-swap arrangement.
        page.composite_path = None
        page.critic_report = None
        saved = store.save_project(project)

        meta_cache = getattr(request.app.state, "page_composite_meta", None)
        if isinstance(meta_cache, dict):
            meta_cache.pop((clean_slug, n), None)

        saved_page = saved.pages[page.page_number - 1]
        new_a = saved_page.slots[slot_a.slot_id]
        new_b = saved_page.slots[slot_b.slot_id]
        warnings = [
            w
            for w in (aspect_warning_for(saved_page, new_a), aspect_warning_for(saved_page, new_b))
            if w is not None
        ]

    return {
        "ok": True,
        "page_number": saved_page.page_number,
        "swapped": [new_a.slot_id, new_b.slot_id],
        "slots": {
            new_a.slot_id: new_a.model_dump(mode="json"),
            new_b.slot_id: new_b.model_dump(mode="json"),
        },
        "aspect_warnings": warnings,
        "composite_stale": True,
        "snapshot_id": snap.snapshot_id,
        "hint": (
            "Slot contents swapped (renders were not regenerated). The page composite and "
            "critic report were cleared as stale: call composite_page to rebuild the page."
        ),
    }


@router.post(
    "/api/projects/{slug}/export/pdf",
    response_model=ExportPdfResponse,
    response_model_by_alias=False,
)
def export_pdf(
    request: Request,
    slug: str,
    body: ExportPdfBody | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    composited_events: list[tuple[int, str]] = []
    page_urls: list[str] = []

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)

        if body is not None and body.page_numbers is not None:
            by_num = {p.page_number: p for p in project.pages}
            selected_pages: list[Page] = []
            seen_pdf_pns: set[int] = set()
            for pnum in body.page_numbers:
                if pnum not in by_num:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pnum} not found in project {clean_slug!r}",
                    )
                if pnum not in seen_pdf_pns:
                    seen_pdf_pns.add(pnum)
                    selected_pages.append(by_num[pnum])
        else:
            selected_pages = list(project.pages)

        if not selected_pages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot export PDF for a project with 0 pages",
            )

        pdir = store.project_dir(clean_slug)
        rendered_paths: list[Path] = []
        for page in selected_pages:
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            try:
                render_koma_page(
                    page,
                    str(page_out),
                    comic_title=project.title,
                    project_root=pdir,
                    dialogue_font=project.dialogue_font,
                    sfx_font=project.sfx_font,
                    title_font=project.title_font,
                    render_mode=project.render_mode,
                    reading_direction=project.reading_direction,
                    page_chrome=project.page_chrome,
                    harmonize_tones=project.tone_harmonization,
                    cast_names={cid: m.name for cid, m in project.cast.items()},
                )
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Corrupt or unreadable panel image on page {page.page_number}: {exc}",
                ) from exc
            rel_comp = f"pages/{page_out.name}"
            page.composite_path = rel_comp
            rendered_paths.append(page_out)
            url = _file_url(clean_slug, rel_comp, ts_ms)
            page_urls.append(url)
            composited_events.append((page.page_number, url))

        pdf_out = pdir / "exports" / f"{clean_slug}_tankobon.pdf"
        try:
            export_project_pdf(rendered_paths, pdf_out)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Failed to compile PDF from rendered pages: {exc}",
            ) from exc

        rel_pdf = f"exports/{pdf_out.name}"
        project.pdf_path = rel_pdf
        saved = store.save_project(project)

    for pnum, comp_url in composited_events:
        sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": pnum,
                "composite_url": comp_url,
                "updated_at": saved.updated_at,
            },
        )

    pdf_url = _file_url(clean_slug, rel_pdf, ts_ms)
    return {
        "ok": True,
        "slug": clean_slug,
        "page_count": len(rendered_paths),
        "pdf_path": rel_pdf,
        "pdf_url": pdf_url,
        "page_urls": page_urls,
        "project": saved.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/export/cbz",
    response_model=ExportCbzResponse,
    response_model_by_alias=False,
)
def export_cbz(
    request: Request,
    slug: str,
    body: ExportCbzBody | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus
    req = body or ExportCbzBody()

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    composited_events: list[tuple[int, str]] = []
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)

        if req.page_numbers is not None:
            if not req.page_numbers:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="page_numbers cannot be empty",
                )
            by_num = {p.page_number: p for p in project.pages}
            selected_pages: list[Page] = []
            seen_pnums: set[int] = set()
            for pnum in req.page_numbers:
                if pnum not in by_num:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pnum} not found in project {clean_slug!r}",
                    )
                if pnum not in seen_pnums:
                    seen_pnums.add(pnum)
                    selected_pages.append(by_num[pnum])
        else:
            selected_pages = list(project.pages)

        pdir = store.project_dir(clean_slug)
        rendered_paths: list[Path] = []
        page_dims: list[tuple[int, int]] = []
        for page in selected_pages:
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            try:
                render_koma_page(
                    page,
                    str(page_out),
                    comic_title=project.title,
                    project_root=pdir,
                    dialogue_font=project.dialogue_font,
                    sfx_font=project.sfx_font,
                    title_font=project.title_font,
                    render_mode=project.render_mode,
                    reading_direction=project.reading_direction,
                    page_chrome=project.page_chrome,
                    harmonize_tones=project.tone_harmonization,
                    cast_names={cid: m.name for cid, m in project.cast.items()},
                )
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Corrupt or unreadable panel image on page {page.page_number}: {exc}",
                ) from exc
            rel_comp = f"pages/{page_out.name}"
            page.composite_path = rel_comp
            rendered_paths.append(page_out)
            page_dims.append((PAGE_W, PAGE_H))
            composited_events.append((page.page_number, _file_url(clean_slug, rel_comp, ts_ms)))

        comic_info_xml = build_comic_info_xml(
            project,
            selected_pages,
            page_dims,
            series=req.series,
            writer=req.writer,
            publisher=req.publisher,
        )
        cbz_out = pdir / "exports" / f"{clean_slug}.cbz"
        try:
            export_project_cbz(rendered_paths, cbz_out, comic_info_xml=comic_info_xml)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Failed to compile CBZ archive: {exc}",
            ) from exc

        rel_cbz = f"exports/{cbz_out.name}"
        project.cbz_path = rel_cbz
        saved = store.save_project(project)

    for pnum, comp_url in composited_events:
        sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": pnum,
                "composite_url": comp_url,
                "updated_at": saved.updated_at,
            },
        )

    cbz_url = _file_url(clean_slug, rel_cbz, ts_ms)
    return {
        "ok": True,
        "slug": clean_slug,
        "page_count": len(rendered_paths),
        "cbz_path": rel_cbz,
        "cbz_url": cbz_url,
        "comic_info_xml_valid": True,
        "project": saved.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/export/webtoon",
    response_model=ExportWebtoonResponse,
    response_model_by_alias=False,
)
def export_webtoon(
    request: Request,
    slug: str,
    body: ExportWebtoonBody | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or ExportWebtoonBody()
    mode_clean = str(req.mode or "panels").strip().lower()
    if mode_clean not in {"panels", "pages"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Webtoon mode must be 'panels' or 'pages', got {req.mode!r}",
        )

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)

        if req.page_numbers is not None:
            if not req.page_numbers:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="page_numbers cannot be empty",
                )
            by_num = {p.page_number: p for p in project.pages}
            selected_pages: list[Page] = []
            seen_pnums: set[int] = set()
            for pnum in req.page_numbers:
                if pnum not in by_num:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pnum} not found in project {clean_slug!r}",
                    )
                if pnum not in seen_pnums:
                    seen_pnums.add(pnum)
                    selected_pages.append(by_num[pnum])
        else:
            selected_pages = list(project.pages)

        pdir = store.project_dir(clean_slug)
        comp_paths: list[Path] = []
        for page in selected_pages:
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            tpl_meta = KOMA_TEMPLATES.get(resolve_template_id(page.template_id), {})
            is_included_cover = bool(
                req.include_covers and tpl_meta.get("cover_role") in {"front", "back"}
            )
            if mode_clean == "pages" or is_included_cover or not page_out.is_file():
                try:
                    render_koma_page(
                        page,
                        str(page_out),
                        comic_title=project.title,
                        project_root=pdir,
                        dialogue_font=project.dialogue_font,
                        sfx_font=project.sfx_font,
                        title_font=project.title_font,
                        render_mode=project.render_mode,
                        reading_direction=project.reading_direction,
                        page_chrome=project.page_chrome,
                        harmonize_tones=project.tone_harmonization,
                        cast_names={cid: m.name for cid, m in project.cast.items()},
                    )
                    page.composite_path = f"pages/{page_out.name}"
                except (UnidentifiedImageError, OSError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail=f"Corrupt or unreadable panel image on page {page.page_number}: {exc}",
                    ) from exc
            comp_paths.append(page_out)

        slices_dir = pdir / "exports" / "webtoon"
        zip_out = pdir / "exports" / f"{clean_slug}_webtoon.zip"
        try:
            res = export_project_webtoon(
                project,
                selected_pages,
                comp_paths,
                slices_dir,
                zip_out,
                project_dir=pdir,
                width=req.width,
                slice_height=req.slice_height,
                gap_px=req.gap_px,
                margin_px=req.margin_px,
                background=req.background,
                mode="pages" if mode_clean == "pages" else "panels",
                include_covers=req.include_covers,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Failed to compile Webtoon strip: {exc}",
            ) from exc

        rel_zip = f"exports/{zip_out.name}"
        rel_slices = [f"exports/webtoon/{p.name}" for p in res["slice_paths"]]
        project.webtoon_zip_path = rel_zip
        project.webtoon_slice_paths = rel_slices
        saved = store.save_project(project)

    return {
        "ok": True,
        "slug": clean_slug,
        "mode": mode_clean,
        "width": res["width"],
        "slice_height": res["slice_height"],
        "total_height": res["total_height"],
        "slice_count": res["slice_count"],
        "webtoon_zip_path": rel_zip,
        "webtoon_zip_url": _file_url(clean_slug, rel_zip, ts_ms),
        "slice_paths": rel_slices,
        "slice_urls": [_file_url(clean_slug, rel, ts_ms) for rel in rel_slices],
        "project": saved.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/export/continuity",
    response_model=ExportContinuityResponse,
    response_model_by_alias=False,
)
def export_continuity(
    request: Request,
    slug: str,
) -> dict[str, Any]:
    store = request.app.state.project_store

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)

        pdir = store.project_dir(clean_slug)
        total_slots, rendered_count = _count_rendered_slots(project, pdir)
        if total_slots == 0 or rendered_count == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No rendered panels available to build continuity progression sheet",
            )

        out_path = pdir / "exports" / "continuity_progression_sheet.png"
        try:
            build_continuity_progression_sheet(
                project.pages,
                project.title,
                pdir / "panels",
                out_path,
                project_dir=pdir,
                dialogue_font=project.dialogue_font,
                title_font=project.title_font,
            )
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Corrupt or unreadable panel image during continuity export: {exc}",
            ) from exc
        rel_sheet = f"exports/{out_path.name}"
        project.continuity_sheet_path = rel_sheet
        saved = store.save_project(project)

    sheet_url = _file_url(clean_slug, rel_sheet, ts_ms)
    return {
        "ok": True,
        "slug": clean_slug,
        "panel_count": total_slots,
        "rendered_panel_count": rendered_count,
        "continuity_sheet_path": rel_sheet,
        "continuity_sheet_url": sheet_url,
        "project": saved.model_dump(mode="json"),
    }


def _execute_export_all_formats(
    *,
    app_state: Any,
    clean_slug: str,
    req: ExportAllIssueBody,
    cancel_event: Any | None = None,
    progress_cb: Any | None = None,
) -> dict[str, Any]:
    store = app_state.project_store
    sse_bus = app_state.sse_bus
    ts_ms = int(time.time() * 1000)
    warnings: list[str] = []
    formats_exported: list[str] = []

    def _emit(pct: float, stage: str, detail: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb({"progress_pct": pct, "stage": stage, "detail": detail})
            except Exception:
                pass

    def _check_cancel(msg: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError(msg)

    _check_cancel("Issue export bundle cancelled before start")
    _emit(5.0, "compositing", "Compositing all issue pages at 1280x1816 B5")

    composited_events: list[tuple[int, str]] = []
    pdf_info: dict[str, Any] | None = None
    cbz_info: dict[str, Any] | None = None
    webtoon_info: dict[str, Any] | None = None
    continuity_info: dict[str, Any] | None = None
    audio_info: dict[str, Any] | None = None
    motion_info: dict[str, Any] | None = None
    selected_page_nums: list[int] = []

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        if req.page_numbers is not None:
            if not req.page_numbers:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="page_numbers cannot be empty",
                )
            by_num = {p.page_number: p for p in project.pages}
            selected_pages: list[Page] = []
            seen_pnums: set[int] = set()
            for pnum in req.page_numbers:
                if pnum not in by_num:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pnum} not found in project {clean_slug!r}",
                    )
                if pnum not in seen_pnums:
                    seen_pnums.add(pnum)
                    selected_pages.append(by_num[pnum])
        else:
            selected_pages = list(project.pages)

        if not selected_pages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot export formats for a project with 0 pages",
            )
        selected_page_nums = [p.page_number for p in selected_pages]
        pdir = store.project_dir(clean_slug)
        cast_names = {cid: m.name for cid, m in project.cast.items()}
        rendered_paths: list[Path] = []
        page_dims: list[tuple[int, int]] = []

        for page in selected_pages:
            _check_cancel("Issue export bundle cancelled during compositing")
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            try:
                render_koma_page(
                    page,
                    str(page_out),
                    comic_title=project.title,
                    project_root=pdir,
                    dialogue_font=project.dialogue_font,
                    sfx_font=project.sfx_font,
                    title_font=project.title_font,
                    render_mode=project.render_mode,
                    reading_direction=project.reading_direction,
                    page_chrome=project.page_chrome,
                    harmonize_tones=project.tone_harmonization,
                    cast_names=cast_names,
                )
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Corrupt or unreadable panel image on page {page.page_number}: {exc}",
                ) from exc
            rel_comp = f"pages/{page_out.name}"
            page.composite_path = rel_comp
            rendered_paths.append(page_out)
            page_dims.append((PAGE_W, PAGE_H))
            composited_events.append((page.page_number, _file_url(clean_slug, rel_comp, ts_ms)))

        # 1. 300 DPI Tankobon PDF
        _emit(20.0, "export_pdf", "Compiling 300 DPI Tankobon PDF")
        pdf_out = pdir / "exports" / f"{clean_slug}_tankobon.pdf"
        export_project_pdf(rendered_paths, pdf_out)
        rel_pdf = f"exports/{pdf_out.name}"
        project.pdf_path = rel_pdf
        pdf_info = {
            "path": rel_pdf,
            "url": _file_url(clean_slug, rel_pdf, ts_ms),
            "page_count": len(rendered_paths),
            "size_bytes": pdf_out.stat().st_size,
        }
        formats_exported.append("pdf")

        # 2. ComicInfo.xml CBZ
        _emit(32.0, "export_cbz", "Packaging ComicInfo.xml CBZ archive")
        comic_info_xml = build_comic_info_xml(
            project,
            selected_pages,
            page_dims,
            series=req.series,
            writer=req.writer,
            publisher=req.publisher,
        )
        cbz_out = pdir / "exports" / f"{clean_slug}.cbz"
        export_project_cbz(rendered_paths, cbz_out, comic_info_xml=comic_info_xml)
        rel_cbz = f"exports/{cbz_out.name}"
        project.cbz_path = rel_cbz
        cbz_info = {
            "path": rel_cbz,
            "url": _file_url(clean_slug, rel_cbz, ts_ms),
            "page_count": len(rendered_paths),
            "comic_info_xml_valid": True,
            "size_bytes": cbz_out.stat().st_size,
        }
        formats_exported.append("cbz")

        # 3. Webtoon Vertical-Scroll ZIP
        _emit(45.0, "export_webtoon", "Slicing Webtoon vertical-scroll ZIP")
        slices_dir = pdir / "exports" / "webtoon"
        zip_out = pdir / "exports" / f"{clean_slug}_webtoon.zip"
        wt_res = export_project_webtoon(
            project,
            selected_pages,
            rendered_paths,
            slices_dir,
            zip_out,
            project_dir=pdir,
            width=req.webtoon_width,
            slice_height=req.webtoon_slice_height,
            mode=req.webtoon_mode,
            include_covers=req.include_covers,
        )
        rel_zip = f"exports/{zip_out.name}"
        rel_slices = [f"exports/webtoon/{p.name}" for p in wt_res["slice_paths"]]
        project.webtoon_zip_path = rel_zip
        project.webtoon_slice_paths = rel_slices
        webtoon_info = {
            "path": rel_zip,
            "url": _file_url(clean_slug, rel_zip, ts_ms),
            "slice_count": wt_res["slice_count"],
            "width": wt_res["width"],
            "total_height": wt_res["total_height"],
            "size_bytes": zip_out.stat().st_size,
        }
        formats_exported.append("webtoon")

        # 4. Continuity Progression Sheet (if rendered panels exist)
        _emit(56.0, "export_continuity", "Building 5-column Continuity Progression Sheet")
        total_slots, rendered_count = _count_rendered_slots(project, pdir)
        if total_slots > 0 and rendered_count > 0:
            cont_out = pdir / "exports" / "continuity_progression_sheet.png"
            build_continuity_progression_sheet(
                project.pages,
                project.title,
                pdir / "panels",
                cont_out,
                project_dir=pdir,
                dialogue_font=project.dialogue_font,
                title_font=project.title_font,
            )
            rel_cont = f"exports/{cont_out.name}"
            project.continuity_sheet_path = rel_cont
            continuity_info = {
                "path": rel_cont,
                "url": _file_url(clean_slug, rel_cont, ts_ms),
                "panel_count": total_slots,
                "rendered_panel_count": rendered_count,
                "size_bytes": cont_out.stat().st_size,
            }
            formats_exported.append("continuity")
        else:
            warnings.append("Skipped continuity progression sheet: no rendered panels found.")

        saved = store.save_project(project)

    for pnum, comp_url in composited_events:
        sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": pnum,
                "composite_url": comp_url,
                "updated_at": saved.updated_at,
            },
        )

    # 5 & 6. Optional Multimedia Formats (run outside project lock)
    cfg_mgr = app_state.config_manager
    eng_reg = app_state.engine_registry
    if req.include_motion_comic:
        _check_cancel("Issue export bundle cancelled before Motion Comic MP4")
        _emit(65.0, "export_motion_comic", "Mastering Audio Drama WAV & Motion Comic MP4")
        if not resolve_ffmpeg_binary():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ffmpeg binary is unavailable on this host; cannot export Motion Comic MP4.",
            )
        mc_res = export_motion_comic_video(
            slug=clean_slug,
            project_store=store,
            config_manager=cfg_mgr,
            engine_registry=eng_reg,
            aspect_ratio=req.motion_aspect_ratio,
            fps=req.motion_fps,
            burn_subtitles=req.burn_subtitles,
            include_title_card=req.include_title_card,
            include_music=req.include_music,
            music_theme=req.music_theme,
            dynamic_page_scores=req.dynamic_page_scores,
            requested_engine_id=req.tts_engine_id,
            stereo=req.stereo,
            page_numbers=req.page_numbers,
            cancel_event=cancel_event,
            progress_cb=(
                (
                    lambda prog: _emit(
                        65.0 + 0.34 * float(prog.get("progress_pct") or 0.0),
                        f"motion_{prog.get('stage') or 'encode'}",
                        str(prog.get("detail") or "Encoding Motion Comic MP4"),
                    )
                )
                if progress_cb is not None
                else None
            ),
        )
        motion_info = {
            "path": mc_res["video_path"],
            "url": _file_url(clean_slug, mc_res["video_path"], ts_ms),
            "poster_url": (
                _file_url(clean_slug, mc_res["poster_path"], ts_ms)
                if mc_res.get("poster_path")
                else None
            ),
            "srt_url": _file_url(clean_slug, mc_res["srt_path"], ts_ms),
            "vtt_url": _file_url(clean_slug, mc_res["vtt_path"], ts_ms),
            "subtitle_cue_count": mc_res["subtitle_cue_count"],
            "duration_sec": mc_res["duration_sec"],
            "width": mc_res["width"],
            "height": mc_res["height"],
            "size_bytes": mc_res["size_bytes"],
        }
        formats_exported.append("motion_comic")
        if mc_res.get("audio_path"):
            wav_p = store.project_dir(clean_slug) / str(mc_res["audio_path"])
            audio_dur = max(
                0.0,
                round(
                    float(mc_res.get("duration_sec") or 0.0)
                    - float(mc_res.get("title_card_sec") or 0.0),
                    3,
                ),
            )
            audio_info = {
                "path": mc_res["audio_path"],
                "url": _file_url(clean_slug, mc_res["audio_path"], ts_ms),
                "duration_sec": audio_dur,
                "beat_count": mc_res.get("beat_count", 0),
                "spoken_count": mc_res.get("spoken_count", 0),
                "sfx_count": mc_res.get("sfx_count", 0),
                "stereo": mc_res.get("stereo", req.stereo),
                "size_bytes": wav_p.stat().st_size if wav_p.is_file() else 0,
            }
            if req.include_audio_drama or "audio_drama" not in formats_exported:
                formats_exported.append("audio_drama")
        warnings.extend(list(mc_res.get("warnings") or []))
    elif req.include_audio_drama:
        _check_cancel("Issue export bundle cancelled before Audio Drama WAV")
        _emit(72.0, "export_audio_drama", "Mastering Spatial Stereo Audio Drama WAV")
        from panelpress.audio_service import export_audio_drama_mix

        ad_res = export_audio_drama_mix(
            slug=clean_slug,
            project_store=store,
            config_manager=cfg_mgr,
            engine_registry=eng_reg,
            include_music=req.include_music,
            music_theme=req.music_theme,
            dynamic_page_scores=req.dynamic_page_scores,
            requested_engine_id=req.tts_engine_id,
            stereo=req.stereo,
            page_numbers=req.page_numbers,
        )
        audio_info = {
            "path": ad_res["audio_path"],
            "url": _file_url(clean_slug, ad_res["audio_path"], ts_ms),
            "duration_sec": ad_res["duration_sec"],
            "beat_count": ad_res.get("beat_count", 0),
            "spoken_count": ad_res.get("spoken_count", 0),
            "sfx_count": ad_res.get("sfx_count", 0),
            "stereo": ad_res.get("stereo", req.stereo),
            "size_bytes": ad_res.get("size_bytes", 0),
        }
        formats_exported.append("audio_drama")
        warnings.extend(list(ad_res.get("warnings") or []))

    fresh_proj = store.get_project(clean_slug)
    _emit(100.0, "completed", f"Exported {len(formats_exported)} format(s): {', '.join(formats_exported)}")
    return {
        "ok": True,
        "slug": clean_slug,
        "page_count": len(selected_page_nums),
        "formats_exported": formats_exported,
        "pdf": pdf_info,
        "cbz": cbz_info,
        "webtoon": webtoon_info,
        "continuity": continuity_info,
        "audio_drama": audio_info,
        "motion_comic": motion_info,
        "warnings": warnings,
        "project": fresh_proj.model_dump(mode="json"),
    }


@router.post(
    "/api/projects/{slug}/export/all",
    response_model=ExportAllIssueResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def export_all_issue_formats_endpoint(
    request: Request,
    slug: str,
    body: ExportAllIssueBody | None = Body(default=None),
) -> Any:
    req = body or ExportAllIssueBody()
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    if req.async_mode:
        store = request.app.state.project_store
        project = store.get_project(clean_slug)
        if not project.pages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot export formats for a project with 0 pages",
            )
        queued_count = len(project.pages)
        if req.page_numbers is not None:
            if not req.page_numbers:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="page_numbers cannot be empty",
                )
            existing = {p.page_number for p in project.pages}
            deduped_pns: list[int] = []
            seen_pns: set[int] = set()
            for pn in req.page_numbers:
                if pn not in existing:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pn} not found in project {clean_slug!r}",
                    )
                if pn not in seen_pns:
                    seen_pns.add(pn)
                    deduped_pns.append(pn)
            queued_count = len(deduped_pns)
        if req.include_motion_comic and not resolve_ffmpeg_binary():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ffmpeg binary is unavailable on this host; cannot export Motion Comic MP4.",
            )
        job_id = f"exall_{uuid4().hex[:10]}"
        mgr = get_job_manager(request)
        sync_req = req.model_copy(update={"async_mode": False})
        app_state = request.app.state

        def _run_export_all(cancel_event: Any) -> dict[str, Any]:
            def _on_prog(prog: dict[str, Any]) -> None:
                mgr.update_progress(
                    job_id,
                    progress_pct=prog.get("progress_pct"),
                    stage=prog.get("stage"),
                    detail=prog.get("detail"),
                )

            return _execute_export_all_formats(
                app_state=app_state,
                clean_slug=clean_slug,
                req=sync_req,
                cancel_event=cancel_event,
                progress_cb=_on_prog,
            )

        mgr.submit(
            job_id,
            meta={
                "kind": "export_all",
                "slug": clean_slug,
                "stage": "queued",
                "detail": f"Queued all-format export bundle ({queued_count} page(s))",
            },
            fn=_run_export_all,
            thread_name=f"panelpress-export-all-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    try:
        return _execute_export_all_formats(
            app_state=request.app.state,
            clean_slug=clean_slug,
            req=req,
        )
    except MotionComicExportError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc


@router.post(
    "/api/projects/{slug}/export/video",
    response_model=ExportMotionComicResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def export_motion_comic(
    request: Request,
    slug: str,
    body: ExportMotionComicBody | None = Body(default=None),
) -> Any:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    engine_registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus
    req = body or ExportMotionComicBody()

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    if req.async_mode:
        try:
            proj_check = store.get_project(clean_slug)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if req.page_numbers is not None:
            if not req.page_numbers:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="page_numbers cannot be empty",
                )
            existing_pns = {p.page_number for p in proj_check.pages}
            for pn in req.page_numbers:
                if pn not in existing_pns:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pn} not found in project {clean_slug!r}",
                    )
        if not resolve_ffmpeg_binary():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No working ffmpeg binary found on PATH or via imageio-ffmpeg; install ffmpeg to export Motion Comic MP4 video.",
            )
        job_id = f"vjob_{uuid4().hex[:10]}"
        mgr = get_job_manager(request)

        def _run_video_job(cancel_event: Any) -> dict[str, Any]:
            def _on_progress(prog: dict[str, Any]) -> None:
                mgr.update_progress(
                    job_id,
                    progress_pct=prog.get("progress_pct"),
                    stage=prog.get("stage"),
                    detail=prog.get("detail"),
                    extra={
                        "frames_rendered": prog.get("frames_rendered", 0),
                        "total_frames": prog.get("total_frames", 0),
                    },
                )
                sse_bus.publish(
                    clean_slug,
                    "video.export.progress",
                    {"job_id": job_id, "slug": clean_slug, **prog},
                )

            res = export_motion_comic_video(
                slug=clean_slug,
                project_store=store,
                config_manager=config_manager,
                engine_registry=engine_registry,
                aspect_ratio=req.aspect_ratio,
                fps=req.fps,
                burn_subtitles=req.burn_subtitles,
                spotlight_dim=req.spotlight_dim,
                ken_burns_zoom=req.ken_burns_zoom,
                sfx_shake=req.sfx_shake,
                include_title_card=req.include_title_card,
                title_card_sec=req.title_card_sec,
                voice_mode=req.voice_mode,
                include_sfx=req.include_sfx,
                include_ambient=req.include_ambient,
                include_music=req.include_music,
                voice_gain=req.voice_gain,
                sfx_gain=req.sfx_gain,
                ambient_gain=req.ambient_gain,
                music_gain=req.music_gain,
                music_theme=req.music_theme,
                dynamic_page_scores=req.dynamic_page_scores,
                chapter_music_themes=req.chapter_music_themes,
                beat_gap_sec=req.beat_gap_sec,
                synthesize_missing=req.synthesize_missing,
                requested_engine_id=req.engine_id,
                stereo=req.stereo,
                reverb_amount=req.reverb_amount,
                page_numbers=req.page_numbers,
                cancel_event=cancel_event,
                progress_cb=_on_progress,
            )
            sse_bus.publish(
                clean_slug,
                "video.export.completed",
                {
                    "job_id": job_id,
                    "slug": clean_slug,
                    "video_url": res.get("video_url"),
                    "poster_url": res.get("poster_url"),
                    "duration_sec": res.get("duration_sec"),
                    "size_bytes": res.get("size_bytes"),
                },
            )
            return res

        mgr.submit(
            job_id,
            meta={
                "kind": "export_video",
                "slug": clean_slug,
                "stage": "queued",
                "detail": f"Queued {req.aspect_ratio} Motion Comic MP4 export",
            },
            fn=_run_video_job,
            thread_name=f"panelpress-video-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    try:
        return export_motion_comic_video(
            slug=clean_slug,
            project_store=store,
            config_manager=config_manager,
            engine_registry=engine_registry,
            aspect_ratio=req.aspect_ratio,
            fps=req.fps,
            burn_subtitles=req.burn_subtitles,
            spotlight_dim=req.spotlight_dim,
            ken_burns_zoom=req.ken_burns_zoom,
            sfx_shake=req.sfx_shake,
            include_title_card=req.include_title_card,
            title_card_sec=req.title_card_sec,
            voice_mode=req.voice_mode,
            include_sfx=req.include_sfx,
            include_ambient=req.include_ambient,
            include_music=req.include_music,
            voice_gain=req.voice_gain,
            sfx_gain=req.sfx_gain,
            ambient_gain=req.ambient_gain,
            music_gain=req.music_gain,
            music_theme=req.music_theme,
            dynamic_page_scores=req.dynamic_page_scores,
            chapter_music_themes=req.chapter_music_themes,
            beat_gap_sec=req.beat_gap_sec,
            synthesize_missing=req.synthesize_missing,
            requested_engine_id=req.engine_id,
            stereo=req.stereo,
            reverb_amount=req.reverb_amount,
            page_numbers=req.page_numbers,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except MotionComicExportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.post(
    "/api/projects/{slug}/export/episode-reel",
    response_model=ExportEpisodeReelResponse,
    response_model_by_alias=False,
    responses={202: {"model": AsyncJobOrApprovalResponse}},
)
def export_episode_reel(
    request: Request,
    slug: str,
    body: ExportEpisodeReelBody | None = Body(default=None),
) -> Any:
    """Stitch multiple PanelPress chapters into a unified H.264/AAC Episode Reel MP4 + unified subtitles."""
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    engine_registry = request.app.state.engine_registry
    sse_bus = request.app.state.sse_bus
    req = body or ExportEpisodeReelBody()

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if req.async_mode:
        try:
            store.get_project(clean_slug)
            if req.chapter_slugs is not None:
                if len(req.chapter_slugs) == 0:
                    raise ValueError("chapter_slugs must contain at least one project slug when provided.")
                for raw_ch in req.chapter_slugs:
                    ch_clean = validate_slug(str(raw_ch).strip())
                    store.get_project(ch_clean)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if not resolve_ffmpeg_binary():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No working ffmpeg binary found on PATH or via imageio-ffmpeg; install ffmpeg to export Episode Reel MP4.",
            )
        job_id = f"ejob_{uuid4().hex[:10]}"
        mgr = get_job_manager(request)

        def _run_reel_job(cancel_event: Any) -> dict[str, Any]:
            def _on_progress(prog: dict[str, Any]) -> None:
                mgr.update_progress(
                    job_id,
                    progress_pct=prog.get("progress_pct"),
                    stage=prog.get("stage"),
                    detail=prog.get("detail"),
                )
                sse_bus.publish(
                    clean_slug,
                    "video.export.progress",
                    {"job_id": job_id, "slug": clean_slug, **prog},
                )

            res = export_episode_reel_video(
                primary_slug=clean_slug,
                chapter_slugs=req.chapter_slugs,
                project_store=store,
                config_manager=config_manager,
                engine_registry=engine_registry,
                aspect_ratio=req.aspect_ratio,
                fps=req.fps,
                burn_subtitles=req.burn_subtitles,
                spotlight_dim=req.spotlight_dim,
                ken_burns_zoom=req.ken_burns_zoom,
                sfx_shake=req.sfx_shake,
                include_chapter_bumpers=req.include_chapter_bumpers,
                bumper_sec=req.bumper_sec,
                voice_mode=req.voice_mode,
                include_sfx=req.include_sfx,
                include_ambient=req.include_ambient,
                include_music=req.include_music,
                voice_gain=req.voice_gain,
                sfx_gain=req.sfx_gain,
                ambient_gain=req.ambient_gain,
                music_gain=req.music_gain,
                music_theme=req.music_theme,
                dynamic_page_scores=req.dynamic_page_scores,
                chapter_music_themes=req.chapter_music_themes,
                beat_gap_sec=req.beat_gap_sec,
                synthesize_missing=req.synthesize_missing,
                requested_engine_id=req.engine_id,
                stereo=req.stereo,
                reverb_amount=req.reverb_amount,
                cancel_event=cancel_event,
                progress_cb=_on_progress,
            )
            sse_bus.publish(
                clean_slug,
                "video.export.completed",
                {
                    "job_id": job_id,
                    "slug": clean_slug,
                    "video_url": res.get("video_url"),
                    "duration_sec": res.get("duration_sec"),
                    "size_bytes": res.get("size_bytes"),
                },
            )
            return res

        mgr.submit(
            job_id,
            meta={
                "kind": "export_episode_reel",
                "slug": clean_slug,
                "stage": "queued",
                "detail": f"Queued {req.aspect_ratio} Episode Reel stitch",
            },
            fn=_run_reel_job,
            thread_name=f"panelpress-reel-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    try:
        return export_episode_reel_video(
            primary_slug=clean_slug,
            chapter_slugs=req.chapter_slugs,
            project_store=store,
            config_manager=config_manager,
            engine_registry=engine_registry,
            aspect_ratio=req.aspect_ratio,
            fps=req.fps,
            burn_subtitles=req.burn_subtitles,
            spotlight_dim=req.spotlight_dim,
            ken_burns_zoom=req.ken_burns_zoom,
            sfx_shake=req.sfx_shake,
            include_chapter_bumpers=req.include_chapter_bumpers,
            bumper_sec=req.bumper_sec,
            voice_mode=req.voice_mode,
            include_sfx=req.include_sfx,
            include_ambient=req.include_ambient,
            include_music=req.include_music,
            voice_gain=req.voice_gain,
            sfx_gain=req.sfx_gain,
            ambient_gain=req.ambient_gain,
            music_gain=req.music_gain,
            music_theme=req.music_theme,
            dynamic_page_scores=req.dynamic_page_scores,
            chapter_music_themes=req.chapter_music_themes,
            beat_gap_sec=req.beat_gap_sec,
            synthesize_missing=req.synthesize_missing,
            requested_engine_id=req.engine_id,
            stereo=req.stereo,
            reverb_amount=req.reverb_amount,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except MotionComicExportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.post(
    "/api/projects/{slug}/tone-match",
    response_model=SceneToneMatchResponse,
    response_model_by_alias=False,
)
def match_scene_tones_endpoint(
    request: Request,
    slug: str,
    body: SceneToneMatchBody,
) -> dict[str, Any]:
    """Grade drifting character panels toward their scene's tone as new, revertible takes."""
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus
    from panelpress.api.slots_render import get_render_service

    try:
        clean_slug = validate_slug(slug)
        return match_scene_tones(
            store,
            sse_bus,
            clean_slug,
            panels=body.panels,
            page_number=body.page_number,
            include_adjacent=body.include_adjacent,
            reference_panel=body.reference_panel,
            strength=body.strength,
            dry_run=body.dry_run,
            include_locked=body.include_locked,
            only_diverged=body.only_diverged,
            refresh_composite=(
                None if body.dry_run else get_render_service(request)._refresh_existing_page_composite
            ),
        )
    except (ProjectNotFoundError, SlotNotFoundError):
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Corrupt or unreadable panel image during tone match: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/api/projects/{slug}/slots/{slot_id}/active-render",
    response_model=ActiveRenderResponse,
    response_model_by_alias=False,
)
def set_slot_active_render(
    request: Request,
    slug: str,
    slot_id: str,
    body: ActiveRenderBody,
) -> dict[str, Any]:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    target_render_id = body.render_id.strip()
    if not target_render_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="render_id is required"
        )

    ts_ms = int(time.time() * 1000)
    recomposited = False
    composite_url: str | None = None
    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        page, slot = store.resolve_slot(
            project, slot_id, page_number=body.page_number
        )

        if (slot.locked or slot.approval_state == "approved") and not body.override_locked:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Slot {slot.panel_id or slot.slot_id} is locked/approved; "
                    "pass override_locked=true to switch takes."
                ),
            )

        target_render = next(
            (r for r in slot.renders if r.render_id == target_render_id),
            None,
        )
        if target_render is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Render {target_render_id!r} not found in slot {slot.panel_id or slot.slot_id}",
            )

        slot.active_render_id = target_render.render_id
        pdir = store.project_dir(clean_slug)
        if page.composite_path:
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            try:
                render_koma_page(
                    page,
                    str(page_out),
                    comic_title=project.title,
                    project_root=pdir,
                    dialogue_font=project.dialogue_font,
                    sfx_font=project.sfx_font,
                    title_font=project.title_font,
                    render_mode=project.render_mode,
                    reading_direction=project.reading_direction,
                    page_chrome=project.page_chrome,
                    harmonize_tones=project.tone_harmonization,
                    cast_names={cid: m.name for cid, m in project.cast.items()},
                )
                rel_comp = f"pages/{page_out.name}"
                page.composite_path = rel_comp
                recomposited = True
                composite_url = _file_url(clean_slug, rel_comp, ts_ms)
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Corrupt or unreadable panel image during take recomposite: {exc}",
                ) from exc

        saved = store.save_project(project)
        saved_page = saved.pages[page.page_number - 1]
        saved_slot = saved_page.slots[slot.slot_id]

    if recomposited and composite_url:
        sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": saved_page.page_number,
                "composite_url": composite_url,
                "updated_at": saved.updated_at,
            },
        )

    log_studio_event(
        "slot.active_render_switched",
        projects_dir=store.projects_dir,
        enabled=bool(saved.telemetry_enabled),
        slug=clean_slug,
        page_number=saved_page.page_number,
        slot_id=saved_slot.slot_id,
        render_id=target_render.render_id,
        model=target_render.model,
        seed=target_render.seed,
        recomposited=recomposited,
    )

    return {
        "ok": True,
        "page_number": saved_page.page_number,
        "slot": saved_slot.model_dump(mode="json"),
        "render": target_render.model_dump(mode="json"),
        "recomposited": recomposited,
        "composite_url": composite_url,
        "project": saved.model_dump(mode="json"),
    }
