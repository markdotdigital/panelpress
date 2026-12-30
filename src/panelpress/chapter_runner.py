"""Durable, resumable multi-page chapter production queue ("PanelPress Chapters")."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from PIL import UnidentifiedImageError

from panelpress.adapters.registry import EngineRegistry
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
from panelpress.audio_service import (
    auto_cast_project_voices,
    build_playback_script,
    ensure_sfx_stinger_wav,
    synthesize_text_cached,
)
from panelpress.charsheet_kit import QWEN_21_CHARSHEET_MODEL
from panelpress.compositor.export import export_project_pdf
from panelpress.compositor.koma import render_koma_page
from panelpress.config import ConfigManager
from panelpress.models import (
    CastMember,
    ChapterProductionJob,
    PageCriticReport,
    ProjectState,
    RenderRequest,
    ScriptLintReport,
    Slot,
    SlotQaRequest,
    utc_now_iso,
)
from panelpress.page_critic import audit_composited_page
from panelpress.project_store import ProjectStore, resolve_safe_repo_path, validate_slug
from panelpress.qa_service import audit_cast_sheet_image, autofix_slot_from_qa, run_slot_qa
from panelpress.render_service import (
    EngineUnavailableError,
    RenderCancelledError,
    RenderService,
    SlotLockedError,
    select_hybrid_chapter_model,
)
from panelpress.script_lint import ScriptLintError, lint_project_script
from panelpress.sse import SSEBus
from panelpress.templates_meta import is_hidden_cover_inset_slot
from panelpress.writers_room import (
    call_writers_room_adapter_chat,
    deterministic_line_editor,
    is_local_writer_engine,
    rewrite_project_dialogue_with_llm,
)


class ChapterJobConflictError(RuntimeError):
    """Raised when attempting to start or resume a chapter job that is already running."""


class GreenlightRequiredError(ValueError):
    """Raised when attempting to resume a chapter paused at Greenlight Checkpoint without approval."""


def _resolve_existing_sheet_path(paths: list[str], pdir: Path) -> Path | None:
    for sp in paths or []:
        if sp:
            resolved = resolve_safe_repo_path(sp, pdir)
            if resolved is not None and resolved.is_file():
                return resolved
    return None


def _has_existing_sheet(paths: list[str], pdir: Path) -> bool:
    return _resolve_existing_sheet_path(paths, pdir) is not None


def _has_valid_active_render(slot: Slot, pdir: Path) -> bool:
    if not slot.renders or not slot.active_render_id:
        return False
    active = next(
        (r for r in slot.renders if r.render_id == slot.active_render_id),
        None,
    )
    if active is None or not active.image_path:
        return False
    resolved = resolve_safe_repo_path(active.image_path, pdir)
    return resolved is not None and resolved.is_file()


class ChapterProductionManager:
    """Orchestrates checkpointed cast/location/panel/QA/composite/audio/PDF chapter runs."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        project_store: ProjectStore,
        sse_bus: SSEBus,
        engine_registry: EngineRegistry,
        render_service: RenderService | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.project_store = project_store
        self.sse_bus = sse_bus
        self.engine_registry = engine_registry
        self.render_service = render_service or RenderService(
            config_manager=config_manager,
            project_store=project_store,
            sse_bus=sse_bus,
            engine_registry=engine_registry,
        )
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._pause_events: dict[str, threading.Event] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._job_lint_reports: dict[str, ScriptLintReport] = {}

    def get_lint_report(self, job_id: str) -> ScriptLintReport | None:
        with self._lock:
            return self._job_lint_reports.get(job_id)

    def shutdown(self, timeout: float = 2.0) -> None:
        with self._lock:
            for ev in self._cancel_events.values():
                ev.set()
            threads = list(self._threads.values())
        for th in threads:
            if th.is_alive():
                th.join(timeout=timeout)

    def _job_path(self, clean_slug: str) -> Path:
        return self.project_store.project_dir(clean_slug) / "chapter_job.json"

    def _save_job(self, job: ChapterProductionJob) -> ChapterProductionJob:
        job.updated_at = utc_now_iso()
        target = self._job_path(job.slug)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = job.model_dump_json(indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix="chapter_job_", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
        return job

    def _load_job_raw(self, clean_slug: str) -> ChapterProductionJob | None:
        path = self._job_path(clean_slug)
        if not path.is_file():
            return None
        raw = path.read_text(encoding="utf-8")
        return ChapterProductionJob.model_validate_json(raw)

    def _emit_job_event(
        self,
        job: ChapterProductionJob,
        event_type: Literal["chapter.progress", "chapter.paused", "chapter.completed"] = "chapter.progress",
    ) -> None:
        self.sse_bus.publish(
            job.slug,
            event_type,
            {
                "project_slug": job.slug,
                "job": job.model_dump(mode="json"),
            },
        )

    def get_status(self, slug: str) -> ChapterProductionJob | None:
        clean_slug = validate_slug(slug)
        self.project_store.get_project(clean_slug)
        with self._lock:
            job = self._load_job_raw(clean_slug)
            if job is None:
                return None
            th = self._threads.get(clean_slug)
            if job.status == "running" and (th is None or not th.is_alive()):
                job.status = "paused"
                job.paused_reason = (
                    job.paused_reason
                    or "Server restarted; resume to continue from last checkpoint."
                )
                job.current_message = job.paused_reason
                self._save_job(job)
            return job

    def _estimate_total_steps(
        self,
        project: ProjectState,
        pdir: Path,
        *,
        page_start: int | None,
        page_end: int | None,
        run_writers_room: bool = False,
        run_qa: bool,
        run_audio: bool,
        export_pdf: bool,
        force_rerender: bool,
        completed_slots: set[str],
    ) -> int:
        cast_missing = sum(
            1 for m in project.cast.values() if not _has_existing_sheet(m.sheet_paths, pdir)
        )
        loc_missing = sum(
            1 for loc in project.locations.values() if not _has_existing_sheet(loc.sheet_paths, pdir)
        )
        pages = self._target_pages(project, page_start, page_end)
        pending_renders = 0
        qa_slots = 0
        for p in pages:
            for sid, sl in p.slots.items():
                if is_hidden_cover_inset_slot(p, sid):
                    continue
                qa_slots += 1
                if sl.locked or sl.approval_state == "approved":
                    continue
                if force_rerender:
                    if sl.panel_id not in completed_slots:
                        pending_renders += 1
                elif not _has_valid_active_render(sl, pdir):
                    pending_renders += 1
        return (
            (1 if run_writers_room else 0)
            + cast_missing
            + loc_missing
            + pending_renders
            + (qa_slots if run_qa else 0)
            + len(pages)
            + (1 if run_audio else 0)
            + (1 if export_pdf else 0)
        )

    def _target_pages(
        self,
        project: ProjectState,
        page_start: int | None,
        page_end: int | None,
    ) -> list[Any]:
        start = page_start or 1
        end = page_end or len(project.pages)
        if start < 1 or end < start or start > len(project.pages):
            raise ValueError(
                f"Invalid page range {start}..{end} for project with {len(project.pages)} pages"
            )
        return [
            p
            for p in sorted(project.pages, key=lambda pg: pg.page_number)
            if start <= p.page_number <= end
        ]

    def start(
        self,
        slug: str,
        *,
        routing_mode: Literal["hybrid", "project_default"] = "hybrid",
        engine_id: str | None = None,
        cast_sheet_model: str | None = None,
        greenlight_checkpoint: bool = False,
        pipeline_mode: Literal["overlapped", "sequential"] = "overlapped",
        auto_clean_script: bool = True,
        strict_lint: bool = False,
        audit_existing_cast_sheets: bool | None = None,
        run_writers_room: bool = False,
        writers_room_engine_id: str | None = None,
        run_qa: bool = True,
        max_autofix_per_slot: int = 1,
        run_audio: bool = True,
        export_pdf: bool = True,
        force_rerender: bool = False,
        page_start: int | None = None,
        page_end: int | None = None,
    ) -> ChapterProductionJob:
        clean_slug = validate_slug(slug)
        pdir = self.project_store.project_dir(clean_slug)

        with self._lock:
            existing_th = self._threads.get(clean_slug)
            existing_job = self._load_job_raw(clean_slug)
            if existing_th is not None and existing_th.is_alive():
                raise ChapterJobConflictError(
                    f"Chapter production job is already running for {clean_slug!r}"
                )
            if existing_job is not None and existing_job.status == "running" and existing_th is not None and existing_th.is_alive():
                raise ChapterJobConflictError(
                    f"Chapter production job is already running for {clean_slug!r}"
                )

        # R4 Pre-Render Script Lint Gate
        with self.project_store.get_lock(clean_slug):
            project = self.project_store.get_project(clean_slug)
            self._target_pages(project, page_start, page_end)
            lint_report = lint_project_script(project, auto_clean=auto_clean_script)
            if strict_lint and lint_report.blocking_count > 0:
                raise ScriptLintError(
                    f"Pre-render script lint failed with {lint_report.blocking_count} blocking issue(s).",
                    report=lint_report,
                )
            if lint_report.auto_cleaned_count > 0:
                project = self.project_store.save_project(project)

        lint_warnings = [
            f"[{iss.code}] {iss.location}: {iss.message}"
            for iss in lint_report.issues
            if iss.severity in {"blocking", "warning"}
        ]

        with self._lock:
            existing_th = self._threads.get(clean_slug)
            existing_job = self._load_job_raw(clean_slug)
            if existing_th is not None and existing_th.is_alive():
                raise ChapterJobConflictError(
                    f"Chapter production job is already running for {clean_slug!r}"
                )
            if existing_job is not None and existing_job.status == "running" and existing_th is not None and existing_th.is_alive():
                raise ChapterJobConflictError(
                    f"Chapter production job is already running for {clean_slug!r}"
                )

            total_steps = self._estimate_total_steps(
                project,
                pdir,
                page_start=page_start,
                page_end=page_end,
                run_writers_room=bool(run_writers_room),
                run_qa=run_qa,
                run_audio=run_audio,
                export_pdf=export_pdf,
                force_rerender=force_rerender,
                completed_slots=set(),
            )
            job = ChapterProductionJob(
                slug=clean_slug,
                status="running",
                stage="writers_room" if run_writers_room else "cast_sheets",
                routing_mode=routing_mode,
                engine_id=engine_id,
                cast_sheet_model=str(cast_sheet_model).strip() if cast_sheet_model else None,
                greenlight_checkpoint=bool(greenlight_checkpoint),
                greenlight_approved=False,
                auto_clean_script=bool(auto_clean_script),
                strict_lint=bool(strict_lint),
                audit_existing_cast_sheets=audit_existing_cast_sheets,
                pipeline_mode=pipeline_mode,
                run_writers_room=bool(run_writers_room),
                writers_room_engine_id=str(writers_room_engine_id).strip() if writers_room_engine_id else None,
                run_qa=run_qa,
                max_autofix_per_slot=max_autofix_per_slot,
                run_audio=run_audio,
                export_pdf=export_pdf,
                force_rerender=force_rerender,
                page_start=page_start,
                page_end=page_end,
                total_steps=max(1, total_steps),
                completed_steps=0,
                lint_warnings=lint_warnings,
                current_message="Starting chapter production queue...",
            )
            self._job_lint_reports[job.job_id] = lint_report
            self._save_job(job)
            self._spawn_worker_locked(clean_slug, job.job_id)

        self._emit_job_event(job, "chapter.progress")
        return job

    def approve_greenlight(self, slug: str) -> ChapterProductionJob:
        """Approve a Greenlight Checkpoint pause and resume chapter production."""
        clean_slug = validate_slug(slug)
        self.project_store.get_project(clean_slug)
        with self._lock:
            existing_th = self._threads.get(clean_slug)
            if existing_th is not None and existing_th.is_alive():
                raise ChapterJobConflictError(
                    f"Chapter production job is already running for {clean_slug!r}"
                )
            job = self._load_job_raw(clean_slug)
            if job is None:
                raise FileNotFoundError(f"No chapter production job found for {clean_slug!r}")
            if job.status != "paused_greenlight":
                raise ValueError(
                    f"Chapter job {job.job_id} has status {job.status!r}, expected 'paused_greenlight'."
                )
            job.greenlight_approved = True
            self._save_job(job)
        return self.resume(clean_slug)

    def resume(self, slug: str) -> ChapterProductionJob:
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        pdir = self.project_store.project_dir(clean_slug)
        with self._lock:
            existing_th = self._threads.get(clean_slug)
            if existing_th is not None and existing_th.is_alive():
                raise ChapterJobConflictError(
                    f"Chapter production job is already running for {clean_slug!r}"
                )
            job = self._load_job_raw(clean_slug)
            if job is None:
                raise FileNotFoundError(f"No chapter production job found for {clean_slug!r}")
            if job.status == "paused_greenlight" and not job.greenlight_approved:
                raise GreenlightRequiredError(
                    "Chapter is awaiting Greenlight approval; call POST /chapter/greenlight to continue."
                )
            if job.status in {"completed", "cancelled"}:
                raise ValueError(
                    f"Chapter job {job.job_id} is {job.status!r}; start a new chapter job instead."
                )

            rem = self._estimate_total_steps(
                project,
                pdir,
                page_start=job.page_start,
                page_end=job.page_end,
                run_writers_room=bool(job.run_writers_room and job.stage == "writers_room"),
                run_qa=job.run_qa,
                run_audio=job.run_audio,
                export_pdf=job.export_pdf,
                force_rerender=job.force_rerender,
                completed_slots=set(job.completed_slots),
            )
            job.status = "running"
            job.paused_reason = None
            job.paused_engine_id = None
            job.error = None
            job.finished_at = None
            job.total_steps = max(job.completed_steps + rem, job.total_steps, 1)
            job.current_message = "Resuming chapter production from checkpoint..."
            self._save_job(job)
            self._spawn_worker_locked(clean_slug, job.job_id)

        self._emit_job_event(job, "chapter.progress")
        return job

    def pause(self, slug: str) -> ChapterProductionJob:
        clean_slug = validate_slug(slug)
        self.project_store.get_project(clean_slug)
        with self._lock:
            job = self._load_job_raw(clean_slug)
            if job is None:
                raise FileNotFoundError(f"No chapter production job found for {clean_slug!r}")
            pause_ev = self._pause_events.get(clean_slug)
            th = self._threads.get(clean_slug)
            if th is not None and th.is_alive() and pause_ev is not None:
                pause_ev.set()
                job.current_message = "Pause requested; stopping cleanly after active step..."
                self._save_job(job)
                return job
            if job.status == "running":
                job.status = "paused"
                job.paused_reason = "Paused by operator."
                self._save_job(job)
            return job

    def cancel(self, slug: str) -> ChapterProductionJob:
        clean_slug = validate_slug(slug)
        self.project_store.get_project(clean_slug)
        with self._lock:
            job = self._load_job_raw(clean_slug)
            if job is None:
                raise FileNotFoundError(f"No chapter production job found for {clean_slug!r}")
            cancel_ev = self._cancel_events.get(clean_slug)
            th = self._threads.get(clean_slug)
            if cancel_ev is not None:
                cancel_ev.set()
            if th is not None and th.is_alive():
                job.current_message = "Cancellation requested..."
                self._save_job(job)
                return job
            job.status = "cancelled"
            job.finished_at = utc_now_iso()
            job.current_message = "Chapter production cancelled."
            self._save_job(job)
        self._emit_job_event(job, "chapter.paused")
        return job

    def _spawn_worker_locked(self, clean_slug: str, job_id: str) -> None:
        pause_ev = threading.Event()
        cancel_ev = threading.Event()
        self._pause_events[clean_slug] = pause_ev
        self._cancel_events[clean_slug] = cancel_ev
        th = threading.Thread(
            target=self._run_job_worker,
            args=(clean_slug, job_id, pause_ev, cancel_ev),
            name=f"chapter-runner-{clean_slug}",
            daemon=True,
        )
        self._threads[clean_slug] = th
        th.start()

    def _check_interrupted(
        self,
        job: ChapterProductionJob,
        pause_ev: threading.Event,
        cancel_ev: threading.Event,
    ) -> bool:
        if cancel_ev.is_set():
            job.status = "cancelled"
            job.finished_at = utc_now_iso()
            job.current_message = "Chapter production cancelled."
            self._save_job(job)
            self._emit_job_event(job, "chapter.paused")
            return True
        if pause_ev.is_set():
            job.status = "paused"
            job.paused_reason = "Paused by operator."
            job.current_message = "Paused cleanly at checkpoint."
            self._save_job(job)
            self._emit_job_event(job, "chapter.paused")
            return True
        return False

    def _handle_approval_pause(
        self,
        job: ChapterProductionJob,
        exc: ApprovalRequiredError | HeadroomIneligibleError,
    ) -> None:
        job.status = "paused_approval"
        job.paused_reason = str(exc)
        job.paused_engine_id = getattr(exc, "engine_id", None)
        job.current_message = f"Waiting for human engine approval: {exc}"
        self._save_job(job)
        self._emit_job_event(job, "chapter.paused")

    def _get_installed_models(self, project: ProjectState, engine_id: str | None) -> list[str]:
        target_eid = engine_id or project.default_image_engine_id or "blueprint-local"
        eng = self.config_manager.get_engine(target_eid)
        if eng is None or not eng.enabled:
            return []
        if eng.adapter in {"fal_ai", "gemini_image", "openai_image", "runpod_serverless"}:
            probe = self.engine_registry.cached_probe(eng)
            models = [
                str(m).strip()
                for m in (getattr(probe, "models", None) or [])
                if str(m).strip()
            ]
            if eng.default_model and eng.default_model not in models:
                models.insert(0, eng.default_model)
            if not models:
                if eng.adapter == "fal_ai":
                    from panelpress.adapters.fal_ai import FAL_CATALOG_MODELS

                    models = list(FAL_CATALOG_MODELS)
                elif eng.adapter == "gemini_image":
                    from panelpress.adapters.gemini_image import GEMINI_IMAGE_CATALOG_MODELS

                    models = list(GEMINI_IMAGE_CATALOG_MODELS)
            return models
        if eng.adapter not in {"draw_things_grpc", "comfyui"}:
            return [eng.default_model] if eng.default_model else []
        probe = self.engine_registry.cached_probe(eng)
        if probe is None or (
            eng.adapter == "comfyui" and getattr(probe, "status", None) == "unknown"
        ):
            try:
                probe = self.engine_registry.probe(eng)
            except Exception:
                probe = None
        if probe is None:
            return [eng.default_model] if eng.default_model else []
        models = [
            str(m).strip()
            for m in (getattr(probe, "models", None) or [])
            if str(m).strip()
        ]
        inv = getattr(probe, "inventory", None)
        if not models and isinstance(inv, dict):
            for item in inv.get("models") or []:
                if isinstance(item, dict):
                    f = str(item.get("file") or item.get("name") or "").strip()
                    if f:
                        models.append(f)
        if eng.adapter == "comfyui":
            return models or ([eng.default_model] if eng.default_model else [])
        return models

    def _resolve_slot_model_for_job(
        self,
        *,
        pg: Any,
        sl: Slot,
        project: ProjectState,
        pdir: Path,
        job: ChapterProductionJob,
        target_eng: Any,
        installed_models: list[str],
        fallback_model: str | None,
        uniform_project_model: bool,
    ) -> str | None:
        chosen_model: str | None = sl.model
        if (
            job.routing_mode == "hybrid"
            and target_eng is not None
            and target_eng.adapter in {"draw_things_grpc", "comfyui"}
            and (not sl.model or uniform_project_model)
        ):
            routing_slot = (
                sl.model_copy(update={"model": None})
                if uniform_project_model
                else sl
            )
            chosen_model = select_hybrid_chapter_model(
                page=pg,
                slot=routing_slot,
                project=project,
                pdir=pdir,
                installed_models=installed_models,
                fallback_model=sl.model or fallback_model,
            )
        elif (
            not chosen_model
            and target_eng is not None
            and target_eng.adapter in {"fal_ai", "gemini_image", "openai_image"}
        ):
            chosen_model = fallback_model
        return chosen_model

    def _composite_and_critic_page(
        self,
        *,
        clean_slug: str,
        pdir: Path,
        page_number: int,
        job: ChapterProductionJob,
        ts_ms: int,
    ) -> PageCriticReport:
        meta_out: dict[str, Any] = {}
        with self.project_store.get_lock(clean_slug):
            fresh = self.project_store.get_project(clean_slug)
            fresh_pg = next(p for p in fresh.pages if p.page_number == page_number)
            page_out = pdir / "pages" / f"page_{page_number:03d}.png"
            render_koma_page(
                fresh_pg,
                str(page_out),
                comic_title=fresh.title,
                project_root=pdir,
                metadata_out=meta_out,
                dialogue_font=fresh.dialogue_font,
                sfx_font=fresh.sfx_font,
                title_font=fresh.title_font,
                render_mode=fresh.render_mode,
                reading_direction=fresh.reading_direction,
                page_chrome=fresh.page_chrome,
                harmonize_tones=fresh.tone_harmonization,
                cast_names={cid: m.name for cid, m in fresh.cast.items()},
            )
            fresh_pg.composite_path = f"pages/{page_out.name}"
            saved = self.project_store.save_project(fresh)
            adj_pg = next(
                (p for p in fresh.pages if p.page_number == page_number - 1),
                None,
            )

        self.sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": page_number,
                "composite_url": f"/api/projects/{clean_slug}/files/pages/{page_out.name}?v={ts_ms}",
                "updated_at": saved.updated_at,
            },
        )

        # R2 Post-Composite Page Critic runs OUTSIDE project_store.get_lock so VLM never blocks reads/writes
        critic_report = audit_composited_page(
            fresh_pg,
            page_out,
            meta_out,
            adjacent_page=adj_pg,
            project=fresh,
            project_dir=pdir,
            config_manager=self.config_manager,
            engine_registry=self.engine_registry,
            use_vlm=True,
        )
        with self.project_store.get_lock(clean_slug):
            fresh2 = self.project_store.get_project(clean_slug)
            fresh2_pg = next(p for p in fresh2.pages if p.page_number == page_number)
            fresh2_pg.critic_report = critic_report
            self.project_store.save_project(fresh2)

        job.page_critic_reports[page_number] = critic_report
        if not critic_report.passed:
            job.qa_warnings.append(
                f"Page {page_number} critic flagged {len(critic_report.issues)} issue(s) (score={critic_report.score})"
            )
        self.sse_bus.publish(
            clean_slug,
            "page.critic_completed",
            {
                "project_slug": clean_slug,
                "page_number": page_number,
                "report": critic_report.model_dump(mode="json"),
            },
        )
        return critic_report

    def _resolve_writers_room_engine(
        self,
        project: ProjectState,
        requested_engine_id: str | None,
    ) -> tuple[Any, Any]:
        cfg = self.config_manager.load()
        ordered_ids: list[str] = []
        if requested_engine_id and requested_engine_id.strip():
            ordered_ids.append(requested_engine_id.strip())
        if project.default_writer_engine_id and project.default_writer_engine_id not in ordered_ids:
            ordered_ids.append(project.default_writer_engine_id)
        candidates: list[Any] = []
        for eid in ordered_ids:
            eng = next((e for e in cfg.engines if e.id == eid), None)
            if eng is not None:
                candidates.append(eng)
        if not (requested_engine_id and requested_engine_id.strip()):
            for e in cfg.engines:
                if e.id not in ordered_ids:
                    candidates.append(e)
        for eng in candidates:
            if not eng.enabled or eng.role not in {"writer", "both"} or eng.adapter == "blueprint":
                continue
            adapter = self.engine_registry.get_writer_adapter(eng.adapter)
            if adapter is not None:
                return eng, adapter
        return None, None

    def _run_job_worker(
        self,
        clean_slug: str,
        job_id: str,
        pause_ev: threading.Event,
        cancel_ev: threading.Event,
    ) -> None:
        try:
            job = self._load_job_raw(clean_slug)
            if job is None or job.job_id != job_id:
                return
            pdir = self.project_store.project_dir(clean_slug)

            # 0. Optional 4-Pass Writers' Room Dialogue Polish (opt-in via run_writers_room=True)
            if job.run_writers_room and job.stage == "writers_room":
                if self._check_interrupted(job, pause_ev, cancel_ev):
                    return
                job.stage = "writers_room"
                job.current_message = "Running 4-Pass Writers' Room (Spine -> Beats -> Dialogue -> Cold-Reader)..."
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                try:
                    working = self.project_store.get_project(clean_slug).model_copy(deep=True)
                    writer_eng, writer_adapter = self._resolve_writers_room_engine(
                        working, job.writers_room_engine_id
                    )
                    if writer_eng is not None and writer_adapter is not None:
                        ch_fast_local = is_local_writer_engine(writer_eng)

                        def _ch_wr_call(system_prompt: str, user_prompt: str) -> str:
                            pkind: Literal["spine", "dialogue", "cold_reader"] = "dialogue"
                            sys_head = system_prompt[:120].upper()
                            if "COLD-READER" in sys_head:
                                pkind = "cold_reader"
                            elif "PASS 1" in sys_head or "PASS 2" in sys_head:
                                pkind = "spine"
                            clean_txt, _ = call_writers_room_adapter_chat(
                                writer_adapter,
                                writer_eng,
                                [
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": user_prompt},
                                ],
                                temperature=0.25 if pkind == "cold_reader" else 0.45,
                                fast_local=ch_fast_local,
                                pass_kind=pkind,
                            )
                            return clean_txt

                        def _ch_wr_progress(_pct: float, detail: str) -> None:
                            if pause_ev.is_set() or cancel_ev.is_set():
                                return
                            job.current_message = detail
                            self._save_job(job)
                            self._emit_job_event(job, "chapter.progress")

                        class _WritersRoomInterruptSignal:
                            def is_set(self) -> bool:
                                return cancel_ev.is_set() or pause_ev.is_set()

                        rewrite_project_dialogue_with_llm(
                            working,
                            llm_call=_ch_wr_call,
                            max_editor_passes=1 if ch_fast_local else 2,
                            pipeline_mode="full_4pass",
                            run_cold_reader=True,
                            fast_local=ch_fast_local,
                            progress_cb=_ch_wr_progress,
                            cancel_event=_WritersRoomInterruptSignal(),
                        )
                    else:
                        deterministic_line_editor(working)
                        job.qa_warnings.append(
                            "Writers' Room ran in deterministic-only mode (no enabled writer LLM configured)."
                        )

                    with self.project_store.get_lock(clean_slug):
                        fresh = self.project_store.get_project(clean_slug)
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
                        self.project_store.save_project(fresh)
                except Exception as wr_exc:
                    if cancel_ev.is_set() or pause_ev.is_set():
                        if self._check_interrupted(job, pause_ev, cancel_ev):
                            return
                    job.qa_warnings.append(
                        f"Writers' Room stage partial/skipped: {str(wr_exc)[:160]}"
                    )
                job.completed_steps += 1
                job.stage = "cast_sheets"
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")

            # 1. Cast sheets (missing generation + R1 pre-chapter QA/auto-reroll for existing sheets)
            if self._check_interrupted(job, pause_ev, cancel_ev):
                return
            project = self.project_store.get_project(clean_slug)
            use_qwen_cs = str(job.cast_sheet_model or "").strip() == QWEN_21_CHARSHEET_MODEL
            missing_cast = [
                m
                for m in project.cast.values()
                if not _has_existing_sheet(m.sheet_paths, pdir)
            ]
            newly_generated_cast_ids: set[str] = set()
            if missing_cast:
                job.stage = "cast_sheets"
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                for member in missing_cast:
                    if self._check_interrupted(job, pause_ev, cancel_ev):
                        return
                    job.current_message = f"Generating cast sheet for {member.name}..."
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")
                    self.render_service.render_cast_sheet(
                        clean_slug,
                        member.id,
                        engine_id=job.engine_id,
                        model=job.cast_sheet_model,
                        use_qwen_charsheet=use_qwen_cs,
                        cancel_event=cancel_ev,
                    )
                    newly_generated_cast_ids.add(member.id)
                    job.completed_steps += 1
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")

            should_audit_existing = (
                job.audit_existing_cast_sheets is True
                or (job.run_qa and job.audit_existing_cast_sheets is not False)
            )
            if should_audit_existing:
                project = self.project_store.get_project(clean_slug)
                for member in list(project.cast.values()):
                    if member.id in newly_generated_cast_ids:
                        continue
                    sheet_path = _resolve_existing_sheet_path(member.sheet_paths, pdir)
                    if sheet_path is None:
                        continue
                    if member.latest_sheet_qa is not None and bool(member.latest_sheet_qa.passed):
                        continue
                    if self._check_interrupted(job, pause_ev, cancel_ev):
                        return
                    job.stage = "cast_sheets"
                    job.current_message = f"Auditing existing cast sheet for {member.name}..."
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")
                    try:
                        qa_dict = audit_cast_sheet_image(
                            sheet_path=sheet_path,
                            member=member,
                            config_manager=self.config_manager,
                            engine_registry=self.engine_registry,
                            use_vlm=True,
                            expected_layout=member.sheet_layout,
                            render_mode=project.render_mode,
                            project=project,
                        )
                    except Exception as qa_exc:
                        job.qa_warnings.append(
                            f"Existing cast sheet QA skipped for {member.id}: {str(qa_exc)[:120]}"
                        )
                        continue

                    defects = list(qa_dict.get("defects") or [])
                    is_flat_placeholder = "blank_or_flat_canvas" in defects
                    if not bool(qa_dict.get("passed", True)) and (
                        not is_flat_placeholder or job.audit_existing_cast_sheets is True
                    ):
                        job.current_message = f"Auto-rerolling cast sheet for {member.name}..."
                        self._save_job(job)
                        self._emit_job_event(job, "chapter.progress")
                        self.render_service.render_cast_sheet(
                            clean_slug,
                            member.id,
                            engine_id=job.engine_id,
                            model=job.cast_sheet_model,
                            use_qwen_charsheet=use_qwen_cs,
                            cancel_event=cancel_ev,
                        )
                    elif bool(qa_dict.get("passed", True)):
                        from panelpress.models import CastSheetQaReport

                        rel_sheet = str(sheet_path.resolve().relative_to(pdir.resolve()))
                        with self.project_store.get_lock(clean_slug):
                            fresh_p = self.project_store.get_project(clean_slug)
                            fresh_m: CastMember | None = fresh_p.cast.get(member.id)
                            if fresh_m is not None:
                                fresh_m.latest_sheet_qa = CastSheetQaReport.model_validate(
                                    {**qa_dict, "sheet_path": rel_sheet}
                                )
                                self.project_store.save_project(fresh_p)

            # 2. Location establishing plates
            if self._check_interrupted(job, pause_ev, cancel_ev):
                return
            project = self.project_store.get_project(clean_slug)
            missing_locs = [
                loc
                for loc in project.locations.values()
                if not _has_existing_sheet(loc.sheet_paths, pdir)
            ]
            if missing_locs:
                job.stage = "location_sheets"
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                for loc in missing_locs:
                    if self._check_interrupted(job, pause_ev, cancel_ev):
                        return
                    job.current_message = f"Generating location plate for {loc.name}..."
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")
                    self.render_service.render_location_sheet(
                        clean_slug,
                        loc.id,
                        engine_id=job.engine_id,
                        cancel_event=cancel_ev,
                    )
                    job.completed_steps += 1
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")

            # Shared routing setup for Greenlight Checkpoint and Stage 3 render_pages
            project = self.project_store.get_project(clean_slug)
            pages = self._target_pages(project, job.page_start, job.page_end)
            installed_models = self._get_installed_models(project, job.engine_id)
            target_eid = job.engine_id or project.default_image_engine_id or "blueprint-local"
            target_eng = self.config_manager.get_engine(target_eid)
            fallback_model = target_eng.default_model if target_eng else None

            all_slot_models = [
                str(s.model).strip()
                for p in project.pages
                for s in p.slots.values()
                if s.model
            ]
            total_project_slots = sum(len(p.slots) for p in project.pages)
            uniform_project_model = (
                len(all_slot_models) == total_project_slots
                and len(set(all_slot_models)) == 1
                and total_project_slots >= 2
            )

            # R1 Optional Greenlight Checkpoint after cast sheets + location plates + Page 1 preview
            if job.greenlight_checkpoint and not job.greenlight_approved:
                if self._check_interrupted(job, pause_ev, cancel_ev):
                    return
                sorted_all_pages = sorted(project.pages, key=lambda pg: pg.page_number)
                preview_page = (
                    sorted_all_pages[0]
                    if (
                        job.page_start is None
                        or job.page_start == 1
                        or str(getattr(sorted_all_pages[0], "template_id", "")).strip().lower()
                        in {"front_cover_hero", "back_cover_dossier"}
                    )
                    else pages[0]
                )
                job.stage = "greenlight_checkpoint"
                job.current_page = preview_page.page_number
                job.current_message = (
                    f"Rendering Greenlight preview Page {preview_page.page_number}..."
                )
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")

                completed_set = set(job.completed_slots)
                for sid, sl in preview_page.slots.items():
                    if is_hidden_cover_inset_slot(preview_page, sid):
                        continue
                    if sl.locked or sl.approval_state == "approved":
                        continue
                    already_done = (
                        sl.panel_id in completed_set
                        if job.force_rerender
                        else _has_valid_active_render(sl, pdir)
                    )
                    if not already_done:
                        if self._check_interrupted(job, pause_ev, cancel_ev):
                            return
                        chosen_m = self._resolve_slot_model_for_job(
                            pg=preview_page,
                            sl=sl,
                            project=project,
                            pdir=pdir,
                            job=job,
                            target_eng=target_eng,
                            installed_models=installed_models,
                            fallback_model=fallback_model,
                            uniform_project_model=uniform_project_model,
                        )
                        job.current_slot_id = sid
                        job.current_model = chosen_m
                        job.current_message = (
                            f"Greenlight preview: rendering p{preview_page.page_number}_{sid}"
                        )
                        self._save_job(job)
                        self._emit_job_event(job, "chapter.progress")
                        try:
                            self.render_service.render_slot(
                                clean_slug,
                                sid,
                                RenderRequest(
                                    page_number=preview_page.page_number,
                                    engine_id=job.engine_id,
                                    model=chosen_m,
                                    run_qa=False,
                                    override_locked=False,
                                ),
                                cancel_event=cancel_ev,
                            )
                        except SlotLockedError:
                            continue
                        if sl.panel_id not in job.completed_slots:
                            job.completed_slots.append(sl.panel_id)
                        job.completed_steps += 1
                        self._save_job(job)
                        self._emit_job_event(job, "chapter.progress")

                self._composite_and_critic_page(
                    clean_slug=clean_slug,
                    pdir=pdir,
                    page_number=preview_page.page_number,
                    job=job,
                    ts_ms=int(time.time() * 1000),
                )
                job.status = "paused_greenlight"
                job.stage = "greenlight_checkpoint"
                job.current_page = preview_page.page_number
                job.current_slot_id = None
                job.current_model = None
                job.paused_reason = (
                    "Greenlight Checkpoint: review cast sheets, location plates, and Page 1 "
                    "before rendering remaining pages."
                )
                job.current_message = job.paused_reason
                self._save_job(job)
                self._emit_job_event(job, "chapter.paused")
                return

            # R3 Voice casting before render_pages so pipelined TTS uses exact cast cache keys
            if job.run_audio:
                if self._check_interrupted(job, pause_ev, cancel_ev):
                    return
                try:
                    auto_cast_project_voices(
                        slug=clean_slug,
                        project_store=self.project_store,
                        config_manager=self.config_manager,
                        engine_registry=self.engine_registry,
                        overwrite=False,
                    )
                except Exception as cast_exc:
                    job.qa_warnings.append(
                        f"Pre-render voice casting skipped: {str(cast_exc)[:120]}"
                    )

            # 3. Render panels (scene/3-page chunked & grouped by model checkpoint)
            if self._check_interrupted(job, pause_ev, cancel_ev):
                return
            project = self.project_store.get_project(clean_slug)
            pages = self._target_pages(project, job.page_start, job.page_end)

            pending_items: list[tuple[str, int, str, str, str | None]] = []
            completed_set = set(job.completed_slots)
            for pg in pages:
                for sid, sl in pg.slots.items():
                    if is_hidden_cover_inset_slot(pg, sid):
                        continue
                    if sl.locked or sl.approval_state == "approved":
                        continue
                    already_done = (
                        sl.panel_id in completed_set
                        if job.force_rerender
                        else _has_valid_active_render(sl, pdir)
                    )
                    if already_done:
                        continue
                    chosen_model = self._resolve_slot_model_for_job(
                        pg=pg,
                        sl=sl,
                        project=project,
                        pdir=pdir,
                        job=job,
                        target_eng=target_eng,
                        installed_models=installed_models,
                        fallback_model=fallback_model,
                        uniform_project_model=uniform_project_model,
                    )
                    pending_items.append(
                        (
                            str(chosen_model or ""),
                            pg.page_number,
                            sid,
                            sl.panel_id,
                            chosen_model,
                        )
                    )
            pending_items.sort(key=lambda item: (item[0], item[1], item[2]))

            overlapped_attempted_qa: set[str] = set()
            if pending_items:
                job.stage = "render_pages"
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")

                can_overlap = (
                    job.pipeline_mode == "overlapped"
                    and (target_eng is None or target_eng.adapter != "tiiny_ai")
                )

                if not can_overlap:
                    for _msort, pnum, sid, panel_id, chosen_model in pending_items:
                        if self._check_interrupted(job, pause_ev, cancel_ev):
                            return
                        job.current_page = pnum
                        job.current_slot_id = sid
                        job.current_model = chosen_model
                        job.current_message = (
                            f"Rendering p{pnum}_{sid}"
                            + (f" ({chosen_model})" if chosen_model else "")
                        )
                        self._save_job(job)
                        self._emit_job_event(job, "chapter.progress")
                        try:
                            self.render_service.render_slot(
                                clean_slug,
                                sid,
                                RenderRequest(
                                    page_number=pnum,
                                    engine_id=job.engine_id,
                                    model=chosen_model,
                                    run_qa=False,
                                    override_locked=False,
                                ),
                                cancel_event=cancel_ev,
                            )
                        except SlotLockedError:
                            continue
                        if panel_id not in job.completed_slots:
                            job.completed_slots.append(panel_id)
                        job.completed_steps += 1
                        self._save_job(job)
                        self._emit_job_event(job, "chapter.progress")
                else:
                    # R3 Overlapped Primary GPU + Async NPU QA/TTS + Hot-VRAM Autofix Barrier
                    remaining_slots_by_page: dict[int, set[str]] = {}
                    for _msort, pnum, sid, _pid, _cm in pending_items:
                        remaining_slots_by_page.setdefault(pnum, set()).add(sid)

                    page_tts_beats: dict[int, list[dict[str, Any]]] = {}
                    if job.run_audio:
                        try:
                            fresh_for_tts = self.project_store.get_project(clean_slug)
                            pre_script = build_playback_script(
                                fresh_for_tts,
                                pdir,
                                voice_mode="cast",
                                config_manager=self.config_manager,
                                engine_registry=self.engine_registry,
                                requested_engine_id=fresh_for_tts.default_tts_engine_id,
                            )
                            for b in pre_script.get("beats", []):
                                if b.get("kind") != "silent_panel" and not b.get("cached"):
                                    bpnum = int(b.get("page_number") or 0)
                                    page_tts_beats.setdefault(bpnum, []).append(b)
                        except Exception as tts_prep_exc:
                            job.qa_warnings.append(
                                f"Pipelined TTS prep skipped: {str(tts_prep_exc)[:120]}"
                            )

                    # Group pending_items by checkpoint key while preserving sorted batch order
                    batches: list[tuple[str | None, list[tuple[str, int, str, str, str | None]]]] = []
                    for item in pending_items:
                        mkey = item[4]
                        if not batches or batches[-1][0] != mkey:
                            batches.append((mkey, [item]))
                        else:
                            batches[-1][1].append(item)

                    def _run_pipelined_qa_task(pnum_t: int, sid_t: str) -> dict[str, Any]:
                        return run_slot_qa(
                            slug=clean_slug,
                            slot_id_or_panel_id=sid_t,
                            req=SlotQaRequest(
                                page_number=pnum_t,
                                use_vlm=True,
                                auto_reroll=False,
                            ),
                            config_manager=self.config_manager,
                            project_store=self.project_store,
                            engine_registry=self.engine_registry,
                            render_service=self.render_service,
                        )

                    def _run_pipelined_tts_task(beat_t: dict[str, Any]) -> dict[str, Any]:
                        if beat_t.get("kind") == "sfx":
                            return ensure_sfx_stinger_wav(
                                clean_slug,
                                pdir,
                                str(beat_t.get("sfx_text") or beat_t.get("text") or "THUD"),
                                cache_key=beat_t.get("cache_key") or None,
                            )
                        from panelpress.audio_service import resolve_beat_tts_engine_id
                        from panelpress.project_store import resolve_safe_repo_path

                        proj_t = self.project_store.get_project(clean_slug)
                        cid_t = str(beat_t.get("cast_id") or "").strip()
                        cm_t = proj_t.cast.get(cid_t) if cid_t else None
                        ref_p = (
                            resolve_safe_repo_path(cm_t.voice_ref_audio_path, pdir)
                            if (cm_t is not None and cm_t.voice_ref_audio_path)
                            else None
                        )
                        eff_spd = float(cm_t.voice_speed if cm_t is not None else 1.0) * float(
                            beat_t.get("prosody_speed_mult") or 1.0
                        )
                        b_eid = resolve_beat_tts_engine_id(
                            proj_t,
                            cm_t,
                            voice_mode="cast",
                            requested_engine_id=proj_t.default_tts_engine_id,
                        )
                        return synthesize_text_cached(
                            project_slug=clean_slug,
                            project_dir=pdir,
                            text=str(beat_t["text"]),
                            instruct=str(beat_t.get("voice_instruct") or ""),
                            config_manager=self.config_manager,
                            engine_registry=self.engine_registry,
                            requested_engine_id=b_eid,
                            style=str(beat_t.get("style") or "speech"),
                            speaker=str(beat_t.get("speaker") or ""),
                            voice=cm_t.voice_id if (cm_t is not None and cm_t.voice_id) else None,
                            speed=eff_spd,
                            exaggeration=float(cm_t.voice_exaggeration) if cm_t is not None else 0.5,
                            cfg_weight=float(cm_t.voice_cfg_weight) if cm_t is not None else 0.5,
                            ref_audio=ref_p,
                            ref_text=(cm_t.voice_ref_text or "") if cm_t is not None else "",
                        )

                    tts_futures: list[Future[dict[str, Any]]] = []
                    executor = ThreadPoolExecutor(max_workers=2)
                    try:
                        for batch_model, batch_items in batches:
                            batch_qa_futures: list[tuple[int, str, str, Future[dict[str, Any]]]] = []
                            for _msort, pnum, sid, panel_id, chosen_model in batch_items:
                                if self._check_interrupted(job, pause_ev, cancel_ev):
                                    return
                                slot_eid = (
                                    project.pages[pnum - 1].slots[sid].engine_id
                                    if 1 <= pnum <= len(project.pages) and sid in project.pages[pnum - 1].slots
                                    else None
                                ) or job.engine_id or project.default_image_engine_id or "blueprint-local"
                                slot_eng = self.config_manager.get_engine(slot_eid)
                                slot_is_tiiny = slot_eng is not None and slot_eng.adapter == "tiiny_ai"

                                job.current_page = pnum
                                job.current_slot_id = sid
                                job.current_model = chosen_model
                                job.current_message = (
                                    f"Rendering p{pnum}_{sid}"
                                    + (f" ({chosen_model})" if chosen_model else "")
                                )
                                self._save_job(job)
                                self._emit_job_event(job, "chapter.progress")
                                try:
                                    self.render_service.render_slot(
                                        clean_slug,
                                        sid,
                                        RenderRequest(
                                            page_number=pnum,
                                            engine_id=job.engine_id,
                                            model=chosen_model,
                                            run_qa=False,
                                            override_locked=False,
                                        ),
                                        cancel_event=cancel_ev,
                                    )
                                except SlotLockedError:
                                    remaining_slots_by_page.get(pnum, set()).discard(sid)
                                    continue

                                if panel_id not in job.completed_slots:
                                    job.completed_slots.append(panel_id)
                                job.completed_steps += 1
                                self._save_job(job)
                                self._emit_job_event(job, "chapter.progress")

                                if job.run_qa and not slot_is_tiiny:
                                    overlapped_attempted_qa.add(panel_id)
                                    qa_fut = executor.submit(_run_pipelined_qa_task, pnum, sid)
                                    batch_qa_futures.append((pnum, sid, panel_id, qa_fut))

                                rem_set = remaining_slots_by_page.get(pnum)
                                if rem_set is not None:
                                    rem_set.discard(sid)
                                    if not rem_set and job.run_audio and not slot_is_tiiny:
                                        for beat_item in page_tts_beats.pop(pnum, []):
                                            if beat_item.get("kind") == "sfx" or beat_item.get("text"):
                                                tts_futures.append(
                                                    executor.submit(_run_pipelined_tts_task, beat_item)
                                                )

                            # Hot-VRAM Autofix Barrier before switching checkpoint `batch_model`
                            if batch_qa_futures:
                                if self._check_interrupted(job, pause_ev, cancel_ev):
                                    return
                                autofix_batch: list[tuple[int, str, str]] = []
                                for qpnum, qsid, qpanel_id, qfut in batch_qa_futures:
                                    try:
                                        qa_res = qfut.result()
                                    except (ApprovalRequiredError, HeadroomIneligibleError):
                                        if self._check_interrupted(job, pause_ev, cancel_ev):
                                            return
                                        raise
                                    except Exception as qa_exc:
                                        if self._check_interrupted(job, pause_ev, cancel_ev):
                                            return
                                        job.qa_warnings.append(
                                            f"QA skipped on {qpanel_id}: {str(qa_exc)[:140]}"
                                        )
                                        job.completed_steps += 1
                                        continue

                                    if self._check_interrupted(job, pause_ev, cancel_ev):
                                        return
                                    if qpanel_id not in job.qa_audited_slots:
                                        job.qa_audited_slots.append(qpanel_id)
                                    job.pipelined_qa_count += 1
                                    job.completed_steps += 1
                                    rep = qa_res.get("qa_report") or {}
                                    if (
                                        not bool(rep.get("passed", True))
                                        and job.max_autofix_per_slot >= 1
                                        and qpanel_id not in job.qa_autofixed_slots
                                    ):
                                        autofix_batch.append((qpnum, qsid, qpanel_id))

                                self._save_job(job)
                                self._emit_job_event(job, "chapter.progress")

                                for apnum, asid, apanel_id in autofix_batch:
                                    if self._check_interrupted(job, pause_ev, cancel_ev):
                                        return
                                    fresh_chk = self.project_store.get_project(clean_slug)
                                    _, chk_slot = self.project_store.resolve_slot(
                                        fresh_chk, asid, page_number=apnum
                                    )
                                    if chk_slot.locked or chk_slot.approval_state == "approved":
                                        continue
                                    job.current_page = apnum
                                    job.current_slot_id = asid
                                    job.current_model = batch_model
                                    job.current_message = (
                                        f"Hot-VRAM auto-fixing p{apnum}_{asid}"
                                        + (f" ({batch_model})" if batch_model else "...")
                                    )
                                    self._save_job(job)
                                    self._emit_job_event(job, "chapter.progress")
                                    try:
                                        autofix_slot_from_qa(
                                            slug=clean_slug,
                                            slot_id_or_panel_id=asid,
                                            page_number=apnum,
                                            engine_id=job.engine_id,
                                            override_locked=False,
                                            config_manager=self.config_manager,
                                            project_store=self.project_store,
                                            engine_registry=self.engine_registry,
                                            render_service=self.render_service,
                                        )
                                        job.qa_autofixed_slots.append(apanel_id)
                                        job.hot_vram_autofix_count += 1
                                    except (ApprovalRequiredError, HeadroomIneligibleError):
                                        raise
                                    except Exception as fix_exc:
                                        job.qa_warnings.append(
                                            f"Autofix skipped on {apanel_id}: {str(fix_exc)[:140]}"
                                        )
                                    self._save_job(job)
                                    self._emit_job_event(job, "chapter.progress")

                        # Drain any pipelined TTS futures cleanly on coordinator thread
                        for tfut in tts_futures:
                            if self._check_interrupted(job, pause_ev, cancel_ev):
                                return
                            try:
                                tfut.result()
                                job.pipelined_tts_count += 1
                            except Exception as tts_exc:
                                job.qa_warnings.append(
                                    f"Pipelined TTS beat skipped: {str(tts_exc)[:120]}"
                                )
                    finally:
                        executor.shutdown(wait=True, cancel_futures=True)

            # 4. QA & bounded autofix (covers sequential mode, Tiiny slots, and resume-from-pause)
            if job.run_qa:
                if self._check_interrupted(job, pause_ev, cancel_ev):
                    return
                job.stage = "qa_and_autofix"
                job.current_model = None
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                project = self.project_store.get_project(clean_slug)
                pages = self._target_pages(project, job.page_start, job.page_end)
                audited_set = set(job.qa_audited_slots)
                autofixed_set = set(job.qa_autofixed_slots)
                autofix_candidates: list[tuple[str, int, str, str]] = []
                for pg in pages:
                    for sid, sl in pg.slots.items():
                        if is_hidden_cover_inset_slot(pg, sid):
                            continue
                        if not _has_valid_active_render(sl, pdir):
                            continue
                        if sl.panel_id in audited_set:
                            # On pause/resume, still enqueue any previously-audited failing slot that hasn't been autofixed yet
                            if (
                                job.max_autofix_per_slot >= 1
                                and sl.panel_id not in autofixed_set
                                and not (sl.locked or sl.approval_state == "approved")
                            ):
                                active_ren = next(
                                    (r for r in sl.renders if r.render_id == sl.active_render_id),
                                    None,
                                )
                                if (
                                    active_ren is not None
                                    and active_ren.qa_report is not None
                                    and not bool(active_ren.qa_report.passed)
                                ):
                                    active_m = str(active_ren.model or sl.model or "")
                                    autofix_candidates.append(
                                        (active_m, pg.page_number, sid, sl.panel_id)
                                    )
                            continue
                        if sl.panel_id in overlapped_attempted_qa:
                            continue
                        if self._check_interrupted(job, pause_ev, cancel_ev):
                            return
                        job.current_page = pg.page_number
                        job.current_slot_id = sid
                        job.current_message = f"Auditing QA on p{pg.page_number}_{sid}..."
                        self._save_job(job)
                        self._emit_job_event(job, "chapter.progress")
                        try:
                            qa_res = run_slot_qa(
                                slug=clean_slug,
                                slot_id_or_panel_id=sid,
                                req=SlotQaRequest(
                                    page_number=pg.page_number,
                                    use_vlm=True,
                                    auto_reroll=False,
                                ),
                                config_manager=self.config_manager,
                                project_store=self.project_store,
                                engine_registry=self.engine_registry,
                                render_service=self.render_service,
                            )
                            job.qa_audited_slots.append(sl.panel_id)
                            audited_set.add(sl.panel_id)
                            rep = qa_res.get("qa_report") or {}
                            if (
                                not bool(rep.get("passed", True))
                                and job.max_autofix_per_slot >= 1
                                and sl.panel_id not in autofixed_set
                                and not (sl.locked or sl.approval_state == "approved")
                            ):
                                active_ren = next(
                                    (r for r in sl.renders if r.render_id == sl.active_render_id),
                                    None,
                                )
                                active_m = str(
                                    (active_ren.model if active_ren else None) or sl.model or ""
                                )
                                autofix_candidates.append(
                                    (active_m, pg.page_number, sid, sl.panel_id)
                                )
                        except (ApprovalRequiredError, HeadroomIneligibleError):
                            raise
                        except Exception as qa_exc:
                            job.qa_warnings.append(
                                f"QA skipped on {sl.panel_id}: {str(qa_exc)[:140]}"
                            )
                        job.completed_steps += 1
                        self._save_job(job)
                        self._emit_job_event(job, "chapter.progress")

                # Batch autofixes grouped by active checkpoint to avoid multi-GB model thrashing
                autofix_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
                for active_m, pnum, sid, panel_id in autofix_candidates:
                    if self._check_interrupted(job, pause_ev, cancel_ev):
                        return
                    job.current_page = pnum
                    job.current_slot_id = sid
                    job.current_model = active_m or None
                    job.current_message = f"Auto-fixing p{pnum}_{sid}" + (
                        f" ({active_m})" if active_m else "..."
                    )
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")
                    try:
                        autofix_slot_from_qa(
                            slug=clean_slug,
                            slot_id_or_panel_id=sid,
                            page_number=pnum,
                            engine_id=job.engine_id,
                            override_locked=False,
                            config_manager=self.config_manager,
                            project_store=self.project_store,
                            engine_registry=self.engine_registry,
                            render_service=self.render_service,
                        )
                        job.qa_autofixed_slots.append(panel_id)
                        autofixed_set.add(panel_id)
                    except (ApprovalRequiredError, HeadroomIneligibleError):
                        raise
                    except Exception as fix_exc:
                        job.qa_warnings.append(
                            f"Autofix skipped on {panel_id}: {str(fix_exc)[:140]}"
                        )
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")

            # 5. Composite Koma-Wari pages + R2 Post-Composite Page Critic
            if self._check_interrupted(job, pause_ev, cancel_ev):
                return
            job.stage = "composite_pages"
            job.current_slot_id = None
            job.current_model = None
            self._save_job(job)
            self._emit_job_event(job, "chapter.progress")
            ts_ms = int(time.time() * 1000)
            project = self.project_store.get_project(clean_slug)
            pages = self._target_pages(project, job.page_start, job.page_end)
            for pg in pages:
                if self._check_interrupted(job, pause_ev, cancel_ev):
                    return
                job.current_page = pg.page_number
                job.current_message = f"Compositing B5 page {pg.page_number}/{len(project.pages)}..."
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                self._composite_and_critic_page(
                    clean_slug=clean_slug,
                    pdir=pdir,
                    page_number=pg.page_number,
                    job=job,
                    ts_ms=ts_ms,
                )
                job.completed_steps += 1
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")

            # 6. Pre-synthesize Play Comic VoiceDesign audio + R6 SFX stingers & ambient beds
            if job.run_audio:
                if self._check_interrupted(job, pause_ev, cancel_ev):
                    return
                job.stage = "synthesize_audio"
                job.current_page = None
                job.current_message = "Casting character voices & synthesizing playback audio..."
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                try:
                    auto_cast_project_voices(
                        slug=clean_slug,
                        project_store=self.project_store,
                        config_manager=self.config_manager,
                        engine_registry=self.engine_registry,
                        overwrite=False,
                    )
                    fresh_audio_proj = self.project_store.get_project(clean_slug)
                    script = build_playback_script(
                        fresh_audio_proj,
                        pdir,
                        voice_mode="cast",
                        config_manager=self.config_manager,
                        engine_registry=self.engine_registry,
                        requested_engine_id=fresh_audio_proj.default_tts_engine_id,
                    )
                    uncached_beats = [
                        b
                        for b in script.get("beats", [])
                        if b.get("kind") != "silent_panel"
                        and not b.get("cached")
                        and (b.get("kind") == "sfx" or b.get("text"))
                    ]
                    for idx, beat in enumerate(uncached_beats, start=1):
                        if self._check_interrupted(job, pause_ev, cancel_ev):
                            return
                        job.current_message = (
                            f"Synthesizing audio beat {idx}/{len(uncached_beats)}..."
                        )
                        self._save_job(job)
                        if beat.get("kind") == "sfx":
                            ensure_sfx_stinger_wav(
                                clean_slug,
                                pdir,
                                str(beat.get("sfx_text") or beat.get("text") or "THUD"),
                                cache_key=beat.get("cache_key") or None,
                            )
                        else:
                            from panelpress.audio_service import resolve_beat_tts_engine_id
                            from panelpress.project_store import resolve_safe_repo_path

                            cid_b = str(beat.get("cast_id") or "").strip()
                            cm_b = fresh_audio_proj.cast.get(cid_b) if cid_b else None
                            ref_b = (
                                resolve_safe_repo_path(cm_b.voice_ref_audio_path, pdir)
                                if (cm_b is not None and cm_b.voice_ref_audio_path)
                                else None
                            )
                            eff_spd_b = float(cm_b.voice_speed if cm_b is not None else 1.0) * float(
                                beat.get("prosody_speed_mult") or 1.0
                            )
                            b_eid_b = resolve_beat_tts_engine_id(
                                fresh_audio_proj,
                                cm_b,
                                voice_mode="cast",
                                requested_engine_id=fresh_audio_proj.default_tts_engine_id,
                            )
                            synthesize_text_cached(
                                project_slug=clean_slug,
                                project_dir=pdir,
                                text=str(beat["text"]),
                                instruct=str(beat.get("voice_instruct") or ""),
                                config_manager=self.config_manager,
                                engine_registry=self.engine_registry,
                                requested_engine_id=b_eid_b,
                                style=str(beat.get("style") or "speech"),
                                speaker=str(beat.get("speaker") or ""),
                                voice=cm_b.voice_id if (cm_b is not None and cm_b.voice_id) else None,
                                speed=eff_spd_b,
                                exaggeration=float(cm_b.voice_exaggeration) if cm_b is not None else 0.5,
                                cfg_weight=float(cm_b.voice_cfg_weight) if cm_b is not None else 0.5,
                                ref_audio=ref_b,
                                ref_text=(cm_b.voice_ref_text or "") if cm_b is not None else "",
                            )
                except Exception as audio_exc:
                    job.qa_warnings.append(
                        f"Audio synthesis partial/skipped: {str(audio_exc)[:140]}"
                    )
                job.completed_steps += 1
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")

            # 7. Export 300 DPI Tankobon PDF
            if job.export_pdf:
                if self._check_interrupted(job, pause_ev, cancel_ev):
                    return
                job.stage = "export_pdf"
                job.current_page = None
                job.current_message = "Exporting 300 DPI Tankobon PDF..."
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                with self.project_store.get_lock(clean_slug):
                    fresh = self.project_store.get_project(clean_slug)
                    rendered_paths: list[Path] = []
                    for pg in sorted(fresh.pages, key=lambda p: p.page_number):
                        page_out = pdir / "pages" / f"page_{pg.page_number:03d}.png"
                        if not page_out.is_file():
                            render_koma_page(
                                pg,
                                str(page_out),
                                comic_title=fresh.title,
                                project_root=pdir,
                                dialogue_font=fresh.dialogue_font,
                                sfx_font=fresh.sfx_font,
                                title_font=fresh.title_font,
                                render_mode=fresh.render_mode,
                                reading_direction=fresh.reading_direction,
                                page_chrome=fresh.page_chrome,
                                harmonize_tones=fresh.tone_harmonization,
                                cast_names={cid: m.name for cid, m in (fresh.cast or {}).items()},
                            )
                            pg.composite_path = f"pages/{page_out.name}"
                        rendered_paths.append(page_out)
                    pdf_out = pdir / "exports" / f"{clean_slug}_tankobon.pdf"
                    export_project_pdf(rendered_paths, pdf_out)
                    fresh.pdf_path = f"exports/{pdf_out.name}"
                    self.project_store.save_project(fresh)
                job.completed_steps += 1
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")

            # Complete
            job.status = "completed"
            job.stage = "completed"
            job.current_page = None
            job.current_slot_id = None
            job.current_model = None
            job.total_steps = max(job.total_steps, job.completed_steps)
            job.completed_steps = job.total_steps
            job.current_message = "Chapter production complete."
            job.finished_at = utc_now_iso()
            self._save_job(job)
            self._emit_job_event(job, "chapter.completed")

        except (ApprovalRequiredError, HeadroomIneligibleError) as exc:
            job_cur = self._load_job_raw(clean_slug)
            if job_cur is not None:
                self._handle_approval_pause(job_cur, exc)
        except RenderCancelledError as exc:
            job_cur = self._load_job_raw(clean_slug)
            if job_cur is not None:
                if cancel_ev.is_set():
                    job_cur.status = "cancelled"
                    job_cur.finished_at = utc_now_iso()
                    job_cur.current_message = "Chapter production cancelled."
                    self._save_job(job_cur)
                    self._emit_job_event(job_cur, "chapter.paused")
                elif pause_ev.is_set():
                    job_cur.status = "paused"
                    job_cur.paused_reason = "Paused by operator."
                    job_cur.current_message = "Paused at checkpoint."
                    self._save_job(job_cur)
                    self._emit_job_event(job_cur, "chapter.paused")
                else:
                    job_cur.status = "paused_approval"
                    job_cur.paused_reason = str(exc)
                    job_cur.current_message = f"Approval interrupted render: {exc}"
                    self._save_job(job_cur)
                    self._emit_job_event(job_cur, "chapter.paused")
        except (EngineUnavailableError, UnidentifiedImageError, OSError, ValueError, Exception) as exc:
            job_cur = self._load_job_raw(clean_slug)
            if job_cur is not None:
                job_cur.status = "failed"
                job_cur.error = str(exc)
                job_cur.current_message = f"Chapter production failed: {exc}"
                job_cur.finished_at = utc_now_iso()
                self._save_job(job_cur)
                self._emit_job_event(job_cur, "chapter.paused")
        finally:
            with self._lock:
                if self._threads.get(clean_slug) is threading.current_thread():
                    self._threads.pop(clean_slug, None)
                    self._pause_events.pop(clean_slug, None)
                    self._cancel_events.pop(clean_slug, None)
