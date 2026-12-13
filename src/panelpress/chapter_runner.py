"""Durable, resumable multi-page chapter production queue ("PanelPress Chapters")."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

from PIL import UnidentifiedImageError

from panelpress.adapters.registry import EngineRegistry
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
from panelpress.audio_service import (
    auto_cast_project_voices,
    build_playback_script,
    synthesize_text_cached,
)
from panelpress.compositor.export import export_project_pdf
from panelpress.compositor.koma import render_koma_page
from panelpress.config import ConfigManager
from panelpress.models import (
    ChapterProductionJob,
    ProjectState,
    RenderRequest,
    Slot,
    SlotQaRequest,
    utc_now_iso,
)
from panelpress.project_store import ProjectStore, resolve_safe_repo_path, validate_slug
from panelpress.qa_service import autofix_slot_from_qa, run_slot_qa
from panelpress.render_service import (
    EngineUnavailableError,
    RenderCancelledError,
    RenderService,
    SlotLockedError,
    select_hybrid_chapter_model,
)
from panelpress.sse import SSEBus


class ChapterJobConflictError(RuntimeError):
    """Raised when attempting to start or resume a chapter job that is already running."""


def _has_existing_sheet(paths: list[str], pdir: Path) -> bool:
    for sp in paths or []:
        if sp:
            resolved = resolve_safe_repo_path(sp, pdir)
            if resolved is not None and resolved.is_file():
                return True
    return False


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
            for sl in p.slots.values():
                qa_slots += 1
                if sl.locked or sl.approval_state == "approved":
                    continue
                if force_rerender:
                    if sl.panel_id not in completed_slots:
                        pending_renders += 1
                elif not _has_valid_active_render(sl, pdir):
                    pending_renders += 1
        return (
            cast_missing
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
        run_qa: bool = True,
        max_autofix_per_slot: int = 1,
        run_audio: bool = True,
        export_pdf: bool = True,
        force_rerender: bool = False,
        page_start: int | None = None,
        page_end: int | None = None,
    ) -> ChapterProductionJob:
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        pdir = self.project_store.project_dir(clean_slug)
        self._target_pages(project, page_start, page_end)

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
                run_qa=run_qa,
                run_audio=run_audio,
                export_pdf=export_pdf,
                force_rerender=force_rerender,
                completed_slots=set(),
            )
            job = ChapterProductionJob(
                slug=clean_slug,
                status="running",
                stage="cast_sheets",
                routing_mode=routing_mode,
                engine_id=engine_id,
                run_qa=run_qa,
                max_autofix_per_slot=max_autofix_per_slot,
                run_audio=run_audio,
                export_pdf=export_pdf,
                force_rerender=force_rerender,
                page_start=page_start,
                page_end=page_end,
                total_steps=max(1, total_steps),
                completed_steps=0,
                current_message="Starting chapter production queue...",
            )
            self._save_job(job)
            self._spawn_worker_locked(clean_slug, job.job_id)

        self._emit_job_event(job, "chapter.progress")
        return job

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
            if job.status in {"completed", "cancelled"}:
                raise ValueError(
                    f"Chapter job {job.job_id} is {job.status!r}; start a new chapter job instead."
                )

            rem = self._estimate_total_steps(
                project,
                pdir,
                page_start=job.page_start,
                page_end=job.page_end,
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
        if eng.adapter != "draw_things_grpc":
            return [eng.default_model] if eng.default_model else []
        probe = self.engine_registry.cached_probe(eng)
        if probe is None:
            try:
                probe = self.engine_registry.probe(eng)
            except Exception:
                probe = None
        if probe is None:
            return [eng.default_model] if eng.default_model else []
        return [str(m).strip() for m in (probe.models or []) if str(m).strip()]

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

            # 1. Cast sheets
            if self._check_interrupted(job, pause_ev, cancel_ev):
                return
            project = self.project_store.get_project(clean_slug)
            missing_cast = [
                m
                for m in project.cast.values()
                if not _has_existing_sheet(m.sheet_paths, pdir)
            ]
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
                        cancel_event=cancel_ev,
                    )
                    job.completed_steps += 1
                    self._save_job(job)
                    self._emit_job_event(job, "chapter.progress")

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

            # 3. Render panels (scene/3-page chunked & grouped by model checkpoint)
            if self._check_interrupted(job, pause_ev, cancel_ev):
                return
            project = self.project_store.get_project(clean_slug)
            pages = self._target_pages(project, job.page_start, job.page_end)
            installed_models = self._get_installed_models(project, job.engine_id)
            target_eid = job.engine_id or project.default_image_engine_id or "blueprint-local"
            target_eng = self.config_manager.get_engine(target_eid)
            fallback_model = target_eng.default_model if target_eng else None

            pending_items: list[tuple[int, str, int, str, str, str | None]] = []
            completed_set = set(job.completed_slots)
            for pg in pages:
                chunk_idx = (pg.page_number - 1) // 3
                for sid, sl in pg.slots.items():
                    if sl.locked or sl.approval_state == "approved":
                        continue
                    already_done = (
                        sl.panel_id in completed_set
                        if job.force_rerender
                        else _has_valid_active_render(sl, pdir)
                    )
                    if already_done:
                        continue
                    chosen_model: str | None = sl.model
                    if (
                        job.routing_mode == "hybrid"
                        and target_eng is not None
                        and target_eng.adapter == "draw_things_grpc"
                        and not sl.model
                    ):
                        chosen_model = select_hybrid_chapter_model(
                            page=pg,
                            slot=sl,
                            project=project,
                            pdir=pdir,
                            installed_models=installed_models,
                            fallback_model=fallback_model,
                        )
                    pending_items.append(
                        (
                            chunk_idx,
                            str(chosen_model or ""),
                            pg.page_number,
                            sid,
                            sl.panel_id,
                            chosen_model,
                        )
                    )
            pending_items.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

            if pending_items:
                job.stage = "render_pages"
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")
                for _chunk, _msort, pnum, sid, panel_id, chosen_model in pending_items:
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

            # 4. QA & bounded autofix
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
                for pg in pages:
                    for sid, sl in pg.slots.items():
                        if sl.panel_id in audited_set:
                            continue
                        if not _has_valid_active_render(sl, pdir):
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
                                    reroll_on_defect=False,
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
                                job.current_message = f"Auto-fixing p{pg.page_number}_{sid}..."
                                self._save_job(job)
                                self._emit_job_event(job, "chapter.progress")
                                try:
                                    autofix_slot_from_qa(
                                        slug=clean_slug,
                                        slot_id_or_panel_id=sid,
                                        page_number=pg.page_number,
                                        engine_id=job.engine_id,
                                        override_locked=False,
                                        config_manager=self.config_manager,
                                        project_store=self.project_store,
                                        engine_registry=self.engine_registry,
                                        render_service=self.render_service,
                                    )
                                    job.qa_autofixed_slots.append(sl.panel_id)
                                    autofixed_set.add(sl.panel_id)
                                except (ApprovalRequiredError, HeadroomIneligibleError):
                                    raise
                                except Exception as fix_exc:
                                    job.qa_warnings.append(
                                        f"Autofix skipped on {sl.panel_id}: {str(fix_exc)[:140]}"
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

            # 5. Composite Koma-Wari pages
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
                with self.project_store.get_lock(clean_slug):
                    fresh = self.project_store.get_project(clean_slug)
                    fresh_pg = next(
                        p for p in fresh.pages if p.page_number == pg.page_number
                    )
                    page_out = pdir / "pages" / f"page_{pg.page_number:03d}.png"
                    render_koma_page(
                        fresh_pg,
                        str(page_out),
                        comic_title=fresh.title,
                        project_root=pdir,
                        dialogue_font=fresh.dialogue_font,
                        sfx_font=fresh.sfx_font,
                        title_font=fresh.title_font,
                        render_mode=fresh.render_mode,
                        reading_direction=fresh.reading_direction,
                    )
                    fresh_pg.composite_path = f"pages/{page_out.name}"
                    saved = self.project_store.save_project(fresh)
                self.sse_bus.publish(
                    clean_slug,
                    "page.composited",
                    {
                        "page_number": pg.page_number,
                        "composite_url": f"/api/projects/{clean_slug}/files/pages/{page_out.name}?v={ts_ms}",
                        "updated_at": saved.updated_at,
                    },
                )
                job.completed_steps += 1
                self._save_job(job)
                self._emit_job_event(job, "chapter.progress")

            # 6. Pre-synthesize Play Comic VoiceDesign audio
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
                        fresh_audio_proj, pdir, voice_mode="cast"
                    )
                    spoken_uncached = [
                        b
                        for b in script.get("beats", [])
                        if b.get("kind") != "silent_panel" and not b.get("cached") and b.get("text")
                    ]
                    for idx, beat in enumerate(spoken_uncached, start=1):
                        if self._check_interrupted(job, pause_ev, cancel_ev):
                            return
                        job.current_message = (
                            f"Synthesizing audio beat {idx}/{len(spoken_uncached)}..."
                        )
                        self._save_job(job)
                        synthesize_text_cached(
                            project_slug=clean_slug,
                            project_dir=pdir,
                            text=str(beat["text"]),
                            instruct=str(beat.get("voice_instruct") or ""),
                            config_manager=self.config_manager,
                            engine_registry=self.engine_registry,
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
