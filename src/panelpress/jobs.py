"""Shared background job runner and cancellation manager for slow NPU/GPU render operations."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Literal

from panelpress.adapters.cloud_image import RenderCancelledError
from panelpress.approval_gate import ApprovalRequiredError
from panelpress.json_utils import sanitize_for_json

JobKind = Literal[
    "render_slot",
    "inpaint_slot",
    "render_cast_sheet",
    "render_location_sheet",
    "export_video",
    "ab_shootout",
    "auto_polish",
    "page_critic",
    "vlm_ask",
    "writers_room_rewrite",
]
JobStatus = Literal["running", "completed", "failed", "approval_needed", "cancelled"]

_MAX_JOBS = 200
_PRUNE_TARGET = 180


class JobManager:
    """Thread-safe in-memory async job registry with bounded eviction and adapter cancellation."""

    def __init__(
        self,
        *,
        jobs: dict[str, dict[str, Any]] | None = None,
        lock: threading.Lock | None = None,
    ) -> None:
        self._lock = lock if lock is not None else threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = jobs if jobs is not None else {}

    def submit(
        self,
        job_id: str,
        *,
        meta: dict[str, Any],
        fn: Callable[[threading.Event], dict[str, Any]],
        thread_name: str | None = None,
    ) -> dict[str, Any]:
        cancel_event = threading.Event()
        started_mono = time.monotonic()

        record: dict[str, Any] = {
            "job_id": job_id,
            "kind": meta.get("kind", "render_slot"),
            "status": "running",
            "slug": meta.get("slug", ""),
            "slot_id": meta.get("slot_id"),
            "panel_id": meta.get("panel_id"),
            "page_number": meta.get("page_number"),
            "profile_id": meta.get("profile_id"),
            "location_id": meta.get("location_id"),
            "engine_id": meta.get("engine_id"),
            "elapsed_s": 0.0,
            "progress_pct": 0.0,
            "stage": str(meta.get("stage") or "queued"),
            "detail": str(meta.get("detail") or ""),
            "approval_needed": False,
            "result": None,
            "error": None,
            "_started_mono": started_mono,
            "_cancel_event": cancel_event,
        }
        for k, v in meta.items():
            if k not in record:
                record[k] = v

        with self._lock:
            if len(self._jobs) >= _MAX_JOBS:
                non_running_keys = [
                    k for k, v in self._jobs.items() if v.get("status") != "running"
                ]
                for stale_key in non_running_keys[: max(1, len(self._jobs) - _PRUNE_TARGET)]:
                    self._jobs.pop(stale_key, None)
            self._jobs[job_id] = record

        def _worker() -> None:
            try:
                res = fn(cancel_event)
                elapsed = round(time.monotonic() - started_mono, 2)
                with self._lock:
                    rec = self._jobs.get(job_id)
                    if rec is not None:
                        rec["elapsed_s"] = elapsed
                        if cancel_event.is_set() or rec.get("status") == "cancelled":
                            rec["status"] = "cancelled"
                            if not rec.get("error"):
                                rec["error"] = "Cancelled by user"
                        else:
                            rec["status"] = "completed"
                            rec["progress_pct"] = 100.0
                            rec["stage"] = "completed"
                            rec["result"] = res
            except RenderCancelledError as exc:
                elapsed = round(time.monotonic() - started_mono, 2)
                with self._lock:
                    rec = self._jobs.get(job_id)
                    if rec is not None:
                        rec["elapsed_s"] = elapsed
                        rec["status"] = "cancelled"
                        rec["error"] = str(exc) or "Job cancelled by user"
            except ApprovalRequiredError as exc:
                elapsed = round(time.monotonic() - started_mono, 2)
                with self._lock:
                    rec = self._jobs.get(job_id)
                    if rec is not None:
                        rec["elapsed_s"] = elapsed
                        if cancel_event.is_set() or rec.get("status") == "cancelled":
                            rec["status"] = "cancelled"
                            if not rec.get("error"):
                                rec["error"] = "Cancelled by user"
                        else:
                            rec["status"] = "approval_needed"
                            rec["approval_needed"] = True
                            rec["error"] = exc.reason
            except Exception as exc:
                elapsed = round(time.monotonic() - started_mono, 2)
                with self._lock:
                    rec = self._jobs.get(job_id)
                    if rec is not None:
                        rec["elapsed_s"] = elapsed
                        if cancel_event.is_set() or rec.get("status") == "cancelled":
                            rec["status"] = "cancelled"
                            if not rec.get("error"):
                                rec["error"] = str(exc) or "Cancelled by user"
                        else:
                            rec["status"] = "failed"
                            rec["error"] = str(exc)

        threading.Thread(
            target=_worker,
            name=thread_name or f"panelpress-job-{job_id}",
            daemon=True,
        ).start()
        return self.get_status(job_id) or {"job_id": job_id, "status": "running"}

    def set_active_engine(
        self,
        job_id: str,
        *,
        engine_id: str | None,
        adapter_type: str | None = None,
    ) -> None:
        """Update the currently executing engine/adapter on a multi-step job for live cancellation."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec.get("status") != "running":
                return
            rec["engine_id"] = engine_id
            rec["_adapter_type"] = adapter_type

    def update_progress(
        self,
        job_id: str,
        *,
        progress_pct: float | None = None,
        stage: str | None = None,
        detail: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            if rec.get("status") != "running":
                payload = {k: v for k, v in rec.items() if not str(k).startswith("_")}
                return sanitize_for_json(payload)
            if progress_pct is not None:
                rec["progress_pct"] = round(max(0.0, min(100.0, float(progress_pct))), 1)
            if stage is not None:
                rec["stage"] = str(stage)
            if detail is not None:
                rec["detail"] = str(detail)
            if isinstance(extra, dict):
                for k, v in extra.items():
                    if not str(k).startswith("_") and k not in {"job_id", "status", "result", "error"}:
                        rec[k] = v
            if "_started_mono" in rec:
                rec["elapsed_s"] = round(time.monotonic() - float(rec["_started_mono"]), 2)
            payload = {k: v for k, v in rec.items() if not str(k).startswith("_")}
        return sanitize_for_json(payload)

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            payload = {k: v for k, v in rec.items() if not str(k).startswith("_")}
            if payload.get("status") == "running" and "_started_mono" in rec:
                payload["elapsed_s"] = round(
                    time.monotonic() - float(rec["_started_mono"]), 2
                )
        return sanitize_for_json(payload)

    def cancel(
        self,
        job_id: str,
        *,
        engine_registry: Any = None,
        config_manager: Any = None,
    ) -> dict[str, Any] | None:
        target_engine_id: str | None = None
        adapter_type: str | None = None
        cancel_event: threading.Event | None = None

        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            current_status = rec.get("status")
            if current_status != "running":
                return {
                    "ok": True,
                    "job_id": job_id,
                    "status": current_status,
                    "cancelled": False,
                    "cancelled_streams": 0,
                }
            target_engine_id = rec.get("engine_id")
            adapter_type = rec.get("_adapter_type")
            raw_ev = rec.get("_cancel_event")
            if isinstance(raw_ev, threading.Event):
                cancel_event = raw_ev
            started_mono = float(rec.get("_started_mono") or time.monotonic())
            if cancel_event is not None:
                cancel_event.set()
            rec["status"] = "cancelled"
            rec["elapsed_s"] = round(time.monotonic() - started_mono, 2)
            rec["error"] = "Cancelled by user"

        # Release self._lock BEFORE calling adapter cancellation to prevent deadlocks.
        cancelled_streams = 0
        if engine_registry is not None and target_engine_id:
            if not adapter_type and config_manager is not None:
                try:
                    eng = config_manager.get_engine(target_engine_id)
                    if eng is not None:
                        adapter_type = eng.adapter
                except Exception:
                    adapter_type = None
            if not adapter_type:
                try:
                    cached_map = getattr(engine_registry, "_probe_cache", None)
                    if isinstance(cached_map, dict) and target_engine_id in cached_map:
                        adapter_type = getattr(cached_map[target_engine_id], "adapter", None)
                except Exception:
                    adapter_type = None
            if adapter_type:
                adapter = engine_registry.get_image_adapter(adapter_type)
                if adapter is not None and hasattr(adapter, "cancel"):
                    try:
                        cancelled_streams = int(
                            adapter.cancel(target_engine_id, job_id=job_id) or 0
                        )
                    except TypeError:
                        cancelled_streams = int(adapter.cancel(target_engine_id) or 0)
                    except Exception:
                        cancelled_streams = 0

        return {
            "ok": True,
            "job_id": job_id,
            "status": "cancelled",
            "cancelled": True,
            "cancelled_streams": cancelled_streams,
        }

    def has_running_for_slug(self, slug: str) -> bool:
        with self._lock:
            return any(
                v.get("status") == "running" and v.get("slug") == slug
                for v in self._jobs.values()
            )

    def list_for_slug(
        self,
        slug: str,
        *,
        include_recent: bool = True,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Return sanitized active (and optionally recent) background jobs for a project slug."""
        clean_slug = str(slug or "").strip()
        cap = max(1, min(50, int(limit)))
        now_mono = time.monotonic()
        with self._lock:
            matched: list[tuple[int, float, dict[str, Any]]] = []
            for rec in self._jobs.values():
                if str(rec.get("slug") or "").strip() != clean_slug:
                    continue
                st = str(rec.get("status") or "")
                if not include_recent and st != "running":
                    continue
                payload = {k: v for k, v in rec.items() if not str(k).startswith("_")}
                started = float(rec.get("_started_mono") or now_mono)
                if st == "running":
                    payload["elapsed_s"] = round(max(0.0, now_mono - started), 2)
                # Strip bulky full results from diagnostic job lists
                payload.pop("result", None)
                priority = 0 if st == "running" else 1
                matched.append((priority, -started, sanitize_for_json(payload)))
        matched.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in matched[:cap]]


def get_job_manager(app_or_request: Any) -> JobManager:
    app = app_or_request.app if hasattr(app_or_request, "app") else app_or_request
    mgr = getattr(app.state, "job_manager", None)
    if isinstance(mgr, JobManager):
        return mgr
    existing_jobs = getattr(app.state, "render_jobs", None)
    existing_lock = getattr(app.state, "render_jobs_lock", None)
    mgr = JobManager(
        jobs=existing_jobs if isinstance(existing_jobs, dict) else None,
        lock=existing_lock if isinstance(existing_lock, type(threading.Lock())) else None,
    )
    app.state.job_manager = mgr
    app.state.render_jobs = mgr._jobs
    app.state.render_jobs_lock = mgr._lock
    return mgr
