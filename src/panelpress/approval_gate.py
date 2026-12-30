"""Protected Node Approval Gate, headroom probe, and human-only boundary enforcement."""

from __future__ import annotations

import contextlib
import json
import math
import os
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from panelpress.adapters.base import EngineProbeResult
from panelpress.models import ApprovalState, EngineConfig, HeadroomEvaluation

_HEADROOM_CACHE_LOCK = threading.Lock()
_HEADROOM_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_HEADROOM_CACHE_TTL_SEC = 3.0

_FORBIDDEN_AGENT_SOURCES = frozenset(
    {"showrunner", "agent", "tool", "llm", "mcp", "autonomous"}
)
_MAX_PERSISTED_LEASE_SEC = 1440.0 * 60.0 + 60.0


class ApprovalRequiredError(RuntimeError):
    """Raised when a Protected Node requires human approval before rendering."""

    def __init__(
        self,
        message: str,
        *,
        engine_id: str,
        scope: str = "panel",
        job_id: str | None = None,
        panel_id: str = "",
        reason: str = "",
        headroom: HeadroomEvaluation | None = None,
        approval: ApprovalState | None = None,
    ) -> None:
        super().__init__(message)
        self.engine_id = engine_id
        self.scope = scope
        self.job_id = job_id
        self.panel_id = panel_id
        self.reason = reason or message
        self.headroom = headroom
        self.approval = approval


class AgentBoundaryError(PermissionError):
    """Raised when an agent/tool caller attempts to grant, extend, or revoke Protected Node approval."""


class HeadroomIneligibleError(RuntimeError):
    """Raised when a Protected Node fails one or more operational GuardPolicy checks."""

    def __init__(
        self,
        message: str,
        *,
        engine_id: str,
        headroom: HeadroomEvaluation | None = None,
    ) -> None:
        super().__init__(message)
        self.engine_id = engine_id
        self.headroom = headroom


def _normalize_headroom_url(headroom_url: str | None) -> str | None:
    raw_url = str(headroom_url or "").strip().rstrip("/")
    if not raw_url:
        return None
    parsed_u = urllib.parse.urlparse(raw_url)
    clean_path = parsed_u.path.rstrip("/")
    return (
        raw_url
        if clean_path.endswith(("/status", "/health"))
        else f"{raw_url}/status"
    )


def clear_headroom_cache(headroom_url: str | None = None) -> None:
    with _HEADROOM_CACHE_LOCK:
        if headroom_url is None:
            _HEADROOM_CACHE.clear()
        else:
            norm = _normalize_headroom_url(headroom_url)
            if norm:
                _HEADROOM_CACHE.pop(norm, None)
            raw = str(headroom_url).strip().rstrip("/")
            if raw and raw != norm:
                _HEADROOM_CACHE.pop(raw, None)


def _is_transient_timeout_error(exc: BaseException) -> bool:
    """Return True only for socket/URL timeout errors eligible for one quick retry."""
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        if "timed out" in str(reason).lower():
            return True
    if isinstance(exc, OSError) and "timed out" in str(exc).lower():
        return True
    return False


def probe_node_headroom(
    headroom_url: str | None,
    *,
    timeout: float = 1.1,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Query a Protected Node read-only headroom service (`GET /status`).
    Retries once (0.15s pause, 1.1s per-attempt timeout) on transient socket timeout,
    and stays strictly fail-closed when `headroom_url` is None/empty or unreachable.
    """
    raw_url = str(headroom_url or "").strip().rstrip("/")
    target_url = _normalize_headroom_url(headroom_url)
    if not target_url:
        return {
            "reachable": False,
            "url": None,
            "error": "headroom_url not configured",
            "memory_free_pct": None,
            "memory_available_gb": None,
            "total_ram_gb": None,
            "power_source": "unknown",
            "battery_pct": None,
            "lid_closed": False,
            "lmstudio_loaded_models": [],
            "lmstudio_loaded": False,
            "drawthings_running": False,
        }

    now = time.monotonic()
    if not force_refresh:
        with _HEADROOM_CACHE_LOCK:
            cached = _HEADROOM_CACHE.get(target_url)
            if cached is not None:
                ts, data = cached
                if (now - ts) < _HEADROOM_CACHE_TTL_SEC:
                    return dict(data)

    per_attempt_timeout = max(0.05, float(timeout))
    max_attempts = 2
    retry_delay_sec = 0.15
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(target_url, method="GET")
            with urllib.request.urlopen(req, timeout=per_attempt_timeout) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict) and data.get("ok"):
                        out = {
                            "reachable": True,
                            "url": raw_url,
                            "error": "",
                            **data,
                        }
                        with _HEADROOM_CACHE_LOCK:
                            _HEADROOM_CACHE[target_url] = (time.monotonic(), dict(out))
                        return out
                    last_err = "Headroom payload missing ok=true"
                else:
                    last_err = f"HTTP {resp.status}"
                break
        except Exception as exc:
            last_err = str(exc)
            if attempt < max_attempts and _is_transient_timeout_error(exc):
                time.sleep(retry_delay_sec)
                continue
            break

    with _HEADROOM_CACHE_LOCK:
        _HEADROOM_CACHE.pop(target_url, None)

    return {
        "reachable": False,
        "url": raw_url,
        "error": last_err or "Node headroom service unreachable",
        "memory_free_pct": None,
        "memory_available_gb": None,
        "total_ram_gb": None,
        "power_source": "unknown",
        "battery_pct": None,
        "lid_closed": False,
        "lmstudio_loaded_models": [],
        "lmstudio_loaded": False,
        "drawthings_running": False,
    }


def expected_model_footprint_gb(model_name: str | None = None) -> float:
    """Calibrated peak memory footprint heuristic in GiB backed by ModelRegistry."""
    raw = str(model_name or "").strip()
    if not raw:
        return 10.0
    try:
        from panelpress.model_registry import resolve_model_capability

        spec = resolve_model_capability(raw)
        if spec is not None:
            if spec.arch_group == "cloud" or spec.min_vram_gb == 0.0:
                return float(spec.footprint_gb)
            return float(spec.footprint_gb or spec.min_vram_gb)
    except Exception:
        pass
    low = raw.lower()
    if "minimax_h3" in low or "minimax-h3" in low:
        return 24.0
    if "flux_2_dev" in low or "flux-2-dev" in low:
        return 22.0
    if "krea_2" in low or "krea-2" in low or "krea2" in low or "hidream" in low:
        return 14.0
    if "ideogram_4" in low or "ideogram-4" in low or "ernie_image" in low or "ernie-image" in low:
        return 12.0
    if "qwen" in low or "flux" in low or "chroma" in low or "klein" in low:
        return 10.0
    if "z_image" in low or "z-image" in low:
        return 8.0
    if any(tok in low for tok in ("hassaku", "illustrious", "nova", "pony", "sdxl", "wai")):
        return 6.0
    return 8.0


def _is_truthy_header(val: str | None) -> bool:
    if val is None:
        return False
    low = val.strip().lower()
    return bool(low) and low not in {"0", "false", "no", "off"}


class ProtectedNodeGate:
    """Per-engine Protected Node policy evaluator, human lease store, and <50ms abort controller."""

    def __init__(self, state_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._state_path: Path | None = Path(state_path) if state_path is not None else None
        self._states: dict[str, dict[str, Any]] = {}
        self._revoke_events: dict[str, threading.Event] = {}
        self._active_cancel_events: dict[str, set[threading.Event]] = {}
        self._expiry_timers: dict[str, threading.Timer] = {}
        self._load_persisted_unlocked()

    def _load_persisted_unlocked(self) -> None:
        """Load unexpired human-granted approval leases from disk; reject & purge expired/invalid entries."""
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        engines_map = raw.get("engines")
        if not isinstance(engines_map, dict):
            return
        now_t = time.time()
        dirty = False
        for engine_id, entry in engines_map.items():
            eid = str(engine_id or "").strip()
            if not eid or not isinstance(entry, dict):
                dirty = True
                continue
            if not bool(entry.get("approved")):
                dirty = True
                continue
            scope = str(entry.get("scope") or "").strip().lower()
            if scope not in ("panel", "batch", "window"):
                dirty = True
                continue
            granted_by = str(entry.get("granted_by") or "").strip()
            if not granted_by or granted_by.lower() in _FORBIDDEN_AGENT_SOURCES:
                dirty = True
                continue
            raw_exp = entry.get("expires_at")
            if raw_exp is None or isinstance(raw_exp, bool):
                dirty = True
                continue
            try:
                exp = float(raw_exp)
            except (TypeError, ValueError):
                dirty = True
                continue
            if not math.isfinite(exp) or exp <= now_t or exp > (now_t + _MAX_PERSISTED_LEASE_SEC):
                dirty = True
                continue
            raw_granted = entry.get("granted_at")
            try:
                granted_at = (
                    float(raw_granted)
                    if (raw_granted is not None and not isinstance(raw_granted, bool) and math.isfinite(float(raw_granted)))
                    else None
                )
            except (TypeError, ValueError):
                granted_at = None
            if granted_at is not None and (exp - granted_at) > _MAX_PERSISTED_LEASE_SEC:
                dirty = True
                continue
            self._states[eid] = {
                "approved": True,
                "scope": scope,
                "panel_id": (str(entry.get("panel_id")).strip() or None) if (scope == "panel" and entry.get("panel_id")) else None,
                "job_id": (str(entry.get("job_id")).strip() or None) if (scope == "batch" and entry.get("job_id")) else None,
                "expires_at": round(exp, 3),
                "granted_at": round(granted_at, 3) if granted_at is not None else None,
                "granted_by": granted_by,
                "revoked_at": None,
                "revoked_reason": "",
            }
        if dirty:
            self._persist_unlocked()

    def _persist_unlocked(self) -> None:
        """Atomically persist active, unexpired human-granted leases to disk."""
        if self._state_path is None:
            return
        now_t = time.time()
        active_engines: dict[str, dict[str, Any]] = {}
        for eid, st in self._states.items():
            if not st or not st.get("approved"):
                continue
            scope = str(st.get("scope") or "").strip().lower()
            if scope not in ("panel", "batch", "window"):
                continue
            granted_by = str(st.get("granted_by") or "").strip()
            if not granted_by or granted_by.lower() in _FORBIDDEN_AGENT_SOURCES:
                continue
            exp = st.get("expires_at")
            if exp is None or not math.isfinite(float(exp)) or float(exp) <= now_t:
                continue
            active_engines[eid] = {
                "approved": True,
                "scope": scope,
                "panel_id": st.get("panel_id") if scope == "panel" else None,
                "job_id": st.get("job_id") if scope == "batch" else None,
                "expires_at": round(float(exp), 3),
                "granted_at": st.get("granted_at"),
                "granted_by": granted_by,
            }
        payload = {"version": 1, "engines": active_engines}
        tmp_path: Path | None = None
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".approvals_", suffix=".tmp", dir=str(self._state_path.parent)
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, sort_keys=True)
                    fh.write("\n")
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
                os.replace(tmp_path, self._state_path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
        except OSError:
            pass

    def _default_state_dict(self) -> dict[str, Any]:
        return {
            "approved": False,
            "scope": "none",
            "panel_id": None,
            "job_id": None,
            "expires_at": None,
            "granted_at": None,
            "granted_by": None,
            "revoked_at": None,
            "revoked_reason": "",
        }

    def _expire_if_needed_unlocked(self, engine_id: str, now: float | None = None) -> None:
        st = self._states.get(engine_id)
        if not st or not st.get("approved"):
            return
        now_t = time.time() if now is None else float(now)
        exp = st.get("expires_at")
        if exp is not None and now_t >= float(exp):
            st["approved"] = False
            st["scope"] = "none"
            st["panel_id"] = None
            st["job_id"] = None
            st["expires_at"] = None
            self._persist_unlocked()

    def _to_approval_state_unlocked(
        self,
        engine_id: str,
        *,
        cancelled_streams: int | None = None,
    ) -> ApprovalState:
        st = self._states.get(engine_id) or self._default_state_dict()
        exp = st.get("expires_at")
        sec_rem = (
            max(0, int(round(float(exp) - time.time())))
            if (st.get("approved") and exp is not None)
            else None
        )
        return ApprovalState(
            approved=bool(st.get("approved", False)),
            scope=str(st.get("scope") or "none"),  # type: ignore[arg-type]
            panel_id=st.get("panel_id"),
            job_id=st.get("job_id"),
            expires_at=exp,
            granted_at=st.get("granted_at"),
            granted_by=st.get("granted_by"),
            revoked_at=st.get("revoked_at"),
            revoked_reason=str(st.get("revoked_reason") or ""),
            seconds_remaining=sec_rem,
            cancelled_streams=cancelled_streams,
        )

    def get_approval_state(self, engine: EngineConfig | str) -> ApprovalState | None:
        if isinstance(engine, EngineConfig):
            if engine.guard_policy is None or not engine.guard_policy.require_human_approval:
                return None
            engine_id = engine.id
        else:
            engine_id = str(engine)

        with self._lock:
            self._expire_if_needed_unlocked(engine_id)
            return self._to_approval_state_unlocked(engine_id)

    def _is_approved_unlocked(
        self,
        engine_id: str,
        *,
        panel_id: str | None = None,
        job_id: str | None = None,
    ) -> bool:
        self._expire_if_needed_unlocked(engine_id)
        st = self._states.get(engine_id)
        if not st or not st.get("approved"):
            return False
        scope = str(st.get("scope") or "none").lower()
        if scope == "window":
            return True
        if scope == "panel":
            target_pid = str(st.get("panel_id") or "").strip()
            req_pid = str(panel_id or "").strip()
            return (not target_pid) or (not req_pid) or (target_pid == req_pid)
        if scope == "batch":
            target_jid = str(st.get("job_id") or "").strip()
            req_jid = str(job_id or "").strip()
            if not target_jid:
                return True
            if not req_jid:
                return False
            return target_jid == req_jid
        return False

    def is_approved(
        self,
        engine: EngineConfig | str,
        *,
        panel_id: str | None = None,
        job_id: str | None = None,
    ) -> bool:
        if isinstance(engine, EngineConfig):
            if engine.guard_policy is None or not engine.guard_policy.require_human_approval:
                return True
            engine_id = engine.id
        else:
            engine_id = str(engine)

        with self._lock:
            return self._is_approved_unlocked(engine_id, panel_id=panel_id, job_id=job_id)

    def consume_panel_approval(self, engine_id: str, panel_id: str | None = None) -> None:
        with self._lock:
            st = self._states.get(engine_id)
            if not st or not st.get("approved"):
                return
            if str(st.get("scope") or "").lower() != "panel":
                return
            target_pid = str(st.get("panel_id") or "").strip()
            req_pid = str(panel_id or "").strip()
            if (not target_pid) or (not req_pid) or (target_pid == req_pid):
                st["approved"] = False
                st["scope"] = "none"
                st["panel_id"] = None
                st["job_id"] = None
                st["expires_at"] = None
                self._persist_unlocked()
                self._cond.notify_all()

    def consume_batch_approval(self, engine_id: str, job_id: str | None = None) -> None:
        with self._lock:
            st = self._states.get(engine_id)
            if not st or not st.get("approved"):
                return
            if str(st.get("scope") or "").lower() != "batch":
                return
            target_jid = str(st.get("job_id") or "").strip()
            req_jid = str(job_id or "").strip()
            if (not target_jid) or (target_jid == req_jid):
                st["approved"] = False
                st["scope"] = "none"
                st["panel_id"] = None
                st["job_id"] = None
                st["expires_at"] = None
                self._persist_unlocked()
                self._cond.notify_all()

    def grant_approval(
        self,
        engine: EngineConfig | str,
        *,
        scope: str = "window",
        duration_minutes: float | None = None,
        panel_id: str | None = None,
        job_id: str | None = None,
        granted_by: str = "human_ui",
        extend: bool = False,
    ) -> ApprovalState:
        clean_scope = str(scope or "window").strip().lower()
        if clean_scope not in ("panel", "batch", "window"):
            raise ValueError(
                f"Unsupported approval scope {scope!r}. Expected panel, batch, or window."
            )
        clean_granted_by = str(granted_by or "human_ui").strip() or "human_ui"
        if clean_granted_by.lower() in _FORBIDDEN_AGENT_SOURCES:
            raise AgentBoundaryError(
                f"Protected Node approval cannot be granted by {clean_granted_by!r}; human confirmation required."
            )

        if isinstance(engine, EngineConfig):
            engine_id = engine.id
            max_lease = float(
                engine.guard_policy.max_lease_minutes if engine.guard_policy else 1440.0
            )
        else:
            engine_id = str(engine)
            max_lease = 1440.0
        max_lease = max(1.0, min(1440.0, max_lease))

        now_t = time.time()
        if clean_scope == "window":
            mins = (
                60.0
                if duration_minutes is None
                else max(0.05, min(max_lease, float(duration_minutes)))
            )
        elif clean_scope == "panel":
            max_panel = min(120.0, max_lease)
            mins = (
                30.0
                if duration_minutes is None
                else max(0.05, min(max_panel, float(duration_minutes)))
            )
        else:
            mins = (
                240.0
                if duration_minutes is None
                else max(0.05, min(max_lease, float(duration_minutes)))
            )

        with self._lock:
            self._cancel_expiry_timer_unlocked(engine_id)
            rev_ev = self._revoke_events.setdefault(engine_id, threading.Event())
            rev_ev.clear()

            st = self._states.setdefault(engine_id, self._default_state_dict())
            self._expire_if_needed_unlocked(engine_id, now=now_t)
            cur_exp = st.get("expires_at")
            if (
                clean_scope == "window"
                and extend
                and st.get("approved")
                and cur_exp is not None
                and float(cur_exp) > now_t
            ):
                expires_at = round(
                    min(now_t + max_lease * 60.0, float(cur_exp) + mins * 60.0), 3
                )
            else:
                expires_at = round(now_t + mins * 60.0, 3)

            st["approved"] = True
            st["scope"] = clean_scope
            st["panel_id"] = (
                (str(panel_id).strip() or None)
                if clean_scope == "panel" and panel_id
                else None
            )
            st["job_id"] = (
                (str(job_id).strip() or None)
                if clean_scope == "batch" and job_id
                else None
            )
            st["expires_at"] = expires_at
            st["granted_at"] = round(now_t, 3)
            st["granted_by"] = str(granted_by or "human_ui")
            st["revoked_at"] = None
            st["revoked_reason"] = ""
            self._persist_unlocked()
            self._cond.notify_all()
            return self._to_approval_state_unlocked(engine_id)

    def _cancel_expiry_timer_unlocked(self, engine_id: str) -> None:
        old = self._expiry_timers.pop(engine_id, None)
        if old is not None:
            old.cancel()

    def schedule_expiry_callback(
        self,
        engine_id: str,
        expires_at: float | None,
        callback: Callable[[], None],
    ) -> None:
        """Schedule a daemon timer to invoke `callback` when an approval lease expires."""
        with self._lock:
            self._cancel_expiry_timer_unlocked(engine_id)
            if expires_at is None:
                return
            delay = max(0.05, float(expires_at) - time.time())

            def _run() -> None:
                with self._lock:
                    self._expire_if_needed_unlocked(engine_id)
                    still_approved = bool((self._states.get(engine_id) or {}).get("approved"))
                    if not still_approved:
                        self._expiry_timers.pop(engine_id, None)
                if not still_approved:
                    try:
                        callback()
                    except Exception:
                        pass

            timer = threading.Timer(delay, _run)
            timer.daemon = True
            self._expiry_timers[engine_id] = timer
            timer.start()

    def revoke_approval(
        self,
        engine_id: str,
        *,
        reason: str = "Revoked by user",
        registry: Any = None,
    ) -> ApprovalState:
        with self._lock:
            self._cancel_expiry_timer_unlocked(engine_id)
            rev_ev = self._revoke_events.setdefault(engine_id, threading.Event())
            rev_ev.set()
            child_events = list(self._active_cancel_events.get(engine_id) or ())

            st = self._states.setdefault(engine_id, self._default_state_dict())
            st["approved"] = False
            st["scope"] = "none"
            st["panel_id"] = None
            st["job_id"] = None
            st["expires_at"] = None
            st["revoked_at"] = round(time.time(), 3)
            st["revoked_reason"] = str(reason or "Revoked by user")[:200]
            self._cond.notify_all()

        # Abort in-flight adapter streams BEFORE setting generic child_events or flushing
        # approvals.json to disk so adapters always observe active jobs, send remote
        # /interrupt signals, close open sockets, and report accurate cancelled_streams.
        cancelled_streams = 0
        if registry is not None:
            list_fn = getattr(registry, "list_registered_image_adapter_types", None)
            adapter_names: tuple[str, ...] = (
                tuple(list_fn())
                if callable(list_fn)
                else (
                    "draw_things_grpc",
                    "comfyui",
                    "tiiny_ai",
                    "runpod_serverless",
                    "openai_image",
                    "fal_ai",
                    "gemini_image",
                    "blueprint",
                )
            )
            for adapter_name in adapter_names:
                adapter = registry.get_image_adapter(adapter_name)
                if adapter is not None:
                    try:
                        cancelled_streams += int(adapter.cancel(engine_id) or 0)
                    except Exception:
                        pass
        else:
            try:
                from panelpress.adapters.drawthings_grpc import cancel_active_grpc_streams_for_host

                cancelled_streams = int(cancel_active_grpc_streams_for_host(engine_id) or 0)
            except Exception:
                cancelled_streams = 0

        for child_ev in child_events:
            child_ev.set()

        with self._lock:
            self._persist_unlocked()
            return self._to_approval_state_unlocked(
                engine_id, cancelled_streams=cancelled_streams
            )

    def wait_for_approval(
        self,
        engine: EngineConfig,
        *,
        panel_id: str | None = None,
        job_id: str | None = None,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if engine.guard_policy is None or not engine.guard_policy.require_human_approval:
            return True

        deadline = (time.monotonic() + timeout) if timeout is not None else None
        with self._lock:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                rev_ev = self._revoke_events.get(engine.id)
                if rev_ev is not None and rev_ev.is_set():
                    return False
                if self._is_approved_unlocked(
                    engine.id, panel_id=panel_id, job_id=job_id
                ):
                    return True
                rem = 0.05
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False
                    rem = min(0.05, left)
                self._cond.wait(timeout=rem)

    @contextlib.contextmanager
    def render_cancel_scope(
        self,
        engine_id: str,
        base_cancel_event: threading.Event | None = None,
    ) -> Iterator[threading.Event]:
        """Link external `base_cancel_event` and immediate per-engine revocation into one Event."""
        eff = threading.Event()
        stop_watch = threading.Event()

        with self._lock:
            rev_ev = self._revoke_events.setdefault(engine_id, threading.Event())
            children = self._active_cancel_events.setdefault(engine_id, set())
            children.add(eff)
            if rev_ev.is_set() or (base_cancel_event is not None and base_cancel_event.is_set()):
                eff.set()

        def _watch() -> None:
            while not stop_watch.wait(0.005):
                if (base_cancel_event is not None and base_cancel_event.is_set()) or rev_ev.is_set():
                    eff.set()
                    break

        t: threading.Thread | None = None
        if base_cancel_event is not None:
            t = threading.Thread(target=_watch, daemon=True)
            t.start()

        try:
            yield eff
        finally:
            stop_watch.set()
            if t is not None:
                t.join(timeout=0.1)
            with self._lock:
                children = self._active_cancel_events.get(engine_id)
                if children is not None:
                    children.discard(eff)

    def check_agent_boundary(
        self,
        *,
        body_source: str | None = None,
        query_source: str | None = None,
        body_granted_by: str | None = None,
        body_from_tool: bool = False,
        query_from_tool: bool = False,
        body_human_confirmed: bool = True,
        query_human_confirmed: bool = True,
        header_showrunner_tool: str | None = None,
        header_agent_caller: str | None = None,
        header_tool_caller: str | None = None,
    ) -> None:
        for src in (body_source, query_source, body_granted_by):
            if src and src.strip().lower() in _FORBIDDEN_AGENT_SOURCES:
                raise AgentBoundaryError(
                    f"Protected Node approval cannot be modified by {src.strip()!r}; human confirmation required."
                )
        if body_from_tool or query_from_tool:
            raise AgentBoundaryError(
                "Protected Node approval cannot be modified by tool callers (`from_tool=True`)."
            )
        if (
            _is_truthy_header(header_showrunner_tool)
            or _is_truthy_header(header_agent_caller)
            or _is_truthy_header(header_tool_caller)
        ):
            raise AgentBoundaryError(
                "Protected Node approval rejected due to agent/tool caller header."
            )
        if (body_human_confirmed is False) or (query_human_confirmed is False):
            raise AgentBoundaryError(
                "Protected Node approval requires `human_confirmed=True`."
            )

    def evaluate_node_eligibility(
        self,
        engine: EngineConfig,
        model_name: str | None = None,
        *,
        headroom: dict[str, Any] | None = None,
        probe_result: EngineProbeResult | None = None,
        wedged_state: dict[str, Any] | None = None,
        timeout: float = 1.1,
        force_refresh: bool = False,
    ) -> HeadroomEvaluation:
        policy = engine.guard_policy
        target_model = (
            str(model_name or (probe_result.active_model if probe_result else "") or engine.default_model or "").strip()
            or None
        )
        api_online = bool(probe_result.online) if probe_result is not None else True
        protocol = probe_result.protocol if probe_result is not None else None
        url = (probe_result.url if probe_result is not None else None) or engine.endpoint

        if policy is None:
            return HeadroomEvaluation(
                eligible=api_online,
                reasons=[] if api_online else [f"Engine offline ({url or engine.id})"],
                reason="Ready" if api_online else f"Engine offline ({url or engine.id})",
                online=api_online,
                protocol=protocol,
                url=url,
                model=target_model,
                approval=None,
            )

        is_cloud_lease_only = (
            engine.adapter in {"runpod_serverless", "openai_image", "fal_ai", "gemini_image"}
            and not (policy.headroom_url or "").strip()
        )
        if is_cloud_lease_only:
            w_state = dict(wedged_state or {})
            is_wedged = bool(w_state.get("wedged"))
            wedged_reason = str(w_state.get("reason") or "")
            reasons: list[str] = []
            if is_wedged:
                reasons.append(f"Engine stalled ({wedged_reason or 'wedged'})")
            if not api_online:
                reasons.append(f"Engine offline ({url or engine.endpoint or engine.id})")
            return HeadroomEvaluation(
                eligible=len(reasons) == 0,
                reasons=reasons,
                reason=reasons[0] if reasons else "Ready (Cloud spend lease)",
                online=api_online,
                protocol=protocol,
                url=url,
                model=target_model,
                wedged=is_wedged,
                wedged_reason=wedged_reason,
                headroom_reachable=True,
                headroom_url=None,
                power_source="cloud",
                approval=self.get_approval_state(engine),
            )

        eff_headroom = (
            dict(headroom)
            if isinstance(headroom, dict)
            else probe_node_headroom(
                policy.headroom_url,
                timeout=timeout,
                force_refresh=force_refresh,
            )
        )
        footprint_gb = expected_model_footprint_gb(target_model)
        w_state = dict(wedged_state or {})
        is_wedged = bool(w_state.get("wedged"))
        wedged_reason = str(w_state.get("reason") or "")

        reasons: list[str] = []

        # 1. Wedged
        if is_wedged:
            reasons.append(f"Engine stalled ({wedged_reason or 'wedged'})")

        # 2. API Online
        if not api_online:
            if probe_result is not None and probe_result.shared_secret_missing:
                sec_var = engine.api_key_env or engine.secret_env
                if not sec_var:
                    from panelpress.adapters.cloud_image import resolve_engine_secret_status

                    sec_var = resolve_engine_secret_status(engine)[0]
                reasons.append(f"Shared secret missing ({sec_var or 'secret'})")
            else:
                reasons.append(f"Engine offline ({url or engine.endpoint or engine.id})")

        # 3. Headroom Reachable
        hr_ok = bool(eff_headroom.get("reachable"))
        if not hr_ok:
            err_detail = eff_headroom.get("error") or policy.headroom_url or "headroom_url not configured"
            reasons.append(f"Headroom probe unreachable ({err_detail})")

        power_src = str(eff_headroom.get("power_source") or "unknown").strip().lower()
        lid_closed = bool(eff_headroom.get("lid_closed", False))
        lms_models = [
            m
            for m in (eff_headroom.get("lmstudio_loaded_models") or [])
            if isinstance(m, dict) and m.get("id")
        ]
        large_lms = [
            m
            for m in lms_models
            if m.get("size_gb") is None
            or float(m.get("size_gb") or 0.0) >= float(policy.reject_large_llm_gb)
        ]
        raw_avail = eff_headroom.get("memory_available_gb")
        avail_gb = float(raw_avail) if isinstance(raw_avail, (int, float)) else None
        remaining_gb = round(avail_gb - footprint_gb, 2) if avail_gb is not None else None

        if hr_ok:
            # 4. AC Power
            if policy.require_ac and power_src != "ac":
                reasons.append(f"Node on {power_src} power (AC power required)")
            # 5. Lid Open
            if policy.require_lid_open and lid_closed:
                reasons.append("Node lid is closed (clamshell sleep risk)")
            # 6. Resident Large LLM
            if large_lms:
                details_parts: list[str] = []
                for m in large_lms[:2]:
                    mid = str(m.get("id"))
                    sz = m.get("size_gb")
                    if isinstance(sz, (int, float)):
                        details_parts.append(f"{mid} ({float(sz):.1f} GB)")
                    else:
                        details_parts.append(mid)
                names = ", ".join(details_parts)
                reasons.append(
                    f"LM Studio has model loaded ({names}; limit {policy.reject_large_llm_gb:.1f} GB — unload in Engines drawer)"
                )
            # 7. Free Memory + Safety Margin
            if avail_gb is None:
                reasons.append("memory_available_gb unknown (fail-closed)")
            elif avail_gb < float(policy.min_free_gb) or (
                remaining_gb is not None and remaining_gb < float(policy.safety_margin_gb)
            ):
                reasons.append(
                    f"Low memory headroom ({avail_gb:.1f} GB free - {footprint_gb:.0f} GB model = "
                    f"{remaining_gb:.1f} GB < {policy.safety_margin_gb:.0f} GB margin)"
                )

        approval_state = self.get_approval_state(engine)
        eligible = len(reasons) == 0
        return HeadroomEvaluation(
            eligible=eligible,
            reasons=reasons,
            reason=reasons[0] if reasons else "Ready (AC power, headroom OK)",
            online=api_online,
            protocol=protocol,
            url=url,
            model=target_model,
            wedged=is_wedged,
            wedged_reason=wedged_reason,
            headroom_reachable=hr_ok,
            headroom_url=eff_headroom.get("url") or policy.headroom_url,
            power_source=power_src,
            battery_pct=eff_headroom.get("battery_pct"),
            lid_closed=lid_closed,
            total_ram_gb=eff_headroom.get("total_ram_gb"),
            memory_free_pct=eff_headroom.get("memory_free_pct"),
            memory_available_gb=avail_gb,
            expected_footprint_gb=footprint_gb,
            safety_margin_gb=float(policy.safety_margin_gb),
            remaining_after_render_gb=remaining_gb,
            lmstudio_loaded_models=lms_models,
            approval=approval_state,
        )
