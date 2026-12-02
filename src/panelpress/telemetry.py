"""Structured per-project studio telemetry and noise-filtered server logging."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from panelpress.json_utils import sanitize_for_json
from panelpress.models import utc_now_iso

_LOG_LOCK = threading.Lock()
_MAX_LOG_BYTES = 5 * 1024 * 1024  # 5 MiB

telemetry_logger = logging.getLogger("panelpress.telemetry")


class QuietHealthPollFilter(logging.Filter):
    """Drop routine 200 OK polling lines from uvicorn.access while keeping errors & probes."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if '" 200' not in msg:
            return True
        if '"GET /api/health?probe=false ' in msg or '"GET /api/health HTTP' in msg:
            return False
        if '"GET /api/engines HTTP' in msg:
            return False
        return True


def install_access_log_filter() -> None:
    """Attach QuietHealthPollFilter once to uvicorn.access and ensure telemetry logger outputs."""
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, QuietHealthPollFilter) for f in access_logger.filters):
        access_logger.addFilter(QuietHealthPollFilter())

    if telemetry_logger.level == logging.NOTSET:
        telemetry_logger.setLevel(logging.INFO)
    if not telemetry_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s INFO [%(name)s] %(message)s")
        )
        telemetry_logger.addHandler(handler)
        telemetry_logger.propagate = False


def _telemetry_file(projects_dir: Path | str) -> Path:
    return Path(projects_dir) / "_logs" / "studio_events.jsonl"


def _rotate_if_oversized(log_path: Path) -> None:
    try:
        if log_path.is_file() and log_path.stat().st_size >= _MAX_LOG_BYTES:
            rotated = log_path.with_suffix(".jsonl.1")
            if rotated.exists():
                rotated.unlink(missing_ok=True)
            log_path.replace(rotated)
    except OSError:
        pass


def log_studio_event(
    event: str,
    *,
    projects_dir: Path | str | None = None,
    enabled: bool = True,
    **fields: Any,
) -> None:
    """Emit a structured studio event to server logs and <projects_dir>/_logs/studio_events.jsonl."""
    if not enabled:
        return

    payload: dict[str, Any] = sanitize_for_json(
        {
            "ts": utc_now_iso(),
            "event": event,
            **{k: v for k, v in fields.items() if v is not None},
        }
    )

    summary_parts = [f"{k}={payload[k]!r}" for k in payload if k not in {"ts", "event"}]
    telemetry_logger.info("%s %s", event, " ".join(summary_parts[:8]))

    if projects_dir is None:
        return

    line = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
    log_path = _telemetry_file(projects_dir)
    try:
        with _LOG_LOCK:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            _rotate_if_oversized(log_path)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError:
        pass


def read_recent_studio_events(
    projects_dir: Path | str,
    *,
    limit: int = 50,
    slug: str | None = None,
) -> list[dict[str, Any]]:
    """Return newest-first studio events from <projects_dir>/_logs/studio_events.jsonl."""
    log_path = _telemetry_file(projects_dir)
    if not log_path.is_file():
        return []

    clamped_limit = max(1, min(500, int(limit)))
    try:
        with _LOG_LOCK:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    items: list[dict[str, Any]] = []
    for raw in reversed(lines):
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if slug and obj.get("slug") != slug:
            continue
        items.append(obj)
        if len(items) >= clamped_limit:
            break
    return items


def clear_project_studio_events(projects_dir: Path | str, slug: str) -> int:
    """Remove all persisted JSONL telemetry entries belonging to `slug`."""
    log_path = _telemetry_file(projects_dir)
    if not log_path.is_file():
        return 0
    removed = 0
    try:
        with _LOG_LOCK:
            if not log_path.is_file():
                return 0
            kept: list[str] = []
            for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = raw.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    kept.append(raw)
                    continue
                if isinstance(obj, dict) and obj.get("slug") == slug:
                    removed += 1
                else:
                    kept.append(raw)
            tmp_path = log_path.with_suffix(".jsonl.tmp")
            tmp_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            tmp_path.replace(log_path)
    except OSError:
        return removed
    return removed
