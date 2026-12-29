"""Thread-safe and async-safe per-project SSE event bus with Last-Event-ID replay."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from panelpress.json_utils import sanitize_for_json

SSE_EVENT_TYPES: tuple[str, ...] = (
    "render.signpost",
    "render.preview",
    "render.completed",
    "render.failed",
    "cast_sheet.auto_generating",
    "cast_sheet.generated",
    "location_sheet.generated",
    "chapter.progress",
    "chapter.paused",
    "chapter.completed",
    "page.composited",
    "page.critic_completed",
    "engine.approval_required",
    "engine.status",
    "engine.model_download",
    "engine.memory_handoff",
    "showrunner.step",
    "showrunner.thought",
    "showrunner.token",
    "showrunner.tool_call",
    "showrunner.plan_proposed",
    "showrunner.plan_progress",
    "showrunner.cancelled",
    "video.export.progress",
    "video.export.completed",
    "slot.shootout.progress",
    "slot.shootout.completed",
)


@dataclass(frozen=True, slots=True)
class SSEEvent:
    id: int
    event: str
    data: dict[str, Any]
    created_at: float

    def format_sse(self) -> str:
        payload = json.dumps(
            sanitize_for_json(self.data),
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return f"id: {self.id}\nevent: {self.event}\ndata: {payload}\n\n"


def _enqueue_drop_oldest_if_full(q: asyncio.Queue[SSEEvent], ev: SSEEvent) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(ev)
    except asyncio.QueueFull:
        pass


class ProjectSSEChannel:
    """Single-project SSE ring buffer + subscriber fan-out."""

    def __init__(self, maxlen: int = 500) -> None:
        self._lock = threading.Lock()
        self._next_id: int = 1
        self._buffer: deque[SSEEvent] = deque(maxlen=maxlen)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[SSEEvent]]] = set()

    def publish(self, event_type: str, data: dict[str, Any]) -> SSEEvent:
        if event_type not in SSE_EVENT_TYPES:
            raise ValueError(f"Unsupported SSE event type: {event_type!r}")
        with self._lock:
            ev_id = self._next_id
            self._next_id += 1
            ev = SSEEvent(
                id=ev_id,
                event=event_type,
                data=sanitize_for_json(dict(data)),
                created_at=time.time(),
            )
            self._buffer.append(ev)
            subs = list(self._subscribers)

        for loop, q in subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(_enqueue_drop_oldest_if_full, q, ev)
            except RuntimeError:
                pass
        return ev

    def subscribe(
        self,
        last_event_id: int | None = None,
        queue_maxsize: int = 512,
    ) -> tuple[list[SSEEvent], asyncio.Queue[SSEEvent], Callable[[], None]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[SSEEvent] = asyncio.Queue(maxsize=queue_maxsize)
        sub_entry = (loop, q)
        with self._lock:
            replay = (
                [ev for ev in self._buffer if ev.id > last_event_id]
                if last_event_id is not None
                else []
            )
            self._subscribers.add(sub_entry)

        def unsubscribe() -> None:
            with self._lock:
                self._subscribers.discard(sub_entry)

        return replay, q, unsubscribe

    def buffered_events(self) -> list[SSEEvent]:
        with self._lock:
            return list(self._buffer)


class SSEBus:
    """Registry of per-project SSE channels."""

    def __init__(self, maxlen: int = 500) -> None:
        self.maxlen = maxlen
        self._guard = threading.Lock()
        self._channels: dict[str, ProjectSSEChannel] = {}

    def channel(self, slug: str) -> ProjectSSEChannel:
        key = slug.strip().lower()
        with self._guard:
            ch = self._channels.get(key)
            if ch is None:
                ch = ProjectSSEChannel(maxlen=self.maxlen)
                self._channels[key] = ch
            return ch

    def publish(self, slug: str, event_type: str, data: dict[str, Any]) -> SSEEvent:
        return self.channel(slug).publish(event_type, data)

    def publish_all(self, event_type: str, data: dict[str, Any]) -> list[SSEEvent]:
        with self._guard:
            channels = list(self._channels.values())
        return [ch.publish(event_type, data) for ch in channels]

    def subscribe(
        self,
        slug: str,
        last_event_id: int | None = None,
    ) -> tuple[list[SSEEvent], asyncio.Queue[SSEEvent], Callable[[], None]]:
        return self.channel(slug).subscribe(last_event_id=last_event_id)
