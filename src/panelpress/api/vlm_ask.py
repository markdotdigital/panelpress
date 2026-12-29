"""Ask the server's own vision model a focused question about a project image (read-only).

Lets a text-only MCP client (one whose transport drops image blocks) get a visual verdict
without receiving pixels. Engine resolution, adapter call, ``json_mode`` handling and
Tiiny art-mode skipping are shared verbatim with the Page Critic spread check
(``qa_service._discover_vlm_candidates`` + ``page_critic.run_vlm_chat_over_candidates``).
Like the critic, this path adds no approval gate of its own: it only uses engines a human
already enabled (``enabled: true``, ``role: writer|both``) and found online with a vision
model. Nothing is written to the project.
"""

from __future__ import annotations

import io
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from panelpress.adapters.cloud_image import RenderCancelledError
from panelpress.adapters.writer import (
    _encode_image_to_b64_and_data_url,
    extract_json_object,
    strip_llm_thinking,
)
from panelpress.api.responses import AsyncJobQueuedResponse
from panelpress.jobs import get_job_manager
from panelpress.page_critic import run_vlm_chat_over_candidates
from panelpress.project_store import resolve_safe_repo_path, validate_slug

router = APIRouter(tags=["vlm"])

VLM_ASK_ENGINE_ID = "vlm_ask"
MAX_QUESTION_CHARS = 1000
MAX_ANSWER_CHARS = 4000
MAX_OBSERVATIONS = 12
MAX_ISSUES = 20
# Longest edge sent to the VLM. Crops smaller than the floor are upscaled so small details
# (hands, glyphs, door gaps) are legible; anything larger than the cap is downscaled.
VLM_IMAGE_MIN_EDGE = 512
VLM_IMAGE_MAX_EDGE = 2048
MIN_CROP_PIXELS = 8

_CONFIDENCE = ("low", "medium", "high")
_SEVERITY = ("low", "medium", "high")

# Per-project cost guard: at most ``server.vlm_ask_hourly_limit`` accepted asks per rolling window.
VLM_ASK_WINDOW_S = 3600


class VlmAskRateLimiter:
    """Thread-safe in-memory sliding-window limiter keyed by project slug."""

    def __init__(self, window_s: float = VLM_ASK_WINDOW_S) -> None:
        self.window_s = float(window_s)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def try_acquire(self, key: str, limit: int, *, now: float | None = None) -> tuple[bool, int]:
        """Record one call for ``key`` unless it would exceed ``limit`` in the window.

        Returns ``(allowed, retry_after_s)``; a refused call is not recorded. ``limit <= 0``
        means unlimited (nothing is recorded).
        """
        if limit <= 0:
            return True, 0
        t = time.monotonic() if now is None else now
        cutoff = t - self.window_s
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                return False, max(1, math.ceil(q[0] + self.window_s - t))
            q.append(t)
            return True, 0


_LIMITER_INIT_LOCK = threading.Lock()


def _get_limiter(request: Request) -> VlmAskRateLimiter:
    state = request.app.state
    limiter = getattr(state, "vlm_ask_limiter", None)
    if not isinstance(limiter, VlmAskRateLimiter):
        with _LIMITER_INIT_LOCK:
            limiter = getattr(state, "vlm_ask_limiter", None)
            if not isinstance(limiter, VlmAskRateLimiter):
                limiter = VlmAskRateLimiter()
                state.vlm_ask_limiter = limiter
    return limiter


def _configured_limit(request: Request) -> int:
    cm = getattr(request.app.state, "config_manager", None)
    try:
        return int(cm.config.server.vlm_ask_hourly_limit) if cm is not None else 30
    except Exception:
        return 30


def _enforce_rate_limit(request: Request, slug: str) -> JSONResponse | None:
    """Count this ask against the project's budget; return a 429 response when exhausted."""
    limit = _configured_limit(request)
    limiter = _get_limiter(request)
    allowed, retry_after = limiter.try_acquire(slug, limit)
    if allowed:
        return None
    window_s = int(limiter.window_s)
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": str(retry_after)},
        content={
            "error": "vlm_ask_rate_limited",
            "message": (
                f"ask_vlm_about_image is limited to {limit} call(s) per {window_s // 60} minutes "
                f"per project (cost guard); retry in {retry_after}s. Raise or disable it with "
                "server.vlm_ask_hourly_limit in studio.local.yaml or PANELPRESS_VLM_ASK_HOURLY_LIMIT "
                "(0 = unlimited)."
            ),
            "limit": limit,
            "window_s": window_s,
            "retry_after_s": retry_after,
        },
    )


_SYSTEM_PROMPT = (
    "You are a careful visual inspector for comic and manga production. Answer the user's single "
    "question about the attached image. Describe only what is actually visible; if you cannot tell, "
    "say so and lower your confidence. Respond ONLY with JSON: "
    '{"answer": str, "observations": [str], "confidence": "low"|"medium"|"high", '
    '"issues": [{"kind": str, "location_hint": str, "severity": "low"|"medium"|"high"}]}'
)

_CONFIG_HINT = (
    "Enable at least one vision-capable engine in studio.local.yaml (engines[]: enabled: true, "
    "role: writer or both, adapter lm_studio / ollama / openai_compat / openrouter / mlx_local / "
    "tiiny_ai, and extra.vlm_models: [<vision model id>] if the model is not auto-detected), or in "
    "the Engines drawer. The engine must be online."
)


class VlmAskBody(BaseModel):
    rel_path: str | None = Field(
        default=None, description="Project-relative image path (e.g. 'pages/page_001.png')."
    )
    page_number: int | None = Field(default=None, ge=1)
    slot_id: str | None = None
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    crop_box: list[float] | None = Field(
        default=None, description="[x0, y0, x1, y1] normalized 0..1 region to zoom on."
    )
    async_mode: bool = False


class VlmAskIssue(BaseModel):
    kind: str
    location_hint: str = ""
    severity: str = "medium"


class VlmAskResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    rel_path: str
    answer: str
    observations: list[str] = Field(default_factory=list)
    confidence: str = "low"
    issues: list[VlmAskIssue] = Field(default_factory=list)
    parse_fallback: bool = False
    vlm_model: str
    original_size: list[int]
    image_size_sent: list[int]
    crop_box: list[float] | None = None
    crop_pixels: list[int] | None = None
    elapsed_s: float


class VlmAskFailure(RuntimeError):
    """Terminal failure of the VLM call (surfaced as HTTP 502, or as a failed async job)."""

    def __init__(self, message: str, *, attempts: list[str] | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts or []


def _bad_request(detail: Any, code: int = status.HTTP_400_BAD_REQUEST) -> HTTPException:
    return HTTPException(status_code=code, detail=detail)


def _validate_rel_path(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned:
        raise _bad_request("rel_path is required")
    if cleaned.startswith("/") or "\\" in cleaned or "\x00" in cleaned:
        raise _bad_request(f"Invalid relative project file path: {raw!r}")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(part in {".", ".."} for part in parts):
        raise _bad_request(f"Path traversal segments are not allowed: {raw!r}")
    return "/".join(parts)


def _validate_crop_box(box: list[float] | None) -> tuple[float, float, float, float] | None:
    if box is None:
        return None
    if len(box) != 4:
        raise _bad_request("crop_box must be [x0, y0, x1, y1] (4 numbers, normalized 0..1)", 422)
    x0, y0, x1, y1 = (float(v) for v in box)
    if not all(0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)):
        raise _bad_request("crop_box values must be within 0..1", 422)
    if x1 <= x0 or y1 <= y0:
        raise _bad_request("crop_box must satisfy x0 < x1 and y0 < y1", 422)
    return x0, y0, x1, y1


def _resolve_target(
    store: Any, slug: str, body: VlmAskBody
) -> tuple[Path, str, dict[str, Any]]:
    """Return ``(absolute_path, project_rel_path, extra_meta)`` for the requested image."""
    pdir = store.project_dir(slug)
    extra: dict[str, Any] = {}
    if body.rel_path is not None:
        if body.page_number is not None or body.slot_id is not None:
            raise _bad_request("Pass either rel_path or page_number + slot_id, not both")
        rel = _validate_rel_path(body.rel_path)
    else:
        if body.page_number is None or not (body.slot_id or "").strip():
            raise _bad_request("Pass rel_path, or both page_number and slot_id (active take)")
        project = store.get_project(slug)
        page = next((p for p in project.pages if p.page_number == body.page_number), None)
        if page is None:
            avail = sorted(p.page_number for p in project.pages)
            raise _bad_request(
                f"Page {body.page_number} not found in project {slug!r} (pages: {avail})",
                status.HTTP_404_NOT_FOUND,
            )
        slot_id = str(body.slot_id).strip()
        slot = page.slots.get(slot_id)
        if slot is None:
            raise _bad_request(
                f"Slot {slot_id!r} not found on page {body.page_number} "
                f"(slots: {sorted(page.slots)})",
                status.HTTP_404_NOT_FOUND,
            )
        # Same active-take resolution as inspect_page_panels: active render, else the last take.
        take = next((r for r in slot.renders if r.render_id == slot.active_render_id), None)
        if take is None and slot.renders:
            take = slot.renders[-1]
        if take is None or not take.image_path:
            raise _bad_request(
                f"Slot {slot_id!r} on page {body.page_number} has no rendered take to inspect",
                status.HTTP_404_NOT_FOUND,
            )
        rel = _validate_rel_path(take.image_path)
        extra = {"page_number": body.page_number, "slot_id": slot_id, "take_id": take.render_id}

    resolved = resolve_safe_repo_path(rel, pdir)
    if resolved is None:
        raise _bad_request("Path escapes project root", status.HTTP_403_FORBIDDEN)
    if not resolved.is_file():
        raise _bad_request(f"File not found: {rel}", status.HTTP_404_NOT_FOUND)
    return resolved, rel, extra


def _prepare_image(
    path: Path, crop: tuple[float, float, float, float] | None
) -> tuple[str, dict[str, Any]]:
    """Return ``(data_url, info)``; crops are applied before anything is sent to the VLM."""
    try:
        with Image.open(path) as im:
            im.load()
            orig_w, orig_h = im.size
            info: dict[str, Any] = {
                "original_size": [orig_w, orig_h],
                "crop_box": None,
                "crop_pixels": None,
            }
            work: Image.Image | None = None
            if crop is not None:
                x0 = max(0, min(orig_w - 1, int(round(crop[0] * orig_w))))
                y0 = max(0, min(orig_h - 1, int(round(crop[1] * orig_h))))
                x1 = max(x0 + 1, min(orig_w, int(round(crop[2] * orig_w))))
                y1 = max(y0 + 1, min(orig_h, int(round(crop[3] * orig_h))))
                if x1 - x0 < MIN_CROP_PIXELS or y1 - y0 < MIN_CROP_PIXELS:
                    raise _bad_request(
                        f"crop_box is too small: {x1 - x0}x{y1 - y0}px of a {orig_w}x{orig_h} image "
                        f"(minimum {MIN_CROP_PIXELS}px per side)",
                        422,
                    )
                work = im.convert("RGB").crop((x0, y0, x1, y1))
                info["crop_box"] = [float(v) for v in crop]
                info["crop_pixels"] = [x0, y0, x1, y1]
            elif max(orig_w, orig_h) > VLM_IMAGE_MAX_EDGE:
                work = im.convert("RGB")
            if work is None:
                # Untouched file: identical bytes/encoding to what the Page Critic sends.
                info["image_size_sent"] = [orig_w, orig_h]
                return _encode_image_to_b64_and_data_url(path)[1], info
            edge = max(work.size)
            if edge < VLM_IMAGE_MIN_EDGE or edge > VLM_IMAGE_MAX_EDGE:
                scale = (VLM_IMAGE_MIN_EDGE if edge < VLM_IMAGE_MIN_EDGE else VLM_IMAGE_MAX_EDGE) / edge
                work = work.resize(
                    (max(1, round(work.width * scale)), max(1, round(work.height * scale))),
                    Image.Resampling.LANCZOS,
                )
            buf = io.BytesIO()
            work.save(buf, format="PNG")
            info["image_size_sent"] = [work.width, work.height]
    except UnidentifiedImageError as exc:
        raise _bad_request("File is not a supported image", 415) from exc
    except OSError as exc:
        raise _bad_request(f"Could not read image: {type(exc).__name__}", 415) from exc
    return _encode_image_to_b64_and_data_url(buf.getvalue())[1], info


def _coerce_str_list(value: Any, *, limit: int, max_len: int = 300) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip()[:max_len] for v in value if str(v or "").strip()][:limit]


def parse_vlm_answer(raw_text: str) -> dict[str, Any]:
    """Parse a VLM reply into the structured answer; plain prose falls back to ``answer`` text.

    Raises ``ValueError`` only for an empty reply (so the next candidate engine is tried).
    """
    cleaned, _ = strip_llm_thinking(raw_text or "")
    text = (cleaned or raw_text or "").strip()
    if not text:
        raise ValueError("empty VLM reply")
    try:
        obj = extract_json_object(raw_text)
    except Exception:
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("answer"), str) and obj["answer"].strip():
        confidence = str(obj.get("confidence") or "").strip().lower()
        issues: list[dict[str, str]] = []
        raw_issues = obj.get("issues")
        for item in raw_issues if isinstance(raw_issues, list) else []:
            if not isinstance(item, dict):
                continue
            severity = str(item.get("severity") or "").strip().lower()
            issues.append(
                {
                    "kind": str(item.get("kind") or "unspecified").strip()[:80],
                    "location_hint": str(item.get("location_hint") or "").strip()[:200],
                    "severity": severity if severity in _SEVERITY else "medium",
                }
            )
        return {
            "answer": obj["answer"].strip()[:MAX_ANSWER_CHARS],
            "observations": _coerce_str_list(obj.get("observations"), limit=MAX_OBSERVATIONS),
            "confidence": confidence if confidence in _CONFIDENCE else "low",
            "issues": issues[:MAX_ISSUES],
            "parse_fallback": False,
        }
    return {
        "answer": text[:MAX_ANSWER_CHARS],
        "observations": [],
        "confidence": "low",
        "issues": [],
        "parse_fallback": True,
    }


def _build_messages(question: str, data_url: str, crop_applied: bool) -> list[dict[str, Any]]:
    note = (
        " The image is a zoomed crop of a larger image; judge only what this crop shows."
        if crop_applied
        else ""
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Question: {question.strip()}{note}"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]


def _discover_candidates(config_manager: Any, engine_registry: Any) -> list[tuple[Any, str]]:
    """Resolve VLM candidates exactly like the Page Critic; 409 with config guidance if none."""
    if config_manager is None or engine_registry is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "no_vlm_engine_available", "message": "Engine registry is not initialised.", "hint": _CONFIG_HINT},
        )
    from panelpress.qa_service import _discover_vlm_candidates

    try:
        candidates, warning, status_mode = _discover_vlm_candidates(config_manager, engine_registry)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"error": "vlm_discovery_failed", "message": f"VLM engine discovery failed: {type(exc).__name__}", "hint": _CONFIG_HINT},
        ) from exc
    if status_mode != "ok" or not candidates:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "no_vlm_engine_available",
                "status_mode": status_mode,
                "message": warning or "No vision-capable AI engine is online.",
                "hint": _CONFIG_HINT,
            },
        )
    return candidates


def _execute_ask(
    *,
    candidates: list[tuple[Any, str]],
    engine_registry: Any,
    messages: list[dict[str, Any]],
    base: dict[str, Any],
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        raise RenderCancelledError("VLM ask job cancelled before the model call")
    attempts: list[str] = []
    started = time.monotonic()
    parsed, used_model = run_vlm_chat_over_candidates(
        candidates,
        engine_registry,
        messages,
        parse=parse_vlm_answer,
        max_tokens=1024,
        max_tokens_qwen4_tiiny=1024,
        errors=attempts,
    )
    elapsed = round(time.monotonic() - started, 2)
    if not isinstance(parsed, dict) or not used_model:
        raise VlmAskFailure(
            f"All {len(candidates)} candidate VLM engine(s) failed, were busy, or returned an empty reply",
            attempts=attempts,
        )
    return {"ok": True, **base, **parsed, "vlm_model": used_model, "elapsed_s": elapsed}


@router.post(
    "/api/projects/{slug}/vlm/ask",
    response_model=VlmAskResponse,
    response_model_by_alias=False,
    responses={
        202: {"model": AsyncJobQueuedResponse},
        429: {
            "description": (
                "Per-project cost guard exceeded (server.vlm_ask_hourly_limit calls per rolling "
                "60 minutes). Body: {error: 'vlm_ask_rate_limited', limit, window_s, retry_after_s}; "
                "Retry-After header set."
            )
        },
    },
)
def ask_vlm_about_image_endpoint(request: Request, slug: str, body: VlmAskBody) -> Any:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc
    store.get_project(clean_slug)  # 404 for unknown projects (central handler)

    crop = _validate_crop_box(body.crop_box)
    path, rel, extra = _resolve_target(store, clean_slug, body)
    candidates = _discover_candidates(
        getattr(request.app.state, "config_manager", None),
        getattr(request.app.state, "engine_registry", None),
    )
    data_url, image_info = _prepare_image(path, crop)
    # Request is valid and an engine is online: from here on the call is billable, so count it
    # (sync and async alike) before any VLM work starts.
    limited = _enforce_rate_limit(request, clean_slug)
    if limited is not None:
        return limited
    engine_registry = request.app.state.engine_registry
    messages = _build_messages(body.question, data_url, crop is not None)
    base: dict[str, Any] = {"slug": clean_slug, "rel_path": rel, **extra, **image_info}

    if body.async_mode:
        job_id = f"vajob_{uuid4().hex[:10]}"

        def _job(cancel_event: threading.Event) -> dict[str, Any]:
            return _execute_ask(
                candidates=candidates,
                engine_registry=engine_registry,
                messages=messages,
                base=base,
                cancel_event=cancel_event,
            )

        get_job_manager(request).submit(
            job_id,
            meta={
                "kind": "vlm_ask",
                "slug": clean_slug,
                "slot_id": extra.get("slot_id"),
                "page_number": extra.get("page_number"),
                "engine_id": VLM_ASK_ENGINE_ID,
            },
            fn=_job,
            thread_name=f"panelpress-vlm-ask-{job_id}",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "ok": True,
                "status": "running",
                "job_id": job_id,
                "slug": clean_slug,
                "slot_id": extra.get("slot_id"),
                "page_number": extra.get("page_number"),
                "engine_id": VLM_ASK_ENGINE_ID,
                "poll_url": f"/api/jobs/{job_id}",
            },
        )

    try:
        return _execute_ask(
            candidates=candidates, engine_registry=engine_registry, messages=messages, base=base
        )
    except VlmAskFailure as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"error": "vlm_call_failed", "message": str(exc), "attempts": exc.attempts},
        ) from exc
