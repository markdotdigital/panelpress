"""Comic playback script compilation, VoiceDesign synthesis, and auto-casting API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from panelpress.audio_service import (
    auto_cast_project_voices,
    build_playback_script,
    synthesize_text_cached,
)
from panelpress.project_store import ProjectNotFoundError, validate_slug

router = APIRouter()


class SynthesizeRequest(BaseModel):
    beat_id: str | None = None
    beat_ids: list[str] = Field(default_factory=list, max_length=6)
    voice_mode: Literal["cast", "single"] = "cast"
    single_voice_instruct: str = ""
    include_sfx: bool = True
    start_page: int = Field(default=1, ge=1)
    engine_id: str | None = None


class VoicePreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    instruct: str = ""
    cast_id: str | None = None
    engine_id: str | None = None


class AutoCastRequest(BaseModel):
    overwrite: bool = False


@router.get("/api/projects/{slug}/playback/script")
def get_playback_script(
    request: Request,
    slug: str,
    voice_mode: Literal["cast", "single"] = Query(default="cast"),
    single_voice_instruct: str = Query(default=""),
    include_sfx: bool = Query(default=True),
    start_page: int = Query(default=1, ge=1),
) -> dict[str, Any]:
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
        pdir = store.project_dir(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return build_playback_script(
        project,
        pdir,
        voice_mode=voice_mode,
        single_voice_instruct=single_voice_instruct,
        include_sfx=include_sfx,
        start_page=start_page,
    )


@router.post("/api/projects/{slug}/playback/synthesize")
def synthesize_playback_beats(
    request: Request,
    slug: str,
    body: SynthesizeRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    engine_registry = request.app.state.engine_registry
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
        pdir = store.project_dir(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    target_ids: list[str] = []
    if body.beat_id:
        target_ids.append(body.beat_id.strip())
    for bid in body.beat_ids:
        clean_bid = str(bid or "").strip()
        if clean_bid and clean_bid not in target_ids:
            target_ids.append(clean_bid)
    target_ids = target_ids[:6]
    if not target_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="beat_id or beat_ids is required",
        )

    script = build_playback_script(
        project,
        pdir,
        voice_mode=body.voice_mode,
        single_voice_instruct=body.single_voice_instruct,
        include_sfx=body.include_sfx,
        start_page=body.start_page,
    )
    beat_map = {b["beat_id"]: b for b in script["beats"]}

    results: list[dict[str, Any]] = []
    for bid in target_ids:
        beat = beat_map.get(bid)
        if beat is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Playback beat {bid!r} not found",
            )
        if beat["kind"] == "silent_panel" or not str(beat.get("text") or "").strip():
            results.append(
                {
                    "ok": True,
                    "beat_id": bid,
                    "cache_key": "",
                    "audio_url": None,
                    "duration_sec": float(beat.get("duration_sec") or 2.4),
                    "cached": True,
                    "fallback_mode": None,
                }
            )
            continue
        synth = synthesize_text_cached(
            project_slug=project.slug,
            project_dir=pdir,
            text=beat["text"],
            instruct=beat["voice_instruct"],
            config_manager=config_manager,
            engine_registry=engine_registry,
            requested_engine_id=body.engine_id,
        )
        results.append({"beat_id": bid, **synth})

    primary = results[0]
    return {
        "ok": True,
        "slug": project.slug,
        "beat_id": primary["beat_id"],
        "audio_url": primary.get("audio_url"),
        "cache_key": primary.get("cache_key"),
        "duration_sec": primary.get("duration_sec"),
        "cached": primary.get("cached"),
        "fallback_mode": primary.get("fallback_mode"),
        "warning": primary.get("warning"),
        "results": results,
    }


@router.post("/api/projects/{slug}/playback/voice-preview")
def preview_character_voice(
    request: Request,
    slug: str,
    body: VoicePreviewRequest,
) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    engine_registry = request.app.state.engine_registry
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
        pdir = store.project_dir(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    instruct = body.instruct.strip()
    if not instruct and body.cast_id and body.cast_id in project.cast:
        instruct = project.cast[body.cast_id].voice_description.strip()
    try:
        return synthesize_text_cached(
            project_slug=project.slug,
            project_dir=pdir,
            text=body.text,
            instruct=instruct,
            config_manager=config_manager,
            engine_registry=engine_registry,
            requested_engine_id=body.engine_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post("/api/projects/{slug}/playback/auto-cast-voices")
def auto_cast_voices_endpoint(
    request: Request,
    slug: str,
    body: AutoCastRequest | None = None,
) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    engine_registry = request.app.state.engine_registry
    try:
        clean_slug = validate_slug(slug)
        return auto_cast_project_voices(
            slug=clean_slug,
            project_store=store,
            config_manager=config_manager,
            engine_registry=engine_registry,
            overwrite=bool(body.overwrite) if body else False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
