"""Comic playback script compilation, VoiceDesign synthesis, and auto-casting API endpoints."""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Literal

import anyio
from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Request, UploadFile, status
from pydantic import BaseModel, Field, field_validator

from panelpress.api.errors import CENTRALIZED_VALUE_EXCEPTIONS
from panelpress.api.responses import (
    AudioCatalogResponse,
    AutoCastVoicesResponse,
    CastVoiceRefResponse,
    ExportAudioDramaResponse,
    GenerateLyriaScoreResponse,
    PlaybackScriptResponse,
    PlaybackSynthesizeResponse,
    VoicePreviewResponse,
)
from panelpress.audio_service import (
    auto_cast_project_voices,
    build_playback_script,
    ensure_ambient_bed_wav,
    ensure_sfx_stinger_wav,
    export_audio_drama_mix,
    get_audio_catalog,
    parse_dialogue_stage_cues,
    resolve_beat_tts_engine_id,
    resolve_music_score_engine,
    synthesize_text_cached,
)
from panelpress.music_gen import (
    LYRIA_DEFAULT_MODEL,
    LyriaGenerationError,
    LyriaUnavailableError,
    generate_project_lyria_score,
    validate_lyria_model,
)
from panelpress.project_store import resolve_safe_repo_path, validate_slug
from panelpress.score_synth import ensure_music_score_wav, validate_page_music_theme
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

router = APIRouter()


def _resolve_safe_voice_ref_audio(raw_path: str | None, pdir: Path) -> Path | None:
    """Confine CastMember.voice_ref_audio_path strictly inside the project directory."""
    clean = str(raw_path or "").strip()
    if not clean:
        return None
    safe = resolve_safe_repo_path(clean, pdir)
    if safe is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Voice clone reference audio path escapes project root",
        )
    return safe


class SynthesizeRequest(BaseModel):
    beat_id: str | None = None
    beat_ids: list[str] = Field(default_factory=list, max_length=30)
    voice_mode: Literal["cast", "single"] = "cast"
    single_voice_instruct: str = ""
    include_sfx: bool = True
    start_page: int = Field(default=1, ge=1)
    engine_id: str | None = None
    music_theme: str | None = None
    dynamic_page_scores: bool = True
    force: bool = False


class VoicePreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    instruct: str = ""
    cast_id: str | None = None
    engine_id: str | None = None
    style: Literal["speech", "thought", "shout", "whisper"] = "speech"
    voice: str | None = None
    speed: float | None = Field(default=None, ge=0.7, le=1.4)
    speaker: str = ""
    exaggeration: float | None = Field(default=None, ge=0.25, le=2.0)
    cfg_weight: float | None = Field(default=None, ge=0.0, le=1.0)


class AutoCastRequest(BaseModel):
    overwrite: bool = False


class ExportAudioDramaRequest(BaseModel):
    voice_mode: Literal["cast", "single"] = "cast"
    include_sfx: bool = True
    include_ambient: bool = True
    include_music: bool = True
    voice_gain: float = Field(default=1.0, ge=0.0, le=2.0)
    sfx_gain: float = Field(default=0.78, ge=0.0, le=2.0)
    ambient_gain: float = Field(default=0.24, ge=0.0, le=1.0)
    music_gain: float = Field(default=0.46, ge=0.0, le=1.0)
    auto_balance_music: bool = True
    music_theme: str | None = None
    dynamic_page_scores: bool = True
    beat_gap_sec: float = Field(default=0.34, ge=0.05, le=2.0)
    synthesize_missing: bool = True
    engine_id: str | None = None
    stereo: bool = True
    reverb_amount: float = Field(default=0.18, ge=0.0, le=0.6)
    page_numbers: list[int] | None = Field(default=None, max_length=64)

    @field_validator("page_numbers")
    @classmethod
    def _check_page_numbers(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        for pn in v:
            if pn < 1:
                raise ValueError("page_numbers entries must be >= 1")
        return v


_VOICE_REF_MAX_BYTES = 15 * 1024 * 1024
_SAFE_CAST_FILE_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _detect_voice_ref_audio_format(raw: bytes, filename: str | None) -> tuple[str, str]:
    """Validate audio magic bytes and return canonical `(ext, mime)` or raise ValueError."""
    if len(raw) < 12:
        raise ValueError("Reference audio file is empty or too short (min 12 bytes).")
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return ".wav", "audio/wav"
    if raw[:4] == b"OggS":
        return ".ogg", "audio/ogg"
    if raw[:4] == b"fLaC":
        return ".flac", "audio/flac"
    if raw[:3] == b"ID3" or (raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return ".mp3", "audio/mpeg"
    if len(raw) >= 12 and raw[4:8] == b"ftyp":
        return ".m4a", "audio/mp4"
    ext = Path(str(filename or "")).suffix.lower()
    raise ValueError(
        f"Unsupported or unrecognized audio file {ext or '(unknown)'}; upload WAV, MP3, OGG, FLAC, or M4A."
    )


@router.get("/api/audio/catalog", response_model=AudioCatalogResponse)
def get_audio_catalog_endpoint(request: Request) -> dict[str, Any]:
    """Return all supported foley SFX categories, ambient soundbeds, and procedural/Lyria musical score themes."""
    config_manager = getattr(request.app.state, "config_manager", None)
    return {"ok": True, **get_audio_catalog(config_manager)}


class GenerateLyriaScoreRequest(BaseModel):
    model: str = LYRIA_DEFAULT_MODEL
    page_numbers: list[int] | None = Field(default=None, max_length=64)
    themes: dict[int, str] | None = None
    dynamic_page_scores: bool = True
    force: bool = False
    custom_prompt: str | None = Field(default=None, max_length=800)

    @field_validator("page_numbers")
    @classmethod
    def _check_score_page_numbers(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        for pn in v:
            if pn < 1:
                raise ValueError("page_numbers entries must be >= 1")
        return v


@router.post(
    "/api/projects/{slug}/audio/generate-score",
    response_model=GenerateLyriaScoreResponse,
    response_model_by_alias=False,
)
def generate_lyria_score_endpoint(
    request: Request,
    slug: str,
    body: GenerateLyriaScoreRequest = Body(default_factory=GenerateLyriaScoreRequest),
) -> dict[str, Any]:
    """Compose strictly-instrumental Google Lyria film-score loops for interior pages."""
    store = request.app.state.project_store
    config_manager = getattr(request.app.state, "config_manager", None)
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
        pdir = store.project_dir(clean_slug)
        clean_model = validate_lyria_model(body.model)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    # Resolve target interior pages + themes without making any external call in build_playback_script
    script = build_playback_script(
        project,
        pdir,
        readonly=True,
        dynamic_page_scores=body.dynamic_page_scores,
    )
    page_themes_map: dict[str, str] = dict(script.get("page_music_themes") or {})

    pages_by_num = {p.page_number: p for p in project.pages}
    requested_pages = set(body.page_numbers) if body.page_numbers else None
    target_pages: list[Any] = []
    for p in sorted(project.pages, key=lambda pg: pg.page_number):
        if requested_pages is not None:
            if p.page_number in requested_pages:
                target_pages.append(p)
        else:
            tpl_id = resolve_template_id(p.template_id)
            if not bool(KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False)):
                target_pages.append(p)

    if not target_pages:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No matching pages found to score.",
        )

    # Validate explicit theme overrides up front before touching cloud API
    explicit_themes: dict[int, str] = {}
    if body.themes:
        for pn, raw_th in body.themes.items():
            if int(pn) not in pages_by_num:
                continue
            try:
                norm_th = validate_page_music_theme(raw_th)
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
            if norm_th:
                explicit_themes[int(pn)] = norm_th

    tracks: list[dict[str, Any]] = []
    generated_count = 0
    skipped_cached = 0
    try:
        for pg in target_pages:
            pn = pg.page_number
            theme = (
                explicit_themes.get(pn)
                or page_themes_map.get(str(pn))
                or getattr(pg, "music_theme", None)
                or script.get("music_theme")
                or "noir_detective"
            )
            res = generate_project_lyria_score(
                clean_slug,
                pdir,
                str(theme),
                page_number=pn,
                model=clean_model,
                title=project.title or "",
                scene_header=pg.scene_header or "",
                style_preset=getattr(project, "style_preset", None),
                custom_prompt=body.custom_prompt if len(target_pages) == 1 else body.custom_prompt,
                force=body.force,
                config_manager=config_manager,
            )
            tracks.append(res)
            if res.get("cached"):
                skipped_cached += 1
            else:
                generated_count += 1
    except LyriaUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except LyriaGenerationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {
        "ok": True,
        "slug": clean_slug,
        "model": clean_model,
        "generated_count": generated_count,
        "skipped_cached_count": skipped_cached,
        "tracks": tracks,
    }


@router.get("/api/projects/{slug}/playback/script", response_model=PlaybackScriptResponse)
def get_playback_script(
    request: Request,
    slug: str,
    voice_mode: Literal["cast", "single"] = Query(default="cast"),
    single_voice_instruct: str = Query(default=""),
    include_sfx: bool = Query(default=True),
    start_page: int = Query(default=1, ge=1),
    engine_id: str | None = Query(default=None),
    music_theme: str | None = Query(default=None),
    dynamic_page_scores: bool = Query(default=True),
) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    engine_registry = request.app.state.engine_registry
    try:
        clean_slug = validate_slug(slug)
        project = store.get_project(clean_slug)
        pdir = store.project_dir(clean_slug)
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    eff_engine_id = engine_id or project.default_tts_engine_id
    return build_playback_script(
        project,
        pdir,
        voice_mode=voice_mode,
        single_voice_instruct=single_voice_instruct,
        include_sfx=include_sfx,
        start_page=start_page,
        config_manager=config_manager,
        engine_registry=engine_registry,
        requested_engine_id=eff_engine_id,
        music_theme=music_theme,
        dynamic_page_scores=dynamic_page_scores,
    )


@router.post("/api/projects/{slug}/playback/synthesize", response_model=PlaybackSynthesizeResponse)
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
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    target_ids: list[str] = []
    if body.beat_id:
        target_ids.append(body.beat_id.strip())
    for bid in body.beat_ids:
        clean_bid = str(bid or "").strip()
        if clean_bid and clean_bid not in target_ids:
            target_ids.append(clean_bid)
    target_ids = target_ids[:30]
    if not target_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="beat_id or beat_ids is required",
        )

    eff_engine_id = body.engine_id or project.default_tts_engine_id
    music_score_engine = resolve_music_score_engine(config_manager)
    script = build_playback_script(
        project,
        pdir,
        voice_mode=body.voice_mode,
        single_voice_instruct=body.single_voice_instruct,
        include_sfx=body.include_sfx,
        start_page=body.start_page,
        config_manager=config_manager,
        engine_registry=engine_registry,
        requested_engine_id=eff_engine_id,
        music_theme=body.music_theme,
        dynamic_page_scores=body.dynamic_page_scores,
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
        amb_url = beat.get("ambient_bed_url")
        amb_file_ok = False
        if isinstance(amb_url, str) and "/files/audio/" in amb_url:
            amb_fname = amb_url.rsplit("/files/audio/", 1)[-1]
            amb_path = pdir / "audio" / amb_fname
            amb_file_ok = amb_path.is_file() and amb_path.stat().st_size >= 44
        if not amb_url or not amb_file_ok:
            amb_meta = ensure_ambient_bed_wav(
                project.slug,
                pdir,
                str(beat.get("ambient_mood") or "noir_interior"),
            )
            amb_url = amb_meta["audio_url"]
        mus_url = beat.get("music_bed_url")
        mus_file_ok = False
        if isinstance(mus_url, str) and "/files/audio/" in mus_url:
            mus_fname = mus_url.rsplit("/files/audio/", 1)[-1]
            mus_path = pdir / "audio" / mus_fname
            mus_file_ok = mus_path.is_file() and mus_path.stat().st_size >= 44
        if not mus_url or not mus_file_ok:
            mus_meta = ensure_music_score_wav(
                project.slug,
                pdir,
                str(beat.get("music_theme") or "noir_detective"),
                stereo=True,
                music_engine=music_score_engine,
            )
            mus_url = mus_meta["audio_url"]
        if beat["kind"] == "sfx":
            synth = ensure_sfx_stinger_wav(
                project_slug=project.slug,
                project_dir=pdir,
                sfx_text=str(beat.get("sfx_text") or beat.get("text") or ""),
                cache_key=str(beat.get("cache_key") or "") or None,
                force=body.force,
            )
            results.append(
                {
                    "beat_id": bid,
                    "location_id": beat.get("location_id"),
                    "ambient_bed_url": amb_url,
                    "music_bed_url": mus_url,
                    **synth,
                }
            )
            continue
        if beat["kind"] == "silent_panel" or not str(beat.get("text") or "").strip():
            results.append(
                {
                    "ok": True,
                    "beat_id": bid,
                    "cache_key": "",
                    "audio_url": None,
                    "location_id": beat.get("location_id"),
                    "ambient_bed_url": amb_url,
                    "music_bed_url": mus_url,
                    "duration_sec": float(beat.get("duration_sec") or 2.4),
                    "cached": True,
                    "fallback_mode": None,
                }
            )
            continue
        cast_member = None
        if beat.get("cast_id") and beat["cast_id"] in project.cast:
            cast_member = project.cast[beat["cast_id"]]
        ref_audio_path = None
        ref_text = ""
        if cast_member is not None and cast_member.voice_ref_audio_path:
            ref_audio_path = _resolve_safe_voice_ref_audio(cast_member.voice_ref_audio_path, pdir)
            ref_text = cast_member.voice_ref_text or ""
        eff_speed = float(cast_member.voice_speed if cast_member is not None else 1.0) * float(
            beat.get("prosody_speed_mult") or 1.0
        )
        beat_eng_id = resolve_beat_tts_engine_id(
            project,
            cast_member,
            voice_mode=body.voice_mode,
            requested_engine_id=body.engine_id,
        )
        synth = synthesize_text_cached(
            project_slug=project.slug,
            project_dir=pdir,
            text=beat["text"],
            instruct=beat["voice_instruct"],
            config_manager=config_manager,
            engine_registry=engine_registry,
            requested_engine_id=beat_eng_id,
            style=str(beat.get("style") or "speech"),
            speaker=str(beat.get("speaker") or ""),
            voice=cast_member.voice_id if (cast_member is not None and cast_member.voice_id) else None,
            speed=eff_speed,
            exaggeration=float(cast_member.voice_exaggeration) if cast_member is not None else 0.5,
            cfg_weight=float(cast_member.voice_cfg_weight) if cast_member is not None else 0.5,
            ref_audio=ref_audio_path,
            ref_text=ref_text,
            force=body.force,
        )
        results.append(
            {
                "beat_id": bid,
                "location_id": beat.get("location_id"),
                "ambient_bed_url": amb_url,
                "music_bed_url": mus_url,
                **synth,
            }
        )

    primary = results[0]
    return {
        "ok": True,
        "slug": project.slug,
        "beat_id": primary["beat_id"],
        "audio_url": primary.get("audio_url"),
        "ambient_bed_url": primary.get("ambient_bed_url"),
        "music_bed_url": primary.get("music_bed_url"),
        "cache_key": primary.get("cache_key"),
        "duration_sec": primary.get("duration_sec"),
        "cached": primary.get("cached"),
        "engine_id": primary.get("engine_id"),
        "model": primary.get("model"),
        "voice": primary.get("voice"),
        "fallback_mode": primary.get("fallback_mode"),
        "warning": primary.get("warning"),
        "results": results,
    }


@router.post("/api/projects/{slug}/playback/voice-preview", response_model=VoicePreviewResponse)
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
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    instruct = body.instruct.strip()
    speaker = body.speaker.strip()
    ref_audio_path = None
    ref_text = ""
    eff_voice = body.voice
    eff_speed = body.speed if body.speed is not None else 1.0
    eff_exg = body.exaggeration
    eff_cfg = body.cfg_weight
    member_eng_id: str | None = None
    if body.cast_id and body.cast_id in project.cast:
        member = project.cast[body.cast_id]
        if not instruct:
            instruct = member.voice_description.strip()
        if not speaker:
            speaker = member.name.strip()
        if not eff_voice and member.voice_id:
            eff_voice = member.voice_id
        if body.speed is None:
            eff_speed = member.voice_speed
        if eff_exg is None:
            eff_exg = member.voice_exaggeration
        if eff_cfg is None:
            eff_cfg = member.voice_cfg_weight
        member_eng_id = str(member.voice_engine_id or "").strip() or None
        if member.voice_ref_audio_path:
            ref_audio_path = _resolve_safe_voice_ref_audio(member.voice_ref_audio_path, pdir)
            ref_text = member.voice_ref_text or ""
    spoken_text, eff_style, prosody_mult = parse_dialogue_stage_cues(
        body.text, explicit_style=body.style
    )
    try:
        return synthesize_text_cached(
            project_slug=project.slug,
            project_dir=pdir,
            text=spoken_text,
            instruct=instruct,
            config_manager=config_manager,
            engine_registry=engine_registry,
            requested_engine_id=body.engine_id or member_eng_id or project.default_tts_engine_id,
            style=eff_style,
            speaker=speaker,
            voice=eff_voice,
            speed=eff_speed * prosody_mult,
            exaggeration=eff_exg,
            cfg_weight=eff_cfg,
            ref_audio=ref_audio_path,
            ref_text=ref_text,
        )
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post(
    "/api/projects/{slug}/playback/auto-cast-voices",
    response_model=AutoCastVoicesResponse,
    response_model_by_alias=False,
)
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
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/api/projects/{slug}/playback/export-mix",
    response_model=ExportAudioDramaResponse,
)
def export_audio_drama_endpoint(
    request: Request,
    slug: str,
    body: ExportAudioDramaRequest | None = None,
) -> dict[str, Any]:
    store = request.app.state.project_store
    config_manager = request.app.state.config_manager
    engine_registry = request.app.state.engine_registry
    req = body or ExportAudioDramaRequest()
    try:
        clean_slug = validate_slug(slug)
        return export_audio_drama_mix(
            slug=clean_slug,
            project_store=store,
            config_manager=config_manager,
            engine_registry=engine_registry,
            voice_mode=req.voice_mode,
            include_sfx=req.include_sfx,
            include_ambient=req.include_ambient,
            include_music=req.include_music,
            voice_gain=req.voice_gain,
            sfx_gain=req.sfx_gain,
            ambient_gain=req.ambient_gain,
            music_gain=req.music_gain,
            auto_balance_music=req.auto_balance_music,
            music_theme=req.music_theme,
            dynamic_page_scores=req.dynamic_page_scores,
            beat_gap_sec=req.beat_gap_sec,
            synthesize_missing=req.synthesize_missing,
            requested_engine_id=req.engine_id,
            stereo=req.stereo,
            reverb_amount=req.reverb_amount,
            page_numbers=req.page_numbers,
        )
    except CENTRALIZED_VALUE_EXCEPTIONS:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _validate_pcm_wav_bytes(raw: bytes) -> None:
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
    except Exception as exc:
        raise ValueError(f"Invalid or corrupt WAV file: {exc}") from exc
    if sw != 2 or nch not in (1, 2) or not (8000 <= sr <= 96000) or nf <= 0:
        raise ValueError(
            "WAV reference audio must be 16-bit PCM mono/stereo (8–96 kHz) with non-zero duration."
        )
    if nf > sr * 60:
        raise ValueError("WAV reference audio exceeds maximum duration of 60 seconds.")


def _maybe_transcode_voice_ref_to_wav(raw: bytes, ext: str, mime: str) -> tuple[bytes, str, str]:
    """Normalize non-WAV reference audio uploads (MP3/OGG/FLAC/M4A) to 24kHz mono PCM WAV via ffmpeg."""
    if ext == ".wav":
        _validate_pcm_wav_bytes(raw)
        return raw, ext, mime
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return raw, ext, mime
    with tempfile.TemporaryDirectory(prefix="panelpress_vref_") as tmpd:
        src_p = Path(tmpd) / f"input{ext}"
        dst_p = Path(tmpd) / "output.wav"
        src_p.write_bytes(raw)
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-t",
                    "30",
                    "-i",
                    str(src_p),
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-c:a",
                    "pcm_s16le",
                    str(dst_p),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=25,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Reference audio transcode timed out after 25s.") from exc
        if proc.returncode != 0 or not dst_p.is_file() or dst_p.stat().st_size < 44:
            detail = proc.stderr.decode("utf-8", errors="replace").strip()[:220]
            raise ValueError(f"Failed to decode uploaded {ext} audio clip to WAV: {detail or 'invalid audio stream'}")
        if dst_p.stat().st_size > _VOICE_REF_MAX_BYTES:
            raise ValueError("Transcoded WAV reference audio exceeds maximum allowed size (15 MB).")
        return dst_p.read_bytes(), ".wav", "audio/wav"


@router.post(
    "/api/projects/{slug}/cast/{profile_id}/voice-ref",
    response_model=CastVoiceRefResponse,
    response_model_by_alias=False,
)
async def upload_cast_voice_ref_audio(
    request: Request,
    slug: str,
    profile_id: str,
    file: UploadFile = File(...),
    ref_text: str = Form(default=""),
) -> dict[str, Any]:
    """Upload a zero-shot voice-cloning reference audio clip (3-15s WAV/MP3/OGG/FLAC/M4A) for a cast member."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    form_data = await request.form()
    ref_text_provided = "ref_text" in form_data

    raw = await file.read(_VOICE_REF_MAX_BYTES + 1)
    if len(raw) > _VOICE_REF_MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Voice reference audio exceeds maximum size of {_VOICE_REF_MAX_BYTES // (1024 * 1024)} MB.",
        )
    try:
        ext, mime = _detect_voice_ref_audio_format(raw, file.filename)
        raw, ext, mime = await anyio.to_thread.run_sync(_maybe_transcode_voice_ref_to_wav, raw, ext, mime)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
        except CENTRALIZED_VALUE_EXCEPTIONS:
            raise
        if profile_id not in project.cast:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast profile {profile_id!r} not found",
            )
        pdir = store.project_dir(clean_slug)
        refs_dir = pdir / "audio" / "voice_refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        refs_dir_resolved = refs_dir.resolve()
        raw_pid = profile_id.strip()
        safe_stem = _SAFE_CAST_FILE_RE.sub("_", raw_pid) or "cast"
        if safe_stem != raw_pid:
            safe_stem = f"{safe_stem}_{hashlib.sha1(raw_pid.encode('utf-8')).hexdigest()[:6]}"
        rel_path = f"audio/voice_refs/{safe_stem}_ref{ext}"
        dest = refs_dir / f"{safe_stem}_ref{ext}"

        # Clean up any previous ref file with a different extension for this cast profile
        member = project.cast[profile_id]
        old_rel = str(member.voice_ref_audio_path or "").strip()
        if old_rel and old_rel != rel_path:
            old_safe = resolve_safe_repo_path(old_rel, pdir)
            if old_safe is not None and old_safe.is_file() and old_safe.resolve().parent == refs_dir_resolved:
                old_safe.unlink(missing_ok=True)

        fd, tmp_name = tempfile.mkstemp(prefix=".vref_", suffix=ext, dir=str(refs_dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            os.replace(tmp_name, dest)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise

        member.voice_ref_audio_path = rel_path
        if ref_text_provided:
            member.voice_ref_text = str(ref_text or "").strip()
        saved = store.save_project(project)

    return {
        "ok": True,
        "slug": clean_slug,
        "cast_id": profile_id,
        "voice_ref_audio_path": rel_path,
        "voice_ref_audio_url": f"/api/projects/{clean_slug}/files/{rel_path}",
        "voice_ref_text": saved.cast[profile_id].voice_ref_text,
        "size_bytes": len(raw),
        "content_type": mime,
        "project": saved.model_dump(mode="json"),
    }


@router.delete(
    "/api/projects/{slug}/cast/{profile_id}/voice-ref",
    response_model=CastVoiceRefResponse,
    response_model_by_alias=False,
)
def delete_cast_voice_ref_audio(
    request: Request,
    slug: str,
    profile_id: str,
) -> dict[str, Any]:
    """Clear a cast member's zero-shot voice-cloning reference clip."""
    store = request.app.state.project_store
    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
        except CENTRALIZED_VALUE_EXCEPTIONS:
            raise
        if profile_id not in project.cast:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cast profile {profile_id!r} not found",
            )
        pdir = store.project_dir(clean_slug)
        refs_dir = (pdir / "audio" / "voice_refs").resolve()
        member = project.cast[profile_id]
        old_rel = str(member.voice_ref_audio_path or "").strip()
        if old_rel:
            old_safe = resolve_safe_repo_path(old_rel, pdir)
            if old_safe is not None and old_safe.is_file() and old_safe.resolve().parent == refs_dir:
                old_safe.unlink(missing_ok=True)
        member.voice_ref_audio_path = None
        member.voice_ref_text = ""
        saved = store.save_project(project)

    return {
        "ok": True,
        "slug": clean_slug,
        "cast_id": profile_id,
        "voice_ref_audio_path": None,
        "voice_ref_audio_url": None,
        "voice_ref_text": "",
        "size_bytes": 0,
        "content_type": None,
        "project": saved.model_dump(mode="json"),
    }
