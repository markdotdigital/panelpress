"""Comic playback scripting, VoiceDesign character voice derivation, and WAV synthesis cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import wave
from pathlib import Path
from typing import Any, Literal

from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.tiiny import (
    TIINY_TTS_VOICEDESIGN_MODEL,
    TiinyAdapter,
    TiinyBusyError,
    is_tiiny_art_mode_active,
)
from panelpress.adapters.writer import extract_json_object
from panelpress.compositor.lettering import normalize_sfx_text, sanitize_comic_text
from panelpress.config import ConfigManager
from panelpress.models import CastMember, EngineConfig, Page, ProjectState, Slot
from panelpress.project_store import ProjectStore
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W, resolve_template_id

DEFAULT_NARRATOR_VOICE_INSTRUCT = (
    "Crisp, cinematic graphic-novel narrator voice with measured pacing, clear diction, "
    "and atmospheric dramatic tension."
)
DEFAULT_BW_MANGA_NARRATOR_INSTRUCT = (
    "Cool, smoky noir manga storyteller voice with composed gravity and crisp articulation."
)

_STYLE_DELIVERY_HINT: dict[str, str] = {
    "speech": "",
    "thought": "spoken softly as an intimate internal monologue",
    "shout": "energetic raised voice with urgent dramatic intensity",
    "whisper": "hushed, quiet conspiratorial whisper",
}


def wav_duration_sec(path: Path) -> float:
    """Return WAV duration in seconds from disk, or 0.0 if unreadable."""
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate > 0 else 0.0
    except Exception:
        return 0.0


def _estimate_speech_duration(text: str) -> float:
    words = len(re.findall(r"\S+", text or ""))
    return round(max(1.4, min(14.0, words * 0.42 + 0.6)), 2)


def audio_cache_key(model_id: str, instruct: str, text: str) -> str:
    payload = f"{model_id.strip()}|{instruct.strip()}|{text.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def resolve_speaker_cast_member(project: ProjectState, speaker: str) -> CastMember | None:
    clean = str(speaker or "").strip().lower()
    if not clean:
        return None
    if clean in project.cast:
        return project.cast[clean]
    for cid, member in project.cast.items():
        if cid.lower() == clean or member.name.strip().lower() == clean:
            return member
    for member in project.cast.values():
        mname = member.name.strip().lower()
        if mname and (clean in mname or mname in clean):
            return member
    return None


def derive_default_voice_instruct(
    speaker: str,
    cast_member: CastMember | None = None,
    *,
    style: str = "speech",
    render_mode: str = "color",
    narrator_voice_description: str = "",
) -> str:
    """Build a vivid VoiceDesign instruction from a cast profile (or sensible narrator fallback)."""
    spk = str(speaker or "").strip()
    low_spk = spk.lower()
    hint = _STYLE_DELIVERY_HINT.get(str(style or "speech").strip().lower(), "")

    if low_spk in {"narrator", "caption", "cover", "title", ""}:
        base = (narrator_voice_description or "").strip() or (
            DEFAULT_BW_MANGA_NARRATOR_INSTRUCT
            if render_mode == "bw_manga"
            else DEFAULT_NARRATOR_VOICE_INSTRUCT
        )
        return f"{base}; {hint}." if hint else base

    if cast_member is not None and (cast_member.voice_description or "").strip():
        base = cast_member.voice_description.strip().rstrip(".")
        return f"{base}; {hint}." if hint else base

    if cast_member is not None:
        traits = " ".join(
            part
            for part in (
                cast_member.canonical_hair_lock,
                cast_member.sheet_notes,
                cast_member.default_wardrobe,
            )
            if part
        ).lower()
        cues: list[str] = []
        if any(w in traits for w in ("goblin", "gnome", "imp", "gremlin")):
            cues.append("raspy, spirited, slightly gravelly character voice")
        elif any(w in traits for w in ("robot", "android", "cyborg", "visor", "chrome")):
            cues.append("measured, crisp, slightly metallic flat authoritative cadence")
        elif any(w in traits for w in ("owl", "mob boss", "don ", "commander", "captain", "professor")):
            cues.append("commanding, composed, resonant baritone voice")
        elif any(w in traits for w in ("woman", "girl", "heroine", "gown", "princess", "queen", "she ")):
            cues.append("expressive, clear young-adult female voice")
        elif any(w in traits for w in ("detective", "noir", "trenchcoat", "gruff", "scar")):
            cues.append("weathered, sharp noir voice with dry wit")
        else:
            cues.append(f"distinctive, expressive character voice suited to {cast_member.name}")
        base = ", ".join(cues)
        return f"{base}; {hint}." if hint else base

    base = f"Expressive comic dialogue voice for {spk or 'Character'}"
    return f"{base}; {hint}." if hint else base


def _ordered_template_slots(
    template_id: str,
    reading_direction: Literal["ltr", "rtl"],
) -> list[dict[str, Any]]:
    meta = KOMA_TEMPLATES.get(resolve_template_id(template_id))
    if not meta:
        return []
    slots = list(meta.get("slots") or [])
    if reading_direction != "rtl":
        return slots

    base_slots = [s for s in slots if not s.get("is_inset", False)]
    inset_slots = [s for s in slots if s.get("is_inset", False)]

    # Group non-inset panels into approximate horizontal bands, then sort bands top->bottom and right->left.
    bands: list[list[dict[str, Any]]] = []
    for s in sorted(base_slots, key=lambda x: (x["bbox"][1], -x["bbox"][0])):
        y0, y1 = s["bbox"][1], s["bbox"][3]
        placed = False
        for band in bands:
            by0 = min(item["bbox"][1] for item in band)
            by1 = max(item["bbox"][3] for item in band)
            overlap = max(0, min(y1, by1) - max(y0, by0))
            min_h = max(1, min(y1 - y0, by1 - by0))
            if overlap >= min_h * 0.35:
                band.append(s)
                placed = True
                break
        if not placed:
            bands.append([s])

    ordered: list[dict[str, Any]] = []
    bands.sort(key=lambda b: min(item["bbox"][1] for item in b))
    for band in bands:
        band.sort(key=lambda item: -((item["bbox"][0] + item["bbox"][2]) * 0.5))
        ordered.extend(band)
    inset_slots.sort(key=lambda item: (item["bbox"][1], -item["bbox"][0]))
    ordered.extend(inset_slots)
    return ordered


def _norm_bbox(bbox: tuple[int, int, int, int] | list[int]) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    return [
        round(max(0.0, min(1.0, x0 / PAGE_W)), 4),
        round(max(0.0, min(1.0, y0 / PAGE_H)), 4),
        round(max(0.0, min(1.0, x1 / PAGE_W)), 4),
        round(max(0.0, min(1.0, y1 / PAGE_H)), 4),
    ]


def _order_slot_items(
    items: list[Any],
    reading_direction: Literal["ltr", "rtl"],
) -> list[Any]:
    def _sort_key(idx_item: tuple[int, Any]) -> tuple[int, float, float, int]:
        idx, item = idx_item
        coords = getattr(item, "coords", None)
        if not coords:
            return (1, 0.0, 0.0, idx)
        x0, y0, x1, _y1 = [float(v) for v in coords]
        horiz = -((x0 + x1) * 0.5) if reading_direction == "rtl" else x0
        return (0, round(y0 * 4.0) / 4.0, horiz, idx)

    return [item for _, item in sorted(enumerate(items), key=_sort_key)]


def _slot_panel_image_url(slug: str, slot: Slot | None) -> str | None:
    if slot is None or not slot.renders:
        return None
    active = next(
        (r for r in slot.renders if r.render_id == slot.active_render_id),
        slot.renders[-1],
    )
    if not active.image_path:
        return None
    return f"/api/projects/{slug}/files/{active.image_path}"


def _page_image_url(slug: str, page: Page) -> str | None:
    if not page.composite_path:
        return None
    return f"/api/projects/{slug}/files/{page.composite_path}"


def build_playback_script(
    project: ProjectState,
    project_dir: Path,
    *,
    voice_mode: Literal["cast", "single"] = "cast",
    single_voice_instruct: str = "",
    include_sfx: bool = True,
    start_page: int = 1,
    tts_model_id: str = TIINY_TTS_VOICEDESIGN_MODEL,
) -> dict[str, Any]:
    """Compile ordered audio/camera beats across the issue (covers + panels + captions/balloons/SFX)."""
    beats: list[dict[str, Any]] = []
    audio_dir = project_dir / "audio"
    rdir: Literal["ltr", "rtl"] = project.reading_direction
    narrator_base = (single_voice_instruct or "").strip() or (
        (project.narrator_voice_description or "").strip()
        or (
            DEFAULT_BW_MANGA_NARRATOR_INSTRUCT
            if project.render_mode == "bw_manga"
            else DEFAULT_NARRATOR_VOICE_INSTRUCT
        )
    )

    pages = sorted(project.pages, key=lambda p: p.page_number)
    for page in pages:
        if page.page_number < int(start_page):
            continue
        tpl_id = resolve_template_id(page.template_id)
        tpl_meta = KOMA_TEMPLATES.get(tpl_id, {})
        is_cover = bool(tpl_meta.get("is_cover", False))
        cover_role = tpl_meta.get("cover_role")
        page_img_url = _page_image_url(project.slug, page)

        def _append_beat(
            *,
            kind: str,
            slot_id: str,
            panel_id: str,
            speaker: str,
            text: str,
            style: str = "speech",
            panel_bbox: list[float] | None = None,
            item_coords: list[float] | None = None,
            panel_image_url: str | None = None,
            cast_id: str | None = None,
            page_number: int = page.page_number,
            tpl_id_val: str = tpl_id,
            is_cover_val: bool = is_cover,
            cover_role_val: str | None = cover_role,
            page_img_val: str | None = page_img_url,
        ) -> None:
            clean_txt = sanitize_comic_text(text).strip()
            if not clean_txt:
                return
            if voice_mode == "single":
                instruct = derive_default_voice_instruct(
                    "Narrator",
                    None,
                    style=style,
                    render_mode=project.render_mode,
                    narrator_voice_description=narrator_base,
                )
            else:
                member = resolve_speaker_cast_member(project, speaker)
                instruct = derive_default_voice_instruct(
                    speaker,
                    member,
                    style=style,
                    render_mode=project.render_mode,
                    narrator_voice_description=narrator_base,
                )
            key = audio_cache_key(tts_model_id, instruct, clean_txt)
            wav_path = audio_dir / f"{key}.wav"
            is_cached = wav_path.is_file() and wav_path.stat().st_size >= 44
            dur = wav_duration_sec(wav_path) if is_cached else 0.0
            if dur <= 0.0:
                dur = _estimate_speech_duration(clean_txt)
            beats.append(
                {
                    "beat_id": f"b_{len(beats) + 1:04d}",
                    "kind": kind,
                    "page_number": page_number,
                    "template_id": tpl_id_val,
                    "is_cover": is_cover_val,
                    "cover_role": cover_role_val,
                    "slot_id": slot_id,
                    "panel_id": panel_id,
                    "speaker": speaker,
                    "cast_id": cast_id,
                    "style": style,
                    "text": clean_txt,
                    "voice_instruct": instruct,
                    "cache_key": key,
                    "cached": is_cached,
                    "audio_url": f"/api/projects/{project.slug}/files/audio/{key}.wav" if is_cached else None,
                    "duration_sec": dur,
                    "panel_bbox": panel_bbox or [0.0, 0.0, 1.0, 1.0],
                    "item_coords": item_coords,
                    "page_image_url": page_img_val,
                    "panel_image_url": panel_image_url,
                }
            )

        if is_cover and cover_role == "front":
            cmeta = page.cover_meta
            title_txt = (cmeta.cover_title or project.title or "").strip()
            sub_txt = (cmeta.cover_subtitle or project.subtitle or "").strip()
            tag_txt = (cmeta.tagline or "").strip()
            parts = [p for p in (title_txt, sub_txt, tag_txt) if p]
            if parts:
                _append_beat(
                    kind="cover_title",
                    slot_id="s1",
                    panel_id=f"p{page.page_number}_s1",
                    speaker="Narrator",
                    text=". ".join(parts),
                    panel_bbox=[0.0, 0.0, 1.0, 1.0],
                    panel_image_url=_slot_panel_image_url(project.slug, page.slots.get("s1")),
                )
            continue

        if is_cover and cover_role == "back":
            syn_txt = (page.cover_meta.synopsis or project.synopsis or "").strip()
            if syn_txt:
                _append_beat(
                    kind="cover_synopsis",
                    slot_id="s1",
                    panel_id=f"p{page.page_number}_s1",
                    speaker="Narrator",
                    text=syn_txt,
                    panel_bbox=[0.0, 0.0, 1.0, 1.0],
                    panel_image_url=_slot_panel_image_url(project.slug, page.slots.get("s1")),
                )
            continue

        ordered_tpl_slots = _ordered_template_slots(tpl_id, rdir)
        for tpl_slot in ordered_tpl_slots:
            sid = str(tpl_slot["slot_id"])
            slot = page.slots.get(sid)
            if slot is None:
                continue
            bbox = _norm_bbox(tpl_slot["bbox"])
            p_img_url = _slot_panel_image_url(project.slug, slot)
            panel_beat_start = len(beats)

            for cap in _order_slot_items(list(slot.captions or []), rdir):
                _append_beat(
                    kind="caption",
                    slot_id=sid,
                    panel_id=slot.panel_id,
                    speaker="Narrator",
                    text=cap.text,
                    style="speech",
                    panel_bbox=bbox,
                    item_coords=list(cap.coords) if cap.coords else None,
                    panel_image_url=p_img_url,
                )

            for bal in _order_slot_items(list(slot.balloons or []), rdir):
                member = resolve_speaker_cast_member(project, bal.speaker)
                _append_beat(
                    kind="balloon",
                    slot_id=sid,
                    panel_id=slot.panel_id,
                    speaker=bal.speaker,
                    cast_id=member.id if member else None,
                    text=bal.text,
                    style=getattr(bal, "style", "speech"),
                    panel_bbox=bbox,
                    item_coords=list(bal.coords) if bal.coords else None,
                    panel_image_url=p_img_url,
                )

            if include_sfx:
                for sfx in list(slot.sfx or []):
                    sfx_clean = normalize_sfx_text(sfx.text)
                    if not sfx_clean:
                        continue
                    _append_beat(
                        kind="sfx",
                        slot_id=sid,
                        panel_id=slot.panel_id,
                        speaker="Narrator",
                        text=sfx_clean.capitalize() + "!",
                        style="whisper",
                        panel_bbox=bbox,
                        item_coords=None,
                        panel_image_url=p_img_url,
                    )

            if len(beats) == panel_beat_start and (p_img_url or page_img_url):
                beats.append(
                    {
                        "beat_id": f"b_{len(beats) + 1:04d}",
                        "kind": "silent_panel",
                        "page_number": page.page_number,
                        "template_id": tpl_id,
                        "is_cover": False,
                        "cover_role": None,
                        "slot_id": sid,
                        "panel_id": slot.panel_id,
                        "speaker": "",
                        "cast_id": None,
                        "style": "speech",
                        "text": "",
                        "voice_instruct": "",
                        "cache_key": "",
                        "cached": True,
                        "audio_url": None,
                        "duration_sec": 2.4,
                        "panel_bbox": bbox,
                        "item_coords": None,
                        "page_image_url": page_img_url,
                        "panel_image_url": p_img_url,
                    }
                )

    cached_count = sum(1 for b in beats if b["cached"] and b["kind"] != "silent_panel")
    spoken_count = sum(1 for b in beats if b["kind"] != "silent_panel")
    total_dur = round(sum(float(b["duration_sec"] or 0.0) for b in beats), 2)
    return {
        "ok": True,
        "slug": project.slug,
        "title": project.title,
        "voice_mode": voice_mode,
        "reading_direction": rdir,
        "tts_model": tts_model_id,
        "beat_count": len(beats),
        "spoken_count": spoken_count,
        "cached_count": cached_count,
        "estimated_duration_sec": total_dur,
        "beats": beats,
    }


def _select_tiiny_tts_engine(
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    requested_engine_id: str | None = None,
) -> tuple[EngineConfig | None, TiinyAdapter | None]:
    cfg = config_manager.load()
    candidates = [e for e in cfg.engines if e.enabled and e.adapter == "tiiny_ai"]
    if requested_engine_id:
        exact = [e for e in candidates if e.id == requested_engine_id]
        candidates = exact or candidates
    for eng in candidates:
        adapter = engine_registry.get_writer_adapter(eng.adapter)
        if isinstance(adapter, TiinyAdapter):
            return eng, adapter
    return None, None


def synthesize_text_cached(
    *,
    project_slug: str,
    project_dir: Path,
    text: str,
    instruct: str,
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    requested_engine_id: str | None = None,
    model_id: str = TIINY_TTS_VOICEDESIGN_MODEL,
) -> dict[str, Any]:
    """Synthesize text via Tiiny VoiceDesign with content-addressed WAV caching + browser fallback."""
    clean_text = sanitize_comic_text(text).strip()
    if not clean_text:
        raise ValueError("Cannot synthesize empty text.")
    clean_instruct = (instruct or DEFAULT_NARRATOR_VOICE_INSTRUCT).strip()
    key = audio_cache_key(model_id, clean_instruct, clean_text)
    audio_dir = project_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    target_path = audio_dir / f"{key}.wav"

    if target_path.is_file() and target_path.stat().st_size >= 44:
        return {
            "ok": True,
            "cache_key": key,
            "audio_url": f"/api/projects/{project_slug}/files/audio/{key}.wav",
            "duration_sec": wav_duration_sec(target_path) or _estimate_speech_duration(clean_text),
            "cached": True,
            "engine_id": None,
            "model": model_id,
            "fallback_mode": None,
        }

    eng, adapter = _select_tiiny_tts_engine(
        config_manager, engine_registry, requested_engine_id=requested_engine_id
    )
    if eng is None or adapter is None:
        return {
            "ok": True,
            "cache_key": key,
            "audio_url": None,
            "duration_sec": _estimate_speech_duration(clean_text),
            "cached": False,
            "engine_id": None,
            "model": model_id,
            "fallback_mode": "browser_speech",
            "warning": "No enabled Tiiny TTS engine configured; using browser speech synthesis.",
        }

    try:
        res = adapter.synthesize_speech(
            eng,
            clean_text,
            model=model_id,
            instruct=clean_instruct,
            response_format="wav",
        )
        audio_bytes = bytes(res["audio_bytes"])
        fd, tmp_name = tempfile.mkstemp(prefix=f"{key}_", suffix=".tmp", dir=str(audio_dir))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(audio_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target_path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

        dur = float(res.get("duration_sec") or 0.0) or _estimate_speech_duration(clean_text)
        return {
            "ok": True,
            "cache_key": key,
            "audio_url": f"/api/projects/{project_slug}/files/audio/{key}.wav",
            "duration_sec": dur,
            "cached": False,
            "engine_id": eng.id,
            "model": str(res.get("model") or model_id),
            "fallback_mode": None,
        }
    except (TiinyBusyError, Exception) as exc:
        return {
            "ok": True,
            "cache_key": key,
            "audio_url": None,
            "duration_sec": _estimate_speech_duration(clean_text),
            "cached": False,
            "engine_id": eng.id,
            "model": model_id,
            "fallback_mode": "browser_speech",
            "warning": str(exc),
        }


def auto_cast_project_voices(
    *,
    slug: str,
    project_store: ProjectStore,
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Use active writer LLM (or deterministic fallback) to author vivid VoiceDesign profiles for the cast."""
    project = project_store.get_project(slug)
    cfg = config_manager.load()

    writer_eng: EngineConfig | None = None
    if project.default_writer_engine_id:
        cand = next((e for e in cfg.engines if e.id == project.default_writer_engine_id and e.enabled), None)
        if cand is not None:
            writer_eng = cand
    if writer_eng is None:
        writer_eng = next(
            (e for e in cfg.engines if e.enabled and e.role in {"writer", "both"} and e.adapter in {"tiiny_ai", "lm_studio", "ollama", "openai_compat"}),
            None,
        )

    parsed_voices: dict[str, Any] = {}
    used_model: str | None = None
    if writer_eng is not None and not (writer_eng.adapter == "tiiny_ai" and is_tiiny_art_mode_active()):
        adapter = engine_registry.get_writer_adapter(writer_eng.adapter)
        if adapter is not None:
            cast_lines = [
                {
                    "id": cid,
                    "name": m.name,
                    "traits": m.canonical_hair_lock,
                    "wardrobe": m.default_wardrobe,
                    "notes": m.sheet_notes,
                    "existing_voice": m.voice_description,
                }
                for cid, m in project.cast.items()
            ]
            prompt = (
                "Design distinct, expressive Qwen3-VoiceDesign natural-language voice descriptions for each "
                "comic character and the narrator. Keep each voice_description under 18 words specifying "
                "timbre, pitch, age/personality, and cadence.\n"
                f"Title: {project.title}\nRender Mode: {project.render_mode}\n"
                f"Synopsis: {project.synopsis or '(short comic)'}\n"
                f"Cast JSON: {json.dumps(cast_lines)}\n"
                'Return ONLY JSON: {"narrator_voice_description": str, "cast": {"<id>": str}}'
            )
            try:
                reply = adapter.chat(
                    writer_eng,
                    [
                        {"role": "system", "content": "You are a voice casting director. Return strict JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    model=writer_eng.default_model,
                    temperature=0.35,
                    max_tokens=1024,
                    priority="interactive",
                    enable_thinking=False,
                )
                parsed = extract_json_object(str(reply.get("content") or reply.get("raw_content") or ""))
                if isinstance(parsed, dict):
                    parsed_voices = parsed
                    used_model = str(reply.get("model") or writer_eng.default_model or "")
            except Exception:
                parsed_voices = {}

    # Persist generated + deterministic fallback descriptions
    if overwrite or not (project.narrator_voice_description or "").strip():
        cand_narr = str(parsed_voices.get("narrator_voice_description") or "").strip()
        project.narrator_voice_description = cand_narr or (
            DEFAULT_BW_MANGA_NARRATOR_INSTRUCT
            if project.render_mode == "bw_manga"
            else DEFAULT_NARRATOR_VOICE_INSTRUCT
        )

    llm_cast_map = parsed_voices.get("cast") if isinstance(parsed_voices.get("cast"), dict) else {}
    updated_cast: dict[str, str] = {}
    for cid, member in project.cast.items():
        if overwrite or not (member.voice_description or "").strip():
            llm_desc = str(llm_cast_map.get(cid) or llm_cast_map.get(member.name) or "").strip()
            member.voice_description = llm_desc or derive_default_voice_instruct(
                member.name,
                member,
                render_mode=project.render_mode,
            )
        updated_cast[cid] = member.voice_description

    saved = project_store.save_project(project)
    return {
        "ok": True,
        "slug": saved.slug,
        "narrator_voice_description": saved.narrator_voice_description,
        "cast_voices": updated_cast,
        "model": used_model,
        "project": saved.model_dump(mode="json"),
    }
