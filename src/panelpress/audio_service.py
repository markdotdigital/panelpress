"""Comic playback scripting, VoiceDesign character voice derivation, and WAV synthesis cache."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Literal

import numpy as np

from panelpress.adapters.cloud_image import resolve_secret_env
from panelpress.adapters.cloud_tts import (
    ELEVENLABS_PREMADE_VOICES,
    ELEVENLABS_TTS_DEFAULT_MODEL,
    GEMINI_TTS_DEFAULT_MODEL,
    GEMINI_TTS_FEMALE_VOICES,
    GEMINI_TTS_MALE_VOICES,
    GEMINI_TTS_VOICES,
    KOKORO_COMPAT_VOICES,
    OPENAI_TTS_DEFAULT_MODEL,
    OPENAI_VOICES,
    ElevenLabsTTSAdapter,
    GeminiTTSAdapter,
    OpenAITTSAdapter,
    select_elevenlabs_voice,
    select_gemini_voice,
    select_openai_compat_voice,
)
from panelpress.adapters.kokoro_tts import (
    KOKORO_DEFAULT_MODEL,
    KOKORO_LOCAL_ENDPOINT,
    KOKORO_VOICES,
    KokoroTTSAdapter,
    is_local_runtime_available,
    select_kokoro_voice,
)
from panelpress.adapters.qwen3_tts import (
    QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
    QWEN3_TTS_LOCAL_ENDPOINT,
    Qwen3TTSAdapter,
    is_qwen3_local_runtime_available,
    resolve_qwen3_target_model,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.tiiny import (
    TIINY_TTS_CLONE_MODEL,
    TIINY_TTS_VOICEDESIGN_MODEL,
    TiinyAdapter,
    TiinyBusyError,
    is_tiiny_art_mode_active,
)
from panelpress.adapters.writer import extract_json_object
from panelpress.compositor.lettering import (
    normalize_sfx_text,
    parse_dialogue_stage_cues,
    sanitize_comic_text,
)
from panelpress.config import ConfigManager
from panelpress.models import CastMember, EngineConfig, Page, ProjectState, Slot
from panelpress.music_gen import (
    LYRIA_CATALOG_MODELS,
    find_cached_lyria_score,
    is_lyria_configured,
)
from panelpress.project_store import ProjectStore, resolve_safe_repo_path
from panelpress.score_synth import (
    ensure_music_score_wav,
    infer_music_theme,
    list_music_themes,
    resolve_page_music_theme,
)
from panelpress.sfx_synth import SFX_SYNTH_VERSION, categorize_sfx_detailed, list_sfx_categories
from panelpress.sfx_synth import synthesize_sfx_stinger_wav as _synth_foley_sfx_wav
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W, resolve_template_id

DEFAULT_NARRATOR_VOICE_INSTRUCT = (
    "Crisp, cinematic graphic-novel narrator voice with measured pacing, clear diction, "
    "and atmospheric dramatic tension."
)
DEFAULT_BW_MANGA_NARRATOR_INSTRUCT = (
    "Cool, composed noir manga storyteller voice with steady gravity and crisp studio articulation."
)

_VOICEDESIGN_DEGRAVEL_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:slightly\s+)?gravelly\b", re.IGNORECASE), "deep warm"),
    (re.compile(r"\b(?:slightly\s+)?raspy\b", re.IGNORECASE), "low steady"),
    (re.compile(r"\b(?:warm\s+)?smoky\b", re.IGNORECASE), "smooth warm"),
    (re.compile(r"\bhoarse\b", re.IGNORECASE), "low measured"),
    (re.compile(r"\bcreaky\b", re.IGNORECASE), "calm resonant"),
    (re.compile(r"\bdry\s+textured\b", re.IGNORECASE), "crisp clear"),
    (re.compile(r"\bbreathy\s+static\b", re.IGNORECASE), "soft clear"),
)


def _sanitize_voicedesign_instruct(instruct: str) -> str:
    """Replace codec-degrading texture buzzwords on VoiceDesign models (Qwen3-TTS-12Hz)."""
    cleaned = str(instruct or "").strip()
    if not cleaned:
        return cleaned
    for pat, repl in _VOICEDESIGN_DEGRAVEL_RULES:
        cleaned = pat.sub(repl, cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()

_STYLE_DELIVERY_HINT: dict[str, str] = {
    "speech": "",
    "whisper": "hushed, breathy intimate close-mic whisper, quiet conspiratorial tone",
    "shout": "explosive high-energy projected shout, urgent intense dramatic projection",
    "thought": "soft introspective internal monologue, reflective intimate cadence",
}

_STYLE_SPEED_MULT: dict[str, float] = {
    "speech": 1.0,
    "whisper": 0.91,
    "shout": 1.08,
    "thought": 0.94,
}

_RADIO_FX_RE = re.compile(r"\b(?:radio|comms?|intercom|headset|helmet|walkie|pa\s+system|broadcast)\b", re.IGNORECASE)


def _compute_effective_voice_speed(
    base_speed: float = 1.0,
    style: str = "speech",
    *,
    prosody_mult: float = 1.0,
) -> float:
    norm_style = str(style or "speech").strip().lower()
    mult = _STYLE_SPEED_MULT.get(norm_style, 1.0) * float(prosody_mult or 1.0)
    return round(max(0.7, min(1.4, float(base_speed or 1.0) * mult)), 2)


def _get_engine_probed_voices(
    engine: EngineConfig | None,
    engine_registry: EngineRegistry | None,
) -> list[str]:
    if engine is None:
        return []
    raw_extra = (engine.extra or {}).get("voices")
    if isinstance(raw_extra, list) and raw_extra:
        return [str(v).strip() for v in raw_extra if str(v).strip()]
    if engine_registry is not None:
        try:
            probe = engine_registry.cached_probe(engine)
            if probe is not None:
                for src in (probe.details or {}, probe.inventory or {}):
                    vs = src.get("voices") if isinstance(src, dict) else None
                    if isinstance(vs, list) and vs:
                        return [str(v).strip() for v in vs if str(v).strip()]
        except Exception:
            pass
    return []


def resolve_beat_tts_engine_id(
    project: ProjectState,
    member: CastMember | None,
    *,
    voice_mode: Literal["cast", "single"] = "cast",
    requested_engine_id: str | None = None,
) -> str | None:
    """
    Resolve effective TTS engine ID consistently across playback scripting,
    beat synthesis, and Audio Drama / Motion Comic mastering:
    - An explicit session override (`requested_engine_id` differing from `project.default_tts_engine_id`)
      wins for all beats.
    - Otherwise in `cast` mode, a character's pinned `member.voice_engine_id` wins.
    - Otherwise fall back to `requested_engine_id` or `project.default_tts_engine_id`.
    """
    req_clean = str(requested_engine_id or "").strip() or None
    proj_default = str(project.default_tts_engine_id or "").strip() or None
    if req_clean and req_clean != proj_default:
        return req_clean
    if voice_mode == "cast" and member is not None:
        char_eng = str(member.voice_engine_id or "").strip() or None
        if char_eng:
            return char_eng
    return req_clean or proj_default


def _voice_pool_for_engine(
    engine: EngineConfig | None,
    engine_registry: EngineRegistry | None = None,
) -> list[str]:
    probed = _get_engine_probed_voices(engine, engine_registry)
    if probed:
        return probed
    if engine is None:
        return list(KOKORO_VOICES)
    if engine.adapter == "kokoro_tts":
        return list(KOKORO_VOICES)
    if engine.adapter == "elevenlabs_tts":
        return list(ELEVENLABS_PREMADE_VOICES.keys())
    if engine.adapter == "gemini_tts":
        return list(GEMINI_TTS_VOICES)
    if engine.adapter == "openai_tts":
        from panelpress.adapters.cloud_tts import _is_native_openai_tts

        if _is_native_openai_tts(engine.endpoint or ""):
            return list(OPENAI_VOICES)
        return list(KOKORO_COMPAT_VOICES)
    return []


def assign_distinct_project_voices(
    project: ProjectState,
    engine: EngineConfig | None = None,
    available_voices: list[str] | None = None,
    *,
    engine_registry: EngineRegistry | None = None,
    overwrite: bool = False,
) -> dict[str, str]:
    """Assign non-colliding voice IDs to cast members matching gender/age/accent cues."""
    pool = [v for v in (available_voices or _voice_pool_for_engine(engine, engine_registry)) if v]
    if not pool:
        return {}
    used: set[str] = set()
    # Keep explicitly pinned voices first when not overwriting
    if not overwrite:
        for member in project.cast.values():
            if member.voice_id and member.voice_id.strip():
                used.add(member.voice_id.strip())

    gemini_f = {v.lower() for v in GEMINI_TTS_FEMALE_VOICES}
    gemini_m = {v.lower() for v in GEMINI_TTS_MALE_VOICES}

    def _matches_gender(voice_id: str, want: str | None) -> int:
        lv = voice_id.lower()
        is_f_id = lv.startswith(("af_", "bf_")) or lv in {
            "nova", "coral", "shimmer", "sage", "sarah", "matilda", "aria", "charlotte", "lily", "jessica", "laura", "alice",
        } or lv in gemini_f
        is_m_id = lv.startswith(("am_", "bm_")) or lv in {
            "onyx", "ash", "ballad", "echo", "verse", "fable", "brian", "george", "bill", "daniel", "eric", "chris", "roger", "liam", "callum",
        } or lv in gemini_m
        if want == "female":
            return 2 if is_f_id else (0 if is_m_id else 1)
        if want == "male":
            return 2 if is_m_id else (0 if is_f_id else 1)
        return 1

    assigned: dict[str, str] = {}
    for cid, member in sorted(project.cast.items()):
        if not overwrite and member.voice_id and member.voice_id.strip():
            assigned[cid] = member.voice_id.strip()
            continue
        cue = f"{member.name} {member.voice_description} {member.canonical_hair_lock} {member.sheet_notes}".lower()
        want: str | None = None
        has_f = any(tok in cue for tok in ("female", "woman", "girl", "princess", "queen", "heroine", "she ", "lady "))
        has_m = any(tok in cue for tok in ("male", "man", "boy", "baritone", "bass", "detective", "commander", "captain", "he ", "mr "))
        if has_f and not has_m:
            want = "female"
        elif has_m and not has_f:
            want = "male"
        unused = [v for v in pool if v not in used]
        candidates = unused if unused else pool
        best_voice = max(
            candidates,
            key=lambda v: (
                _matches_gender(v, want),
                1 if (v.startswith("bf_") or v.startswith("bm_")) and ("british" in cue or "english" in cue or "uk " in cue) else 0,
                # Deterministic tie-break per character ID for spread
                hashlib.sha256(f"{cid}|{v}".encode()).digest()[0] / 255.0,
            ),
        )
        used.add(best_voice)
        member.voice_id = best_voice
        assigned[cid] = best_voice
    return assigned

_SFX_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "crack_zap",
        (
            "CRACK",
            "ZAP",
            "ZZT",
            "BZZT",
            "SNAP",
            "SPARK",
            "FIZZ",
            "ZING",
            "SHATTER",
            "TZZT",
            "ELECTR",
            "ARC",
            "POP",
        ),
    ),
    (
        "whoosh",
        (
            "WHOOSH",
            "SWOOSH",
            "SWISH",
            "ZIP",
            "ZOOM",
            "WHIR",
            "DASH",
            "SLICE",
            "SLASH",
            "FLAP",
            "GUST",
            "VROOM",
            "FWOOSH",
            "ZOOM",
        ),
    ),
    (
        "chime",
        (
            "CHIME",
            "DING",
            "RING",
            "PING",
            "BELL",
            "TWINKLE",
            "GLINT",
            "TONE",
            "TINKLE",
        ),
    ),
    (
        "creak_ambience",
        (
            "CREAK",
            "GROAN",
            "DRIP",
            "TICK",
            "TOCK",
            "HUM",
            "BUZZ",
            "RATTLE",
            "RUSTLE",
            "SCRATCH",
            "STEP",
            "SIGH",
            "SHIVER",
            "CLINK",
        ),
    ),
    (
        "impact",
        (
            "THUD",
            "BAM",
            "BOOM",
            "CRASH",
            "SLAM",
            "SMASH",
            "POW",
            "WHAM",
            "BANG",
            "THUMP",
            "BASH",
            "CLASH",
            "CRUNCH",
            "KRAK",
            "CLANG",
            "STOMP",
            "PUNCH",
            "KICK",
        ),
    ),
]

_AMBIENT_MOOD_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("cathedral_organ", ("cathedral", "chapel", "stained glass", "organ", "sanctuary", "abbey", "vespers", "rose window", "choir")),
    ("noir_jazz_lounge", ("jazz", "lounge", "speakeasy", "art deco", "cabaret", "woodcut", "smoky club", "velvet", "detective office", "gatsby")),
    ("whimsical_musicbox", ("music box", "musicbox", "claymation", "papercut", "toyshop", "carousel", "automaton", "fairy tale", "fable", "diorama", "clockwork")),
    ("blueprint_telemetry", ("blueprint", "cyanotype", "schematic", "telemetry", "laboratory", "observatory", "radar room", "control room", "mecha bay")),
    ("cyber_rain_alley", ("cyber rain", "neon rain", "rainy alley", "blade runner", "cyberpunk rain", "wet neon")),
    ("space_station", ("space", "orbital", "starship", "airlock", "space station", "cockpit", "hull", "docking", "sci-fi ship")),
    ("subway_train", ("subway", "metro", "train", "platform", "rail", "commuter", "transit", "track")),
    ("tavern_crowd", ("tavern", "cantina", "pub", "market", "crowd", "plaza", "bazaar", "festival", "inn", "diner")),
    ("ocean_waves", ("ocean", "beach", "coast", "shore", "surf", "waves", "cliff", "pier", "lighthouse")),
    ("rain", ("rain", "storm", "drizzle", "downpour", "thunder", "wet", "puddle", "dock")),
    ("neon_city", ("neon", "cyber", "city", "street", "traffic", "arcade", "alley", "downtown", "synth")),
    ("forest_wind", ("forest", "wind", "breeze", "woods", "meadow", "mountain", "jungle", "park", "leaves", "sky")),
    ("action_drone", ("action", "chase", "battle", "combat", "fight", "danger", "warehouse", "boss", "urgent", "alarm", "tension")),
    ("water_canal", ("river", "canal", "harbor", "sea", "lake", "boat", "skiff", "water", "mist", "fog", "brook", "stream")),
    ("ember_fire", ("ember", "fire", "flame", "shrine", "hearth", "crackling", "forge", "torch", "brazier", "campfire", "ash")),
    ("noir_interior", ("noir", "cafe", "coffee", "office", "room", "bar", "hall", "interior", "night", "shadow", "quiet", "library", "studio")),
]

_CANONICAL_AMBIENT_CATEGORIES: frozenset[str] = frozenset(
    {
        "rain",
        "neon_city",
        "forest_wind",
        "water_canal",
        "ember_fire",
        "noir_interior",
        "action_drone",
        "subway_train",
        "space_station",
        "tavern_crowd",
        "cyber_rain_alley",
        "ocean_waves",
        "cathedral_organ",
        "noir_jazz_lounge",
        "whimsical_musicbox",
        "blueprint_telemetry",
    }
)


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


def audio_cache_key(
    model_id: str,
    instruct: str,
    text: str,
    style: str = "speech",
    *,
    speed: float = 1.0,
    exaggeration: float | None = None,
    cfg_weight: float | None = None,
) -> str:
    norm_style = str(style or "speech").strip().lower() or "speech"
    norm_speed = round(max(0.5, min(2.0, float(speed or 1.0))), 2)
    payload = f"{model_id.strip()}|{instruct.strip()}|{text.strip()}|{norm_style}"
    if abs(norm_speed - 1.0) >= 0.005:
        payload = f"{payload}|spd={norm_speed:.2f}"
    if exaggeration is not None and abs(float(exaggeration) - 0.5) >= 0.005:
        payload = f"{payload}|exg={round(max(0.25, min(2.0, float(exaggeration))), 2):.2f}"
    if cfg_weight is not None and abs(float(cfg_weight) - 0.5) >= 0.005:
        payload = f"{payload}|cfg={round(max(0.0, min(1.0, float(cfg_weight))), 2):.2f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _voice_ref_cache_fingerprint(
    ref_audio: str | Path | None,
    ref_text: str = "",
) -> str:
    """Stable content + transcript fingerprint so replacing a ref clip invalidates cached TTS."""
    ref_path = Path(str(ref_audio))
    h = hashlib.sha256()
    h.update(ref_path.name.encode("utf-8"))
    try:
        if ref_path.is_file():
            h.update(ref_path.read_bytes())
    except OSError:
        pass
    clean_rt = str(ref_text or "").strip()
    if clean_rt:
        h.update(b"|rt=")
        h.update(clean_rt.encode("utf-8"))
    return f"{ref_path.name}:{h.hexdigest()[:10]}"


def _qwen3_cache_model_id(
    base_model: str | None,
    ref_audio: str | Path | None = None,
    ref_text: str = "",
) -> tuple[str, str]:
    """Return `(display_model, cache_model_id)` consistent between playback script & synthesis cache."""
    is_clone = bool(ref_audio)
    resolved_model = resolve_qwen3_target_model(
        None,
        base_model,
        is_clone=is_clone,
    )
    clone_tag = f":clone:{_voice_ref_cache_fingerprint(ref_audio, ref_text)}" if is_clone else ""
    return resolved_model, f"{resolved_model}{clone_tag}"


def _tiiny_cache_model_id(
    ref_audio: str | Path | None = None,
    ref_text: str = "",
) -> tuple[str, str]:
    """Return `(display_model, cache_model_id)` for Tiiny VoiceDesign vs Qwen3-TTS Base voice clone."""
    if ref_audio:
        fp = _voice_ref_cache_fingerprint(ref_audio, ref_text)
        return TIINY_TTS_CLONE_MODEL, f"{TIINY_TTS_CLONE_MODEL}:clone:{fp}"
    return TIINY_TTS_VOICEDESIGN_MODEL, TIINY_TTS_VOICEDESIGN_MODEL


def build_page_range_suffix(selected_pages: list[int] | None) -> str:
    """Build a collision-free filename suffix for a selected subset of page numbers."""
    if not isinstance(selected_pages, list) or not selected_pages:
        return ""
    if len(selected_pages) <= 6:
        return f"_p{'-'.join(str(p) for p in selected_pages)}"
    digest = hashlib.sha256(",".join(str(p) for p in selected_pages).encode("utf-8")).hexdigest()[:6]
    return f"_p{'-'.join(str(p) for p in selected_pages[:4])}_n{len(selected_pages)}_{digest}"


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{target_path.stem}_", suffix=".tmp", dir=str(target_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def compute_beat_stereo_pan(
    kind: str,
    panel_bbox: list[float] | tuple[float, ...] | None,
    item_coords: list[float] | tuple[float, ...] | None = None,
    position: str | None = None,
) -> float:
    """Compute horizontal stereo pan in [-0.65, +0.65] from B5 panel + balloon/SFX coordinates or position."""
    if kind in ("caption", "cover_title", "cover_synopsis", "silent_panel"):
        return 0.0
    bx0, bx1 = 0.0, 1.0
    if isinstance(panel_bbox, (list, tuple)) and len(panel_bbox) >= 4:
        try:
            bx0 = max(0.0, min(1.0, float(panel_bbox[0])))
            bx1 = max(bx0, min(1.0, float(panel_bbox[2])))
        except (TypeError, ValueError):
            bx0, bx1 = 0.0, 1.0
    bw = max(0.01, bx1 - bx0)
    cx = (bx0 + bx1) * 0.5
    used_coords = False
    if isinstance(item_coords, (list, tuple)):
        try:
            if len(item_coords) == 4:
                local_cx = (float(item_coords[0]) + float(item_coords[2])) * 0.5
                cx = bx0 + max(0.0, min(1.0, local_cx)) * bw
                used_coords = True
            elif len(item_coords) == 2:
                local_cx = float(item_coords[0])
                cx = bx0 + max(0.0, min(1.0, local_cx)) * bw
                used_coords = True
        except (TypeError, ValueError):
            pass
    if not used_coords and position:
        pos_low = str(position).strip().lower()
        if "left" in pos_low:
            cx = bx0 + 0.22 * bw
        elif "right" in pos_low:
            cx = bx0 + 0.78 * bw
    raw_pan = (cx - 0.5) * 1.35
    return round(max(-0.65, min(0.65, raw_pan)), 3) + 0.0


def _apply_scene_room_reverb(
    mono: np.ndarray,
    sample_rate: int,
    ambient_mood: str = "noir_interior",
    *,
    style: str = "speech",
    reverb_amount: float = 0.18,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize subtle scene-aware stereo early reflections for dialogue & SFX."""
    n = int(mono.size)
    if n == 0 or reverb_amount <= 0.001:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    amt = max(0.0, min(0.6, float(reverb_amount)))
    sr = max(8000, int(sample_rate))
    mood_low = str(ambient_mood or "").strip().lower()
    style_low = str(style or "speech").strip().lower()

    if style_low == "thought":
        # Intimate stereo dream shimmer
        taps_l = [(0.011, 0.24), (0.029, 0.14)]
        taps_r = [(0.017, 0.24), (0.037, 0.14)]
        amt *= 0.9
    elif style_low == "whisper":
        # Close-mic dry presence
        taps_l = [(0.009, 0.14)]
        taps_r = [(0.014, 0.14)]
        amt *= 0.35
    elif any(
        tok in mood_low
        for tok in ("space", "station", "subway", "train", "tunnel", "cathedral", "cavern", "hall", "vault", "crypt")
    ):
        # Spacious metallic/stone chamber reflections
        taps_l = [(0.021, 0.32), (0.053, 0.22), (0.089, 0.14), (0.132, 0.08)]
        taps_r = [(0.029, 0.30), (0.064, 0.20), (0.104, 0.13), (0.148, 0.07)]
        amt *= 1.2
    elif any(
        tok in mood_low
        for tok in ("rain", "alley", "street", "rooftop", "storm", "wind", "ocean", "forest", "city", "battle")
    ):
        # Open exterior architectural slapback
        taps_l = [(0.028, 0.24), (0.062, 0.12)]
        taps_r = [(0.036, 0.22), (0.074, 0.10)]
        amt *= 0.85
    else:
        # Warm small studio / interior room
        taps_l = [(0.013, 0.22), (0.031, 0.12)]
        taps_r = [(0.019, 0.20), (0.041, 0.10)]

    max_delay = max(
        [int(round(d * sr)) for d, _ in (*taps_l, *taps_r)] or [0]
    )
    out_len = n + max_delay
    wet_l = np.zeros(out_len, dtype=np.float64)
    wet_r = np.zeros(out_len, dtype=np.float64)
    for delay_sec, gain in taps_l:
        d_samp = int(round(delay_sec * sr))
        wet_l[d_samp : d_samp + n] += mono * (gain * amt)
    for delay_sec, gain in taps_r:
        d_samp = int(round(delay_sec * sr))
        wet_r[d_samp : d_samp + n] += mono * (gain * amt)

    # Gentle 3-tap moving average low-pass damping on wet reflections so reverb sits behind dry vocal clarity
    if out_len >= 4:
        kernel = np.array([0.22, 0.56, 0.22], dtype=np.float64)
        wet_l = np.convolve(wet_l, kernel, mode="same")
        wet_r = np.convolve(wet_r, kernel, mode="same")
    return wet_l, wet_r


def _encode_pcm16_wav(samples: np.ndarray, sample_rate: int = 24000, nchannels: int = 1) -> bytes:
    arr = np.ascontiguousarray(samples)
    clipped = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(nchannels))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(clipped.tobytes())
    return buf.getvalue()


def _trim_edge_silence_bounds(
    envelope: np.ndarray,
    sample_rate: int,
    *,
    threshold: float = 0.012,
    keep_lead_sec: float = 0.04,
    keep_tail_sec: float = 0.06,
    min_active_sec: float = 0.15,
    min_trim_sec: float = 0.12,
) -> tuple[int, int]:
    """Return `(start, end)` sample indices trimming long dead-air edges safely."""
    n = int(envelope.size)
    if n <= 0:
        return (0, 0)
    active_idx = np.flatnonzero(envelope > threshold)
    if active_idx.size == 0:
        return (0, n)
    first = int(active_idx[0])
    last = int(active_idx[-1])
    sr = max(8000, int(sample_rate))
    active_span = last - first + 1
    if active_span < int(round(min_active_sec * sr)):
        return (0, n)
    start = max(0, first - int(round(keep_lead_sec * sr)))
    end = min(n, last + 1 + int(round(keep_tail_sec * sr)))
    min_trim = int(round(min_trim_sec * sr))
    new_start = start if start >= min_trim else 0
    new_end = end if (n - end) >= min_trim else n
    if new_end <= new_start:
        return (0, n)
    return (new_start, new_end)


def _apply_edge_fades(
    sig: np.ndarray,
    sample_rate: int,
    *,
    fade_in_sec: float = 0.012,
    fade_out_sec: float = 0.018,
) -> np.ndarray:
    """Apply click-free raised-cosine fade-in and fade-out envelopes."""
    if sig.size < 4:
        return sig
    out = sig.copy()
    sr = max(8000, int(sample_rate))
    max_fade = max(1, out.size // 6)
    fi = min(max_fade, max(1, int(round(fade_in_sec * sr))))
    fo = min(max_fade, max(1, int(round(fade_out_sec * sr))))
    if fi > 1:
        t_in = np.linspace(0.0, 1.0, fi, endpoint=False)
        out[:fi] *= 0.5 * (1.0 - np.cos(np.pi * t_in))
    if fo > 1:
        t_out = np.linspace(1.0, 0.0, fo, endpoint=False)
        out[-fo:] *= 0.5 * (1.0 - np.cos(np.pi * t_out))
    return out


def _rms_master(
    sig: np.ndarray,
    *,
    target_rms: float,
    peak_ceiling: float,
    max_gain: float = 6.0,
) -> np.ndarray:
    """Remove DC, normalize active RMS to target, and apply soft-knee peak limiting."""
    if sig.size == 0:
        return sig
    centered = sig - float(np.mean(sig))
    active = centered[np.abs(centered) > 0.01]
    if active.size >= 64:
        rms = float(np.sqrt(np.mean(active * active)))
    else:
        rms = float(np.sqrt(np.mean(centered * centered)))
    if rms <= 1e-7:
        return np.zeros_like(centered)
    gain = min(float(max_gain), float(target_rms) / rms)
    scaled = centered * gain
    ceil = float(peak_ceiling)
    knee = ceil * 0.85
    mag = np.abs(scaled)
    above = mag > knee
    if np.any(above):
        headroom = max(1e-6, ceil - knee)
        compressed = knee + headroom * np.tanh((mag[above] - knee) / headroom)
        scaled = scaled.copy()
        scaled[above] = np.sign(scaled[above]) * compressed
    return scaled


def _highpass_1st_order(sig: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    """Zero-artifact first-order high-pass filter via exact transfer function."""
    n = sig.size
    sr = max(8000, int(sample_rate))
    alpha = float(np.exp(-2.0 * np.pi * float(cutoff_hz) / sr))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    omega = 2.0 * np.pi * freqs / sr
    z_inv = np.exp(-1j * omega)
    gain_norm = (1.0 + alpha) * 0.5
    hp_response = gain_norm * (1.0 - z_inv) / (1.0 - alpha * z_inv)
    return np.fft.irfft(np.fft.rfft(sig) * hp_response, n=n)


def _speech_presence_shelf(sig: np.ndarray, sample_rate: int, boost_db: float = 1.8) -> np.ndarray:
    """Gentle high-shelf presence lift (~2.8 kHz) improving comic dialogue intelligibility."""
    n = sig.size
    if n < 16:
        return sig
    sr = max(8000, int(sample_rate))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    linear_gain = float(10.0 ** (boost_db / 20.0)) - 1.0
    shelf = 1.0 + linear_gain / (1.0 + np.power(2800.0 / np.maximum(freqs, 20.0), 2.0))
    return np.fft.irfft(np.fft.rfft(sig) * shelf, n=n)


def _radio_comms_filter(sig: np.ndarray, sample_rate: int) -> np.ndarray:
    """Band-limit voice (320-3200 Hz) with subtle saturation for radio/comms/helmet cues."""
    n = sig.size
    if n < 16:
        return sig
    sr = max(8000, int(sample_rate))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    hp = np.power(np.maximum(freqs, 1.0) / 320.0, 2.0) / (1.0 + np.power(np.maximum(freqs, 1.0) / 320.0, 2.0))
    lp = 1.0 / np.sqrt(1.0 + np.power(freqs / 3200.0, 6.0))
    band = np.fft.irfft(np.fft.rfft(sig) * (hp * lp), n=n)
    return np.tanh(band * 1.35)


def _process_voice_channel_dsp(
    x: np.ndarray,
    style: str,
    sample_rate: int,
    *,
    radio_fx: bool = False,
) -> np.ndarray:
    if x.size == 0:
        return x
    # DC removal across all styles
    sig = x - float(np.mean(x))
    if not np.any(np.abs(sig) > 1e-7):
        return np.zeros_like(sig)

    if radio_fx:
        filtered = _radio_comms_filter(sig, sample_rate)
        mastered = _rms_master(filtered, target_rms=0.155, peak_ceiling=0.82)
        return _apply_edge_fades(mastered, sample_rate)

    if style == "whisper":
        # Cutoff ~320 Hz attenuates low frequencies while keeping crisp whisper breathiness.
        filtered = _highpass_1st_order(sig, sample_rate, 320.0)
        mastered = _rms_master(filtered, target_rms=0.105, peak_ceiling=0.66)
        return _apply_edge_fades(mastered, sample_rate)

    if style == "shout":
        # Gentle soft saturation drive + presence clarity + punchy RMS master (0.95x ceiling)
        driven = np.tanh(_speech_presence_shelf(sig, sample_rate, boost_db=1.2) * 1.35)
        mastered = _rms_master(driven, target_rms=0.225, peak_ceiling=0.95)
        return _apply_edge_fades(mastered, sample_rate)

    if style == "thought":
        # Light 150 Hz high-pass clears mud without dulling consonants + subtle diffused reflections.
        sr = max(8000, int(sample_rate))
        clean = _highpass_1st_order(sig, sr, 150.0)
        out = clean.copy()
        for delay_sec, gain in ((0.048, 0.16), (0.096, 0.09), (0.148, 0.045)):
            tap = max(1, int(round(delay_sec * sr)))
            if tap < out.size:
                out[tap:] = out[tap:] + gain * clean[:-tap]
        mastered = _rms_master(out, target_rms=0.145, peak_ceiling=0.84)
        return _apply_edge_fades(mastered, sr)

    # Default "speech": gentle clarity shelf + consistent active RMS leveling + soft-knee limiting
    clarified = _speech_presence_shelf(sig, sample_rate, boost_db=1.8)
    mastered = _rms_master(clarified, target_rms=0.175, peak_ceiling=0.90)
    return _apply_edge_fades(mastered, sample_rate)


def apply_voice_style_dsp(
    wav_bytes: bytes,
    style: str = "speech",
    *,
    radio_fx: bool = False,
) -> bytes:
    """Apply lightweight pure-NumPy PCM WAV DSP matching balloon style ('speech', 'whisper', 'shout', 'thought')."""
    if not wav_bytes or len(wav_bytes) < 44:
        return wav_bytes
    norm_style = str(style or "speech").strip().lower()
    if norm_style not in {"speech", "whisper", "shout", "thought"}:
        norm_style = "speech"
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw_frames = wf.readframes(nframes)
    except Exception:
        return wav_bytes

    if sampwidth != 2 or nchannels < 1 or nframes <= 0 or not raw_frames:
        return wav_bytes

    usable_bytes = len(raw_frames) - (len(raw_frames) % 2)
    if usable_bytes <= 0:
        return wav_bytes
    pcm = np.frombuffer(raw_frames[:usable_bytes], dtype="<i2").astype(np.float64) / 32768.0
    if nchannels == 1:
        start, end = _trim_edge_silence_bounds(np.abs(pcm), framerate)
        trimmed = pcm[start:end]
        processed = _process_voice_channel_dsp(trimmed, norm_style, framerate, radio_fx=radio_fx)
    else:
        usable = (pcm.size // nchannels) * nchannels
        reshaped = pcm[:usable].reshape(-1, nchannels)
        envelope = np.max(np.abs(reshaped), axis=1)
        start, end = _trim_edge_silence_bounds(envelope, framerate)
        trimmed = reshaped[start:end, :]
        cols = [
            _process_voice_channel_dsp(trimmed[:, ch], norm_style, framerate, radio_fx=radio_fx)
            for ch in range(nchannels)
        ]
        processed = np.stack(cols, axis=1).reshape(-1)
    return _encode_pcm16_wav(processed, sample_rate=framerate, nchannels=nchannels)


def _categorize_sfx(sfx_text: str) -> str:
    return categorize_sfx_detailed(sfx_text)


def sfx_cache_key(sfx_text: str) -> str:
    clean = normalize_sfx_text(sfx_text) or "SFX"
    digest = hashlib.sha256(f"{SFX_SYNTH_VERSION}|{clean}".encode()).hexdigest()[:12]
    return f"sfx_{digest}"


def synthesize_sfx_stinger_wav(sfx_text: str, sample_rate: int = 24000) -> bytes:
    """Synthesize a deterministic 16-bit PCM WAV procedural foley SFX stinger."""
    return _synth_foley_sfx_wav(sfx_text, sample_rate=sample_rate)


def _try_synthesize_external_sfx(
    sfx_text: str,
    sfx_engine: EngineConfig | None,
) -> tuple[bytes, str] | None:
    """Optionally call an opted-in ElevenLabs or custom HTTP neural SFX sidecar; None on fallback."""
    if sfx_engine is None or not sfx_engine.enabled:
        return None
    import urllib.request

    from panelpress.score_synth import _is_safe_external_audio_url

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
            raise ValueError(f"Redirects are not allowed for external SFX endpoint (HTTP {code})")

    extra = sfx_engine.extra or {}
    custom_ep = str(extra.get("sfx_endpoint") or "").strip().rstrip("/")
    prompt = f"crisp graphic novel comic book sound effect: {normalize_sfx_text(sfx_text).lower()}, dry studio foley"
    max_sfx_bytes = 5 * 1024 * 1024
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        if custom_ep and _is_safe_external_audio_url(custom_ep):
            payload = json.dumps({"prompt": prompt, "text": sfx_text, "duration_sec": 0.9}).encode("utf-8")
            req = urllib.request.Request(
                custom_ep,
                data=payload,
                headers={"Content-Type": "application/json", "Accept": "audio/wav"},
                method="POST",
            )
            with opener.open(req, timeout=12.0) as resp:
                raw = resp.read(max_sfx_bytes + 1)
            if len(raw) <= max_sfx_bytes and len(raw) >= 44 and raw[:4] == b"RIFF":
                with wave.open(io.BytesIO(raw), "rb") as wf:
                    sr = wf.getframerate()
                    nch = wf.getnchannels()
                    nf = wf.getnframes()
                    if (
                        wf.getsampwidth() == 2
                        and nch in (1, 2)
                        and 8000 <= sr <= 96000
                        and 0 < nf <= sr * 30
                    ):
                        return raw, str(extra.get("sfx_model") or "external_neural_sfx")
        if sfx_engine.adapter == "elevenlabs_tts" and bool(extra.get("enable_sfx")):
            key_env = (sfx_engine.api_key_env or "ELEVENLABS_API_KEY").strip()
            api_key = (os.environ.get(key_env) or "").strip()
            if not api_key:
                return None
            url = f"{(sfx_engine.endpoint or 'https://api.elevenlabs.io/v1').rstrip('/')}/sound-generation?output_format=pcm_24000"
            if not _is_safe_external_audio_url(url):
                return None
            payload = json.dumps({"text": prompt, "duration_seconds": 0.9}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"xi-api-key": api_key, "Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=15.0) as resp:
                pcm_raw = resp.read(max_sfx_bytes + 1)
            if len(pcm_raw) <= max_sfx_bytes and len(pcm_raw) >= 480:
                usable = pcm_raw[: len(pcm_raw) - (len(pcm_raw) % 2)]
                arr = np.frombuffer(usable, dtype="<i2").astype(np.float64) / 32768.0
                return _encode_pcm16_wav(arr, sample_rate=24000, nchannels=1), "elevenlabs_sfx"
    except Exception:
        return None
    return None


def list_ambient_categories() -> list[str]:
    """Return all 16 supported loopable ambient bed categories."""
    return list(_CANONICAL_AMBIENT_CATEGORIES)


def get_audio_catalog(config_manager: Any = None) -> dict[str, Any]:
    """Return the complete PanelPress sound-design catalog (foley SFX, ambient beds, musical scores)."""
    return {
        "sfx_categories": list_sfx_categories(),
        "ambient_beds": list_ambient_categories(),
        "music_themes": list_music_themes(),
        "lyria_available": is_lyria_configured(config_manager),
        "lyria_models": list(LYRIA_CATALOG_MODELS),
    }


def _categorize_ambient_mood(mood: str) -> str:
    low = str(mood or "").strip().lower()
    if low in _CANONICAL_AMBIENT_CATEGORIES:
        return low
    for category, tokens in _AMBIENT_MOOD_RULES:
        if any(tok in low for tok in tokens):
            return category
    return "noir_interior"


def ambient_cache_key(mood: str) -> str:
    category = _categorize_ambient_mood(mood)
    digest = hashlib.sha256(category.encode("utf-8")).hexdigest()[:12]
    return f"amb_{digest}"


def synthesize_ambient_bed_wav(
    mood: str,
    duration_sec: float = 4.0,
    sample_rate: int = 24000,
) -> bytes:
    """Synthesize a deterministic, seamlessly loopable low-level atmospheric WAV bed."""
    import math

    sr = max(8000, min(96000, int(sample_rate)))
    raw_dur = float(duration_sec) if math.isfinite(float(duration_sec)) else 4.0
    dur = max(0.5, min(30.0, raw_dur))
    n = int(round(sr * dur))
    category = _categorize_ambient_mood(mood)
    seed_bytes = hashlib.sha256(category.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    t = np.linspace(0.0, dur, n, endpoint=False)

    # Generate periodic noise via rfft -> spectral shaping -> irfft so loop boundary is 100% seamless
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    white_spec = np.fft.rfft(rng.normal(0.0, 1.0, size=n))

    if category == "rain":
        weights = np.where((freqs >= 250.0) & (freqs <= 5500.0), 1.0 / np.sqrt(np.maximum(freqs, 100.0)), 0.05)
        weights[0] = 0.0
        rain_bed = np.fft.irfft(white_spec * weights, n=n)
        rumble = np.sin(2.0 * np.pi * (round(80.0 * dur) / dur) * t) * 0.12
        sig = rain_bed * 0.9 + rumble
    elif category == "neon_city":
        weights = np.where((freqs >= 90.0) & (freqs <= 1600.0), 1.0 / np.maximum(freqs, 80.0), 0.02)
        weights[0] = 0.0
        air = np.fft.irfft(white_spec * weights, n=n)
        f1 = round(60.0 * dur) / dur
        f2 = round(120.0 * dur) / dur
        f_pad = round(220.0 * dur) / dur
        f_pad2 = round(330.0 * dur) / dur
        lfo = 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        hum = 0.35 * np.sin(2.0 * np.pi * f1 * t) + 0.22 * np.sin(2.0 * np.pi * f2 * t)
        pad = (0.28 * np.sin(2.0 * np.pi * f_pad * t) + 0.18 * np.sin(2.0 * np.pi * f_pad2 * t)) * lfo
        sig = air * 1.2 + hum + pad
    elif category == "forest_wind":
        weights = np.exp(-0.5 * ((freqs - 420.0) / 260.0) ** 2)
        weights[0] = 0.0
        breeze = np.fft.irfft(white_spec * weights, n=n)
        swell = 0.55 + 0.45 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        sig = breeze * swell
    elif category == "action_drone":
        weights = np.where((freqs >= 60.0) & (freqs <= 700.0), 1.0 / np.sqrt(np.maximum(freqs, 60.0)), 0.02)
        weights[0] = 0.0
        grit = np.fft.irfft(white_spec * weights, n=n)
        f_sub = round(55.0 * dur) / dur
        f_harm = round(110.0 * dur) / dur
        pulse = 0.60 + 0.40 * np.sin(2.0 * np.pi * (round(2.0 * dur) / dur) * t)
        drone = (0.55 * np.sin(2.0 * np.pi * f_sub * t) + 0.30 * np.sin(2.0 * np.pi * f_harm * t)) * pulse
        sig = drone + grit * 0.45
    elif category == "water_canal":
        weights = np.where((freqs >= 110.0) & (freqs <= 1400.0), 1.0 / np.sqrt(np.maximum(freqs, 110.0)), 0.025)
        weights[0] = 0.0
        water_flow = np.fft.irfft(white_spec * weights, n=n)
        swell = 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        f_sub = round(68.0 * dur) / dur
        ripple = 0.14 * np.sin(2.0 * np.pi * f_sub * t)
        sig = water_flow * swell + ripple
    elif category == "ember_fire":
        low_weights = np.where((freqs >= 70.0) & (freqs <= 650.0), 1.0 / np.maximum(freqs, 70.0), 0.015)
        low_weights[0] = 0.0
        hearth = np.fft.irfft(white_spec * low_weights, n=n)
        spark_weights = np.where((freqs >= 1600.0) & (freqs <= 4800.0), 1.0 / np.sqrt(np.maximum(freqs, 800.0)), 0.0)
        spark_weights[0] = 0.0
        crackle_src = np.fft.irfft(np.fft.rfft(rng.normal(0.0, 1.0, size=n)) * spark_weights, n=n)
        burst_env = np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (round(3.0 * dur) / dur) * t), 8.0)
        f_warm = round(92.0 * dur) / dur
        sig = hearth * 1.15 + crackle_src * burst_env * 0.55 + 0.12 * np.sin(2.0 * np.pi * f_warm * t)
    elif category == "subway_train":
        # Rhythmic periodic rail clatter + deep tunnel air drone
        w_rumble = np.where((freqs >= 45.0) & (freqs <= 520.0), 1.0 / np.maximum(freqs, 45.0), 0.01)
        w_rumble[0] = 0.0
        tunnel = np.fft.irfft(white_spec * w_rumble, n=n)
        cadence = np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (round(1.5 * dur) / dur) * t), 6.0)
        cadence += 0.7 * np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (round(1.5 * dur) / dur) * t - 0.55), 10.0)
        f_hum = round(58.0 * dur) / dur
        f_whine = round(310.0 * dur) / dur
        sig = tunnel * 1.15 + tunnel * cadence * 0.6 + 0.24 * np.sin(2.0 * np.pi * f_hum * t) + 0.06 * np.sin(2.0 * np.pi * f_whine * t)
    elif category == "space_station":
        # Filtered cabin life-support air + shimmering harmonic hull resonance
        w_air = np.exp(-0.5 * ((freqs - 280.0) / 170.0) ** 2)
        w_air[0] = 0.0
        air = np.fft.irfft(white_spec * w_air, n=n)
        f1 = round(64.0 * dur) / dur
        f2 = round(128.0 * dur) / dur
        f3 = round(192.0 * dur) / dur
        lfo = 0.7 + 0.3 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        hull = (0.34 * np.sin(2.0 * np.pi * f1 * t) + 0.16 * np.sin(2.0 * np.pi * f2 * t) + 0.09 * np.sin(2.0 * np.pi * f3 * t)) * lfo
        sig = air * 0.95 + hull
    elif category == "tavern_crowd":
        # Warm formant-band vocal murmur with gentle periodic conversational ebb
        w_murmur = (
            np.exp(-0.5 * ((freqs - 340.0) / 160.0) ** 2)
            + 0.6 * np.exp(-0.5 * ((freqs - 760.0) / 220.0) ** 2)
            + 0.25 * np.exp(-0.5 * ((freqs - 1500.0) / 350.0) ** 2)
        )
        w_murmur[0] = 0.0
        murmur = np.fft.irfft(white_spec * w_murmur, n=n)
        ebb = 0.72 + 0.28 * np.sin(2.0 * np.pi * (round(1.0 * dur) / dur) * t)
        sig = murmur * ebb * 1.15
    elif category == "cyber_rain_alley":
        # Crisp urban rain + low synth pad + neon transformer hum
        w_rain = np.where((freqs >= 450.0) & (freqs <= 6200.0), 1.0 / np.sqrt(np.maximum(freqs, 220.0)), 0.03)
        w_rain[0] = 0.0
        rain_layer = np.fft.irfft(white_spec * w_rain, n=n)
        f_neon = round(120.0 * dur) / dur
        f_pad = round(165.0 * dur) / dur
        lfo = 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        synth = 0.18 * np.sin(2.0 * np.pi * f_neon * t) + 0.14 * np.sin(2.0 * np.pi * f_pad * t) * lfo
        sig = rain_layer * 0.95 + synth
    elif category == "ocean_waves":
        # Rolling surf noise swelling periodically across the loop
        w_surf = np.where((freqs >= 90.0) & (freqs <= 3200.0), 1.0 / np.sqrt(np.maximum(freqs, 90.0)), 0.02)
        w_surf[0] = 0.0
        surf = np.fft.irfft(white_spec * w_surf, n=n)
        swell = 0.35 + 0.65 * np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (round(1.0 * dur) / dur) * t), 2.2)
        sig = surf * swell * 1.1
    elif category == "cathedral_organ":
        # Deep cathedral pipe-organ open fifths + reverberant stone hall air
        w_air = np.where((freqs >= 120.0) & (freqs <= 1200.0), 1.0 / np.maximum(freqs, 120.0), 0.01)
        w_air[0] = 0.0
        stone_air = np.fft.irfft(white_spec * w_air, n=n)
        f_root = round(73.42 * dur) / dur   # D2
        f_fifth = round(110.00 * dur) / dur # A2
        f_oct = round(146.83 * dur) / dur   # D3
        f_maj = round(220.00 * dur) / dur   # A3
        breath = 0.72 + 0.28 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        organ = (
            0.38 * np.sin(2.0 * np.pi * f_root * t)
            + 0.26 * np.sin(2.0 * np.pi * f_fifth * t)
            + 0.20 * np.sin(2.0 * np.pi * f_oct * t)
            + 0.11 * np.sin(2.0 * np.pi * f_maj * t)
        ) * breath
        sig = organ + stone_air * 0.45
    elif category == "noir_jazz_lounge":
        # Warm muted upright bass pedal walk + brushed ride shimmer + cozy lounge air
        w_brush = np.where((freqs >= 1800.0) & (freqs <= 6400.0), 1.0 / np.sqrt(np.maximum(freqs, 900.0)), 0.0)
        w_brush[0] = 0.0
        brush = np.fft.irfft(white_spec * w_brush, n=n)
        swing = 0.25 + 0.75 * np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (round(2.0 * dur) / dur) * t), 4.0)
        f_b1 = round(65.41 * dur) / dur  # C2
        f_b2 = round(98.00 * dur) / dur  # G2
        f_ch = round(196.00 * dur) / dur # G3
        bass = (
            0.42 * np.sin(2.0 * np.pi * f_b1 * t)
            + 0.22 * np.sin(2.0 * np.pi * f_b2 * t) * (0.55 + 0.45 * np.cos(2.0 * np.pi * (1.0 / dur) * t))
            + 0.10 * np.sin(2.0 * np.pi * f_ch * t)
        )
        sig = bass + brush * swing * 0.18
    elif category == "whimsical_musicbox":
        # Gentle periodic music-box pentatonic celesta notes over warm tabletop room tone
        w_room = np.where((freqs >= 90.0) & (freqs <= 900.0), 1.0 / np.maximum(freqs, 90.0), 0.01)
        w_room[0] = 0.0
        room = np.fft.irfft(white_spec * w_room, n=n)
        melody = (523.25, 659.25, 783.99, 1046.50, 783.99, 659.25, 587.33, 659.25)
        chimes = np.zeros(n, dtype=np.float64)
        step_sec = dur / float(len(melody))
        for idx, freq in enumerate(melody):
            onset = int(round(idx * step_sec * sr))
            span = int(round(step_sec * 1.4 * sr))
            if span <= 8:
                continue
            tt = np.arange(span, dtype=np.float64) / float(sr)
            note = (0.34 * np.sin(2.0 * np.pi * freq * tt) + 0.12 * np.sin(2.0 * np.pi * (freq * 2.0) * tt)) * np.exp(-tt * 6.5)
            # Wrap decaying tail cyclically around loop boundary for seamless looping
            indices = (onset + np.arange(span, dtype=np.int64)) % n
            np.add.at(chimes, indices, note)
        sig = chimes + room * 0.55
    elif category == "blueprint_telemetry":
        # Precision drafting-lab hum + soft periodic radar/oscilloscope harmonic telemetry pulses
        w_hum = np.exp(-0.5 * ((freqs - 240.0) / 140.0) ** 2)
        w_hum[0] = 0.0
        lab_air = np.fft.irfft(white_spec * w_hum, n=n)
        f_base = round(110.0 * dur) / dur
        f_ping = round(880.0 * dur) / dur
        f_ping2 = round(1320.0 * dur) / dur
        pulse1 = np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (round(1.0 * dur) / dur) * t), 16.0)
        pulse2 = np.power(0.5 + 0.5 * np.sin(2.0 * np.pi * (round(1.0 * dur) / dur) * t - 1.8), 20.0)
        sig = (
            lab_air * 0.75
            + 0.18 * np.sin(2.0 * np.pi * f_base * t)
            + 0.16 * np.sin(2.0 * np.pi * f_ping * t) * pulse1
            + 0.10 * np.sin(2.0 * np.pi * f_ping2 * t) * pulse2
        )
    else:  # noir_interior
        weights = np.where((freqs >= 70.0) & (freqs <= 900.0), 1.0 / np.maximum(freqs, 70.0), 0.015)
        weights[0] = 0.0
        room_air = np.fft.irfft(white_spec * weights, n=n)
        f_room = round(85.0 * dur) / dur
        sig = room_air * 1.1 + 0.25 * np.sin(2.0 * np.pi * f_room * t)

    sig = sig - float(np.mean(sig))
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = sig * (0.16 / peak)
    return _encode_pcm16_wav(sig, sample_rate=sr, nchannels=1)


def ensure_ambient_bed_wav(
    project_slug: str,
    project_dir: Path,
    mood: str,
    *,
    duration_sec: float = 4.0,
) -> dict[str, Any]:
    """Ensure a loopable per-location ambient bed WAV exists in project_dir/audio/ and return metadata."""
    category = _categorize_ambient_mood(mood)
    key = ambient_cache_key(category)
    audio_dir = project_dir / "audio"
    target_path = audio_dir / f"{key}.wav"
    existed = target_path.is_file() and target_path.stat().st_size >= 44
    if not existed:
        wav_bytes = synthesize_ambient_bed_wav(category, duration_sec=duration_sec)
        _atomic_write_bytes(target_path, wav_bytes)
    dur = wav_duration_sec(target_path) or float(duration_sec)
    return {
        "cache_key": key,
        "category": category,
        "audio_url": f"/api/projects/{project_slug}/files/audio/{key}.wav",
        "duration_sec": dur,
        "cached": existed,
    }


def ensure_sfx_stinger_wav(
    project_slug: str,
    project_dir: Path,
    sfx_text: str,
    *,
    cache_key: str | None = None,
    force: bool = False,
    sfx_engine: EngineConfig | None = None,
) -> dict[str, Any]:
    """Ensure a deterministic physical-modeling (or optional neural) SFX stinger WAV exists."""
    clean = normalize_sfx_text(sfx_text) or "THUD"
    key = cache_key or sfx_cache_key(clean)
    audio_dir = project_dir / "audio"
    target_path = audio_dir / f"{key}.wav"
    existed = target_path.is_file() and target_path.stat().st_size >= 44
    used_model = "procedural_sfx_v2"
    if force or not existed:
        ext = _try_synthesize_external_sfx(clean, sfx_engine)
        if ext is not None:
            wav_bytes, used_model = ext
        else:
            wav_bytes = synthesize_sfx_stinger_wav(clean)
        _atomic_write_bytes(target_path, wav_bytes)
    dur = wav_duration_sec(target_path) or 0.55
    return {
        "ok": True,
        "cache_key": key,
        "audio_url": f"/api/projects/{project_slug}/files/audio/{key}.wav",
        "duration_sec": dur,
        "cached": (existed and not force),
        "engine_id": sfx_engine.id if (sfx_engine is not None and used_model != "procedural_sfx_v2") else None,
        "model": used_model,
        "category": categorize_sfx_detailed(clean),
        "fallback_mode": None,
    }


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


_ACTING_REALISM_DIRECTIVE = (
    "Perform naturally like a prestige animated drama voice actor: organic breath cadence, "
    "varied pitch contour, genuine emotional subtext, slight conversational micro-pauses — "
    "never robotic, never monotone, never announcer-like"
)


def _line_acting_cues(text: str, style: str = "speech") -> str:
    """Derive micro-acting cues from line punctuation and length so delivery feels alive."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cues: list[str] = []
    if "--" in raw or "\u2014" in raw:
        cues.append("beat-pause on the dash as if thinking or interrupting mid-thought")
    if raw.endswith("?"):
        cues.append("genuine upward questioning inflection with subtle tension")
    elif raw.endswith("!") and style != "shout":
        cues.append("sharp urgent emphasis without cartoonish over-yelling")
    elif "..." in raw or "\u2026" in raw:
        cues.append("slight trailing hesitation before finishing the thought")
    word_count = len(re.findall(r"[A-Za-z0-9']+", raw))
    if 1 <= word_count <= 4 and style == "speech":
        cues.append("understated clipped delivery with crisp emotional weight")
    return "; ".join(cues)


def build_expressive_tts_instructions(
    instruct: str,
    *,
    text: str = "",
    style: str = "speech",
) -> str:
    """Enrich an outgoing native expressive-TTS prompt (`gpt-4o-mini-tts`) with line cues & acting realism."""
    base = str(instruct or "").strip()
    parts = [base.rstrip(".")] if base else []
    cue = _line_acting_cues(text, style=str(style or "speech").strip().lower())
    if cue and cue.lower() not in " ".join(parts).lower():
        parts.append(cue)
    if "never robotic" not in " ".join(parts).lower():
        parts.append(_ACTING_REALISM_DIRECTIVE)
    return "; ".join(p for p in parts if p) + "."


def derive_default_voice_instruct(
    speaker: str,
    cast_member: CastMember | None = None,
    *,
    style: str = "speech",
    render_mode: str = "color",
    narrator_voice_description: str = "",
    line_text: str = "",
) -> str:
    """Build a vivid, acting-directed voice prompt from cast voice fingerprints & beat context."""
    spk = str(speaker or "").strip()
    low_spk = spk.lower()
    norm_style = str(style or "speech").strip().lower()
    hint = _STYLE_DELIVERY_HINT.get(norm_style, "")
    line_cue = _line_acting_cues(line_text, style=norm_style)

    if low_spk in {"narrator", "caption", "cover", "title", ""}:
        base = (narrator_voice_description or "").strip() or (
            DEFAULT_BW_MANGA_NARRATOR_INSTRUCT
            if render_mode == "bw_manga"
            else DEFAULT_NARRATOR_VOICE_INSTRUCT
        )
        return f"{base}; {hint}." if hint else base

    persona_extras: list[str] = []
    if cast_member is not None:
        if (cast_member.cadence or "").strip():
            persona_extras.append(f"cadence: {cast_member.cadence.strip()}")
        if (cast_member.speech_style or "").strip():
            persona_extras.append(f"delivery style: {cast_member.speech_style.strip()}")
        if (cast_member.personality or "").strip():
            persona_extras.append(f"inner temperament: {cast_member.personality.strip()[:140]}")
        if (cast_member.subtext_avoidance or "").strip():
            persona_extras.append(
                f"emotional subtext guarded beneath the words: {cast_member.subtext_avoidance.strip()[:120]}"
            )

    def _assemble(base_str: str, extras: list[str]) -> str:
        clean_base = base_str.strip()
        if not extras and not hint:
            return clean_base
        parts = [clean_base.rstrip(".")]
        for ex in extras:
            clean_ex = str(ex or "").strip().rstrip(".")
            if clean_ex and clean_ex.lower() not in parts[0].lower():
                parts.append(clean_ex)
        if hint and hint.lower() not in " ".join(parts).lower():
            parts.append(hint)
        if extras and line_cue:
            parts.append(line_cue)
        if extras and "never robotic" not in " ".join(parts).lower():
            parts.append(_ACTING_REALISM_DIRECTIVE)
        return "; ".join(p for p in parts if p) + "."

    if cast_member is not None and (cast_member.voice_description or "").strip():
        return _assemble(cast_member.voice_description, persona_extras)

    if cast_member is not None:
        traits = " ".join(
            part
            for part in (
                cast_member.canonical_hair_lock,
                cast_member.sheet_notes,
                cast_member.default_wardrobe,
                cast_member.archetype,
            )
            if part
        ).lower()
        cues: list[str] = []
        if any(w in traits for w in ("goblin", "gnome", "imp", "gremlin")):
            cues.append("spirited, expressive, nimble character voice")
        elif any(w in traits for w in ("robot", "android", "cyborg", "visor", "chrome")):
            cues.append("dry, understated, quietly intelligent synthetic voice with subtle human irony")
        elif any(w in traits for w in ("owl", "mob boss", "don ", "commander", "captain", "professor", "archon")):
            cues.append("commanding, velvet-edged baritone with controlled menace and natural warmth")
        elif any(w in traits for w in ("woman", "girl", "heroine", "gown", "princess", "queen", "she ")):
            cues.append("expressive, grounded young-adult female voice with lived-in grit")
        elif any(w in traits for w in ("detective", "noir", "trenchcoat", "gruff", "scar")):
            cues.append("weathered, sharp noir voice with dry wit")
        else:
            cues.append(f"distinctive, emotionally alive character voice suited to {cast_member.name}")
        return _assemble(", ".join(cues), persona_extras)

    return _assemble(f"Expressive dramatic dialogue voice for {spk or 'Character'}", [])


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

    ordered_base: list[dict[str, Any]] = []
    bands.sort(key=lambda b: min(item["bbox"][1] for item in b))
    for band in bands:
        band.sort(key=lambda item: -((item["bbox"][0] + item["bbox"][2]) * 0.5))
        ordered_base.extend(band)

    if not inset_slots or not ordered_base:
        ordered_base.extend(sorted(inset_slots, key=lambda item: (item["bbox"][1], -item["bbox"][0])))
        return ordered_base

    attached: dict[str, list[dict[str, Any]]] = {str(s["slot_id"]): [] for s in ordered_base}
    for ins in inset_slots:
        ix0, iy0, ix1, iy1 = ins["bbox"]
        icy = (iy0 + iy1) * 0.5
        best_parent = ordered_base[0]
        best_key: tuple[int, int] | None = None
        for base in ordered_base:
            bx0, by0, bx1, by1 = base["bbox"]
            inter = max(0, min(ix1, bx1) - max(ix0, bx0)) * max(0, min(iy1, by1) - max(iy0, by0))
            bcy = (by0 + by1) * 0.5
            key = (inter, -int(abs(icy - bcy)))
            if best_key is None or key > best_key:
                best_key = key
                best_parent = base
        attached[str(best_parent["slot_id"])].append(ins)

    ordered: list[dict[str, Any]] = []
    for base in ordered_base:
        ordered.append(base)
        children = attached.get(str(base["slot_id"]), [])
        if children:
            children.sort(key=lambda item: (item["bbox"][1], -item["bbox"][0]))
            ordered.extend(children)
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


def _resolve_beat_location_and_mood(
    project: ProjectState,
    page: Page,
    slot: Slot | None = None,
) -> tuple[str | None, str]:
    outline_loc_id: str | None = None
    for scene in project.chapter_outline or []:
        if scene.page_start <= page.page_number <= scene.page_end and scene.location_id:
            outline_loc_id = scene.location_id
            break
    loc_id = (
        (slot.location_id if slot and slot.location_id else None)
        or outline_loc_id
        or project.continuity.active_location_id
        or None
    )
    loc = project.locations.get(loc_id) if loc_id else None
    if loc is not None:
        raw_mood = (
            (loc.ambient_mood or "").strip()
            or (loc.lighting_mood or "").strip()
            or (loc.visual_description or "").strip()[:120]
            or loc.name.strip()
        )
    else:
        raw_mood = (project.continuity.weather or "").strip() or (
            "noir_interior" if project.render_mode == "bw_manga" else "noir_interior"
        )
    if not raw_mood:
        raw_mood = "noir_interior"
    return loc_id, raw_mood


def resolve_music_score_engine(config_manager: ConfigManager | None) -> EngineConfig | None:
    """Return the first enabled engine advertising an opted-in external `extra.music_endpoint`."""
    if config_manager is None:
        return None
    try:
        engines = list(config_manager.load().engines)
    except Exception:
        return None
    for eng in engines:
        if not getattr(eng, "enabled", False):
            continue
        extra = getattr(eng, "extra", None) or {}
        ep = str(extra.get("music_endpoint") or "").strip()
        if ep.startswith(("http://", "https://")):
            return eng
    return None


def build_playback_script(
    project: ProjectState,
    project_dir: Path,
    *,
    voice_mode: Literal["cast", "single"] = "cast",
    single_voice_instruct: str = "",
    include_sfx: bool = True,
    start_page: int = 1,
    tts_model_id: str | None = None,
    config_manager: ConfigManager | None = None,
    engine_registry: EngineRegistry | None = None,
    requested_engine_id: str | None = None,
    music_theme: str | None = None,
    dynamic_page_scores: bool = True,
    readonly: bool = False,
) -> dict[str, Any]:
    """Compile ordered audio/camera beats across the issue (covers + panels + captions/balloons/SFX)."""
    beats: list[dict[str, Any]] = []
    audio_dir = project_dir / "audio"
    if not readonly:
        audio_dir.mkdir(parents=True, exist_ok=True)
    rdir: Literal["ltr", "rtl"] = project.reading_direction
    eff_requested_engine_id = requested_engine_id or getattr(project, "default_tts_engine_id", None)
    tier, active_tts_eng, active_tts_adapter, _, _ = _resolve_tts_routing(
        config_manager,
        engine_registry,
        requested_engine_id=eff_requested_engine_id,
    )
    use_kokoro_keys = (
        (tts_model_id == KOKORO_DEFAULT_MODEL or (tts_model_id or "").startswith(f"{KOKORO_DEFAULT_MODEL}:"))
        if tts_model_id is not None
        else (tier == "kokoro_tts")
    )
    if tts_model_id is not None:
        resolved_tts_model = tts_model_id
    elif use_kokoro_keys:
        resolved_tts_model = KOKORO_DEFAULT_MODEL
    elif tier == "openai_tts":
        resolved_tts_model = (
            active_tts_eng.default_model
            if active_tts_eng and active_tts_eng.default_model
            else OPENAI_TTS_DEFAULT_MODEL
        )
    elif tier == "elevenlabs_tts":
        resolved_tts_model = (
            active_tts_eng.default_model
            if active_tts_eng and active_tts_eng.default_model
            else ELEVENLABS_TTS_DEFAULT_MODEL
        )
    elif tier == "gemini_tts":
        resolved_tts_model = (
            active_tts_eng.default_model
            if active_tts_eng and active_tts_eng.default_model
            else GEMINI_TTS_DEFAULT_MODEL
        )
    elif tier == "qwen3_tts":
        resolved_tts_model = (
            active_tts_eng.default_model
            if active_tts_eng and active_tts_eng.default_model
            else QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL
        )
    else:
        resolved_tts_model = TIINY_TTS_VOICEDESIGN_MODEL
    narrator_base = (single_voice_instruct or "").strip() or (
        (project.narrator_voice_description or "").strip()
        or (
            DEFAULT_BW_MANGA_NARRATOR_INSTRUCT
            if project.render_mode == "bw_manga"
            else DEFAULT_NARRATOR_VOICE_INSTRUCT
        )
    )
    ambient_beds: dict[str, dict[str, Any]] = {}
    music_beds: dict[str, dict[str, Any]] = {}
    default_music_theme = infer_music_theme(
        style_preset=getattr(project, "style_preset", None),
        ambient_mood=getattr(getattr(project, "continuity", None), "weather", None),
        render_mode=project.render_mode,
        text_hint=f"{project.title} {project.synopsis or ''}",
        explicit_theme=music_theme or getattr(project, "default_music_theme", None),
    )

    def _get_ambient_meta(loc_id: str | None, raw_mood: str) -> dict[str, Any]:
        map_key = loc_id or f"mood:{_categorize_ambient_mood(raw_mood)}"
        if map_key not in ambient_beds:
            if readonly:
                cat = _categorize_ambient_mood(raw_mood)
                key = ambient_cache_key(cat)
                wav_p = audio_dir / f"{key}.wav"
                exists = wav_p.is_file() and wav_p.stat().st_size >= 44
                ambient_beds[map_key] = {
                    "location_id": loc_id,
                    "ambient_mood": raw_mood,
                    "category": cat,
                    "cache_key": key,
                    "audio_url": f"/api/projects/{project.slug}/files/audio/{key}.wav" if exists else None,
                    "duration_sec": wav_duration_sec(wav_p) if exists else 0.0,
                    "cached": exists,
                }
            else:
                bed = ensure_ambient_bed_wav(project.slug, project_dir, raw_mood)
                ambient_beds[map_key] = {
                    "location_id": loc_id,
                    "ambient_mood": raw_mood,
                    **bed,
                }
        return ambient_beds[map_key]

    music_score_engine = None if readonly else resolve_music_score_engine(config_manager)

    def _get_music_meta(
        raw_mood: str,
        scene_hint: str = "",
        *,
        resolved_theme: str | None = None,
        page_number: int | None = None,
    ) -> dict[str, Any]:
        eff_theme = resolved_theme or infer_music_theme(
            style_preset=getattr(project, "style_preset", None),
            ambient_mood=raw_mood,
            render_mode=project.render_mode,
            text_hint=f"{project.title} {scene_hint}",
            explicit_theme=music_theme,
        )
        lyria_hit = find_cached_lyria_score(
            project.slug,
            project_dir,
            eff_theme,
            page_number=page_number,
        )
        if lyria_hit is not None:
            return lyria_hit
        if eff_theme not in music_beds:
            if readonly:
                from panelpress.score_synth import music_cache_key as _music_cache_key

                key = _music_cache_key(eff_theme, stereo=True)
                wav_p = audio_dir / f"{key}.wav"
                exists = wav_p.is_file() and wav_p.stat().st_size >= 44
                music_beds[eff_theme] = {
                    "theme": eff_theme,
                    "cache_key": key,
                    "audio_url": f"/api/projects/{project.slug}/files/audio/{key}.wav" if exists else None,
                    "duration_sec": wav_duration_sec(wav_p) if exists else 0.0,
                    "cached": exists,
                    "source": "procedural",
                }
            else:
                score = ensure_music_score_wav(
                    project.slug,
                    project_dir,
                    eff_theme,
                    stereo=True,
                    music_engine=music_score_engine,
                )
                music_beds[eff_theme] = {**score, "source": "procedural"}
        return music_beds[eff_theme]

    pages = sorted(project.pages, key=lambda p: p.page_number)
    interior_page_nums = [
        p.page_number
        for p in pages
        if not bool(KOMA_TEMPLATES.get(resolve_template_id(p.template_id), {}).get("is_cover", False))
    ]
    interior_pos_map = {pn: idx for idx, pn in enumerate(interior_page_nums)}
    total_interior_pages = len(interior_page_nums)

    # Detect whether an unstyled project uses distinct per-location ambient moods across slots
    # (preserving Wave 12 per-location theme switching) vs. a single uniform location mood
    # (where dynamic_page_scores should still progress along the dramatic arc).
    distinct_loc_themes: set[str] = set()
    if not music_theme and not getattr(project, "style_preset", None):
        for pg_scan in pages:
            if getattr(pg_scan, "music_theme", None):
                continue
            for sl_scan in pg_scan.slots.values():
                loc_scan = getattr(sl_scan, "location_id", None)
                if (
                    loc_scan
                    and loc_scan in project.locations
                    and project.locations[loc_scan].ambient_mood
                ):
                    distinct_loc_themes.add(
                        infer_music_theme(
                            style_preset=None,
                            ambient_mood=project.locations[loc_scan].ambient_mood,
                            render_mode=project.render_mode,
                            text_hint=f"{project.title} {pg_scan.scene_header or ''}",
                        )
                    )
    has_multi_loc_moods = len(distinct_loc_themes) >= 2
    effective_base_theme = (
        next(iter(distinct_loc_themes))
        if (len(distinct_loc_themes) == 1 and not music_theme and not getattr(project, "style_preset", None))
        else default_music_theme
    )

    page_music_themes: dict[str, str] = {}
    _action_cue_re = re.compile(
        r"\b(?:climax|showdown|clash|battle|fight|chase|ambush|explosion|shatter|escape|breakout|duel|attack)\b",
        re.IGNORECASE,
    )

    for page in pages:
        if page.page_number < int(start_page):
            continue
        tpl_id = resolve_template_id(page.template_id)
        tpl_meta = KOMA_TEMPLATES.get(tpl_id, {})
        is_cover = bool(tpl_meta.get("is_cover", False))
        cover_role = tpl_meta.get("cover_role")
        page_img_url = _page_image_url(project.slug, page)
        shout_count = sum(
            1
            for sl in page.slots.values()
            for b in (sl.balloons or [])
            if str(getattr(b, "style", "speech") or "").lower() == "shout"
        )
        sfx_count_pg = sum(len(sl.sfx or []) for sl in page.slots.values())
        page_high_action = bool(
            shout_count >= 2
            or sfx_count_pg >= 2
            or bool(_action_cue_re.search(str(page.scene_header or "")))
        )
        page_resolved_theme = resolve_page_music_theme(
            base_theme=effective_base_theme,
            page_music_theme=getattr(page, "music_theme", None),
            explicit_theme=music_theme,
            dynamic_page_scores=bool(dynamic_page_scores),
            is_cover=is_cover,
            cover_role=str(cover_role) if cover_role else None,
            interior_index=interior_pos_map.get(page.page_number, 0),
            total_interior_pages=total_interior_pages,
            high_action=page_high_action,
        )
        page_music_themes[str(page.page_number)] = page_resolved_theme
        page_loc_override_recorded = False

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
            item_position: str | None = None,
            panel_image_url: str | None = None,
            cast_id: str | None = None,
            sfx_text: str | None = None,
            location_id: str | None = None,
            ambient_mood: str = "noir_interior",
            ambient_bed_url: str | None = None,
            beat_music_theme: str | None = None,
            music_bed_url: str | None = None,
            page_number: int = page.page_number,
            tpl_id_val: str = tpl_id,
            is_cover_val: bool = is_cover,
            cover_role_val: str | None = cover_role,
            page_img_val: str | None = page_img_url,
        ) -> None:
            if kind == "sfx":
                sfx_norm = normalize_sfx_text(sfx_text or text)
                if not sfx_norm:
                    return
                display_txt = sanitize_comic_text(text).strip() or (sfx_norm.capitalize() + "!")
                key = sfx_cache_key(sfx_norm)
                wav_path = audio_dir / f"{key}.wav"
                is_cached = wav_path.is_file() and wav_path.stat().st_size >= 44
                dur = wav_duration_sec(wav_path) if is_cached else 0.55
                beats.append(
                    {
                        "beat_id": f"b_{len(beats) + 1:04d}",
                        "kind": "sfx",
                        "page_number": page_number,
                        "template_id": tpl_id_val,
                        "is_cover": is_cover_val,
                        "cover_role": cover_role_val,
                        "slot_id": slot_id,
                        "panel_id": panel_id,
                        "speaker": "",
                        "cast_id": None,
                        "style": "speech",
                        "text": display_txt,
                        "sfx_text": sfx_norm,
                        "voice_instruct": "",
                        "cache_key": key,
                        "cached": is_cached,
                        "audio_url": f"/api/projects/{project.slug}/files/audio/{key}.wav" if is_cached else None,
                        "duration_sec": dur,
                        "location_id": location_id,
                        "ambient_mood": ambient_mood,
                        "ambient_bed_url": ambient_bed_url,
                        "music_theme": beat_music_theme or default_music_theme,
                        "music_bed_url": music_bed_url,
                        "panel_bbox": panel_bbox or [0.0, 0.0, 1.0, 1.0],
                        "item_coords": item_coords,
                        "pan": compute_beat_stereo_pan(
                            "sfx", panel_bbox, item_coords, position=item_position
                        ),
                        "page_image_url": page_img_val,
                        "panel_image_url": panel_image_url,
                    }
                )
                return

            clean_txt = sanitize_comic_text(text).strip()
            if not clean_txt:
                return
            spoken_txt, norm_style, prosody_mult = parse_dialogue_stage_cues(
                clean_txt, explicit_style=style
            )
            member: CastMember | None = None
            if voice_mode == "single":
                instruct = derive_default_voice_instruct(
                    "Narrator",
                    None,
                    style=norm_style,
                    render_mode=project.render_mode,
                    narrator_voice_description=narrator_base,
                    line_text=spoken_txt,
                )
            else:
                member = resolve_speaker_cast_member(project, speaker)
                instruct = derive_default_voice_instruct(
                    speaker,
                    member,
                    style=norm_style,
                    render_mode=project.render_mode,
                    narrator_voice_description=narrator_base,
                    line_text=spoken_txt,
                )

            # Allow per-character TTS engine pinning (e.g., local-chatterbox for expressive leads)
            resolved_beat_eng_id = resolve_beat_tts_engine_id(
                project,
                member,
                voice_mode=voice_mode,
                requested_engine_id=requested_engine_id,
            )
            beat_tier = tier
            beat_eng = active_tts_eng
            beat_adapter = active_tts_adapter
            beat_model = resolved_tts_model
            beat_use_kokoro = use_kokoro_keys
            if (
                resolved_beat_eng_id
                and config_manager is not None
                and engine_registry is not None
                and (active_tts_eng is None or resolved_beat_eng_id != active_tts_eng.id)
            ):
                c_tier, c_eng, c_adapter, _, _ = _resolve_tts_routing(
                    config_manager,
                    engine_registry,
                    requested_engine_id=resolved_beat_eng_id,
                )
                if c_eng is not None and c_adapter is not None:
                    beat_tier = c_tier
                    beat_eng = c_eng
                    beat_adapter = c_adapter
                    beat_use_kokoro = c_tier == "kokoro_tts"
                    if c_tier == "kokoro_tts":
                        beat_model = KOKORO_DEFAULT_MODEL
                    elif c_tier == "openai_tts":
                        beat_model = c_eng.default_model or OPENAI_TTS_DEFAULT_MODEL
                    elif c_tier == "elevenlabs_tts":
                        beat_model = c_eng.default_model or ELEVENLABS_TTS_DEFAULT_MODEL
                    elif c_tier == "gemini_tts":
                        beat_model = c_eng.default_model or GEMINI_TTS_DEFAULT_MODEL
                    elif c_tier == "qwen3_tts":
                        beat_model = c_eng.default_model or QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL
                    else:
                        beat_model = TIINY_TTS_VOICEDESIGN_MODEL

            if beat_use_kokoro:
                voice_id: str | None = (
                    member.voice_id.strip()
                    if (member is not None and member.voice_id and member.voice_id.strip())
                    else _resolve_kokoro_voice(beat_adapter, instruct, speaker=speaker)
                )
                cache_model = (
                    tts_model_id
                    if (tts_model_id and ":" in tts_model_id and beat_eng == active_tts_eng)
                    else f"{KOKORO_DEFAULT_MODEL}:{voice_id}"
                )
            elif beat_tier == "openai_tts":
                probed_vs = _get_engine_probed_voices(beat_eng, engine_registry)
                voice_id = (
                    member.voice_id.strip()
                    if (member is not None and member.voice_id and member.voice_id.strip())
                    else select_openai_compat_voice(
                        beat_eng,
                        instruct,
                        speaker=speaker,
                        model=beat_model,
                        available_voices=probed_vs or None,
                    )
                )
                cache_model = f"{beat_model}:{voice_id}"
            elif beat_tier == "elevenlabs_tts":
                voice_id = (
                    member.voice_id.strip()
                    if (member is not None and member.voice_id and member.voice_id.strip())
                    else select_elevenlabs_voice(instruct, speaker=speaker)
                )
                cache_model = f"{beat_model}:{voice_id}"
            elif beat_tier == "gemini_tts":
                voice_id = (
                    member.voice_id.strip()
                    if (member is not None and member.voice_id and member.voice_id.strip())
                    else select_gemini_voice(instruct, speaker=speaker)
                )
                cache_model = f"{beat_model}:{voice_id}"
            elif beat_tier == "qwen3_tts":
                voice_id = None
                safe_ref = (
                    resolve_safe_repo_path(member.voice_ref_audio_path, project_dir)
                    if (member is not None and member.voice_ref_audio_path)
                    else None
                )
                _, cache_model = _qwen3_cache_model_id(
                    beat_model, safe_ref, ref_text=member.voice_ref_text if member else ""
                )
            else:
                voice_id = None
                safe_ref = (
                    resolve_safe_repo_path(member.voice_ref_audio_path, project_dir)
                    if (member is not None and member.voice_ref_audio_path)
                    else None
                )
                _, cache_model = _tiiny_cache_model_id(
                    safe_ref, ref_text=member.voice_ref_text if member else ""
                )
            raw_speed = float(member.voice_speed if member is not None else 1.0) * float(prosody_mult)
            char_exg = float(member.voice_exaggeration) if member is not None else 0.5
            char_cfg = float(member.voice_cfg_weight) if member is not None else 0.5
            key = audio_cache_key(
                cache_model,
                instruct,
                normalize_tts_all_caps(spoken_txt),
                style=norm_style,
                speed=raw_speed,
                exaggeration=char_exg,
                cfg_weight=char_cfg,
            )
            wav_path = audio_dir / f"{key}.wav"
            is_cached = wav_path.is_file() and wav_path.stat().st_size >= 44
            dur = wav_duration_sec(wav_path) if is_cached else 0.0
            if dur <= 0.0:
                dur = _estimate_speech_duration(spoken_txt)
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
                    "style": norm_style,
                    "text": spoken_txt,
                    "display_text": clean_txt,
                    "prosody_speed_mult": prosody_mult,
                    "voice_instruct": instruct,
                    "voice": voice_id,
                    "voice_engine_id": beat_eng.id if beat_eng is not None else None,
                    "voice_exaggeration": char_exg,
                    "voice_cfg_weight": char_cfg,
                    "cache_key": key,
                    "cached": is_cached,
                    "audio_url": f"/api/projects/{project.slug}/files/audio/{key}.wav" if is_cached else None,
                    "duration_sec": dur,
                    "location_id": location_id,
                    "ambient_mood": ambient_mood,
                    "ambient_bed_url": ambient_bed_url,
                    "music_theme": beat_music_theme or default_music_theme,
                    "music_bed_url": music_bed_url,
                    "panel_bbox": panel_bbox or [0.0, 0.0, 1.0, 1.0],
                    "item_coords": item_coords,
                    "pan": compute_beat_stereo_pan(
                        kind, panel_bbox, item_coords, position=item_position
                    ),
                    "page_image_url": page_img_val,
                    "panel_image_url": panel_image_url,
                }
            )

        if is_cover and cover_role == "front":
            cmeta = page.cover_meta
            title_txt = ((cmeta.cover_title if cmeta else "") or project.title or "").strip()
            sub_txt = ((cmeta.cover_subtitle if cmeta else "") or project.subtitle or "").strip()
            tag_txt = (cmeta.tagline if cmeta else "").strip()
            parts = [p for p in (title_txt, sub_txt, tag_txt) if p]
            cov_slot = page.slots.get("s1")
            cov_loc, cov_mood = _resolve_beat_location_and_mood(project, page, cov_slot)
            cov_amb = _get_ambient_meta(cov_loc, cov_mood)
            cov_mus = _get_music_meta(cov_mood, page.scene_header or "", resolved_theme=page_resolved_theme, page_number=page.page_number)
            if parts:
                _append_beat(
                    kind="cover_title",
                    slot_id="s1",
                    panel_id=f"p{page.page_number}_s1",
                    speaker="Narrator",
                    text=". ".join(parts),
                    location_id=cov_loc,
                    ambient_mood=cov_mood,
                    ambient_bed_url=cov_amb["audio_url"],
                    beat_music_theme=cov_mus["theme"],
                    music_bed_url=cov_mus["audio_url"],
                    panel_bbox=[0.0, 0.0, 1.0, 1.0],
                    panel_image_url=_slot_panel_image_url(project.slug, cov_slot),
                )
            elif page_img_url or _slot_panel_image_url(project.slug, cov_slot):
                beats.append(
                    {
                        "beat_id": f"b_{len(beats) + 1:04d}",
                        "kind": "silent_panel",
                        "page_number": page.page_number,
                        "template_id": tpl_id,
                        "is_cover": True,
                        "cover_role": "front",
                        "slot_id": "s1",
                        "panel_id": f"p{page.page_number}_s1",
                        "speaker": "",
                        "cast_id": None,
                        "style": "speech",
                        "text": "",
                        "voice_instruct": "",
                        "cache_key": "",
                        "cached": True,
                        "audio_url": None,
                        "duration_sec": 2.4,
                        "location_id": cov_loc,
                        "ambient_mood": cov_mood,
                        "ambient_bed_url": cov_amb["audio_url"],
                        "music_theme": cov_mus["theme"],
                        "music_bed_url": cov_mus["audio_url"],
                        "panel_bbox": [0.0, 0.0, 1.0, 1.0],
                        "item_coords": None,
                        "pan": 0.0,
                        "page_image_url": page_img_url,
                        "panel_image_url": _slot_panel_image_url(project.slug, cov_slot),
                    }
                )
            continue

        if is_cover and cover_role == "back":
            cmeta = page.cover_meta
            syn_txt = (
                (cmeta.synopsis if cmeta else "")
                or project.synopsis
                or (cmeta.tagline if cmeta else "")
                or ""
            ).strip()
            cov_slot = page.slots.get("s1")
            cov_loc, cov_mood = _resolve_beat_location_and_mood(project, page, cov_slot)
            cov_amb = _get_ambient_meta(cov_loc, cov_mood)
            cov_mus = _get_music_meta(cov_mood, page.scene_header or "", resolved_theme=page_resolved_theme, page_number=page.page_number)
            if syn_txt:
                _append_beat(
                    kind="cover_synopsis",
                    slot_id="s1",
                    panel_id=f"p{page.page_number}_s1",
                    speaker="Narrator",
                    text=syn_txt,
                    location_id=cov_loc,
                    ambient_mood=cov_mood,
                    ambient_bed_url=cov_amb["audio_url"],
                    beat_music_theme=cov_mus["theme"],
                    music_bed_url=cov_mus["audio_url"],
                    panel_bbox=[0.0, 0.0, 1.0, 1.0],
                    panel_image_url=_slot_panel_image_url(project.slug, cov_slot),
                )
            elif page_img_url or _slot_panel_image_url(project.slug, cov_slot):
                beats.append(
                    {
                        "beat_id": f"b_{len(beats) + 1:04d}",
                        "kind": "silent_panel",
                        "page_number": page.page_number,
                        "template_id": tpl_id,
                        "is_cover": True,
                        "cover_role": "back",
                        "slot_id": "s1",
                        "panel_id": f"p{page.page_number}_s1",
                        "speaker": "",
                        "cast_id": None,
                        "style": "speech",
                        "text": "",
                        "voice_instruct": "",
                        "cache_key": "",
                        "cached": True,
                        "audio_url": None,
                        "duration_sec": 2.4,
                        "location_id": cov_loc,
                        "ambient_mood": cov_mood,
                        "ambient_bed_url": cov_amb["audio_url"],
                        "music_theme": cov_mus["theme"],
                        "music_bed_url": cov_mus["audio_url"],
                        "panel_bbox": [0.0, 0.0, 1.0, 1.0],
                        "item_coords": None,
                        "pan": 0.0,
                        "page_image_url": page_img_url,
                        "panel_image_url": _slot_panel_image_url(project.slug, cov_slot),
                    }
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
            slot_loc, slot_mood = _resolve_beat_location_and_mood(project, page, slot)
            slot_amb = _get_ambient_meta(slot_loc, slot_mood)
            use_loc_mood_theme = (
                not getattr(page, "music_theme", None)
                and not music_theme
                and not getattr(project, "style_preset", None)
                and bool(slot_loc and slot_loc in project.locations and project.locations[slot_loc].ambient_mood)
                and (has_multi_loc_moods or not dynamic_page_scores or total_interior_pages <= 1)
            )
            slot_mus = (
                _get_music_meta(slot_mood, page.scene_header or "", page_number=page.page_number)
                if use_loc_mood_theme
                else _get_music_meta(slot_mood, page.scene_header or "", resolved_theme=page_resolved_theme, page_number=page.page_number)
            )
            if use_loc_mood_theme and not page_loc_override_recorded:
                page_music_themes[str(page.page_number)] = str(slot_mus["theme"])
                page_loc_override_recorded = True
            panel_beat_start = len(beats)

            for cap in _order_slot_items(list(slot.captions or []), rdir):
                _append_beat(
                    kind="caption",
                    slot_id=sid,
                    panel_id=slot.panel_id,
                    speaker="Narrator",
                    text=cap.text,
                    style="speech",
                    location_id=slot_loc,
                    ambient_mood=slot_mood,
                    ambient_bed_url=slot_amb["audio_url"],
                    beat_music_theme=slot_mus["theme"],
                    music_bed_url=slot_mus["audio_url"],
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
                    location_id=slot_loc,
                    ambient_mood=slot_mood,
                    ambient_bed_url=slot_amb["audio_url"],
                    beat_music_theme=slot_mus["theme"],
                    music_bed_url=slot_mus["audio_url"],
                    panel_bbox=bbox,
                    item_coords=list(bal.coords) if bal.coords else None,
                    item_position=getattr(bal, "position", None),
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
                        speaker="",
                        text=sfx_clean.capitalize() + "!",
                        sfx_text=sfx_clean,
                        style="speech",
                        location_id=slot_loc,
                        ambient_mood=slot_mood,
                        ambient_bed_url=slot_amb["audio_url"],
                        beat_music_theme=slot_mus["theme"],
                        music_bed_url=slot_mus["audio_url"],
                        panel_bbox=bbox,
                        item_coords=list(sfx.coords) if sfx.coords else None,
                        item_position=getattr(sfx, "position", None),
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
                        "location_id": slot_loc,
                        "ambient_mood": slot_mood,
                        "ambient_bed_url": slot_amb["audio_url"],
                        "music_theme": slot_mus["theme"],
                        "music_bed_url": slot_mus["audio_url"],
                        "panel_bbox": bbox,
                        "item_coords": None,
                        "pan": 0.0,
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
        "tts_model": resolved_tts_model,
        "tts_engine_id": active_tts_eng.id if active_tts_eng is not None else None,
        "beat_count": len(beats),
        "spoken_count": spoken_count,
        "cached_count": cached_count,
        "estimated_duration_sec": total_dur,
        "default_music_theme": default_music_theme,
        "dynamic_page_scores": bool(dynamic_page_scores),
        "page_music_themes": page_music_themes,
        "ambient_beds": ambient_beds,
        "music_beds": music_beds,
        "beats": beats,
    }


def _default_local_kokoro_engine() -> EngineConfig:
    return EngineConfig(
        id="kokoro-local",
        name="Kokoro-82M Local",
        role="tts",
        adapter="kokoro_tts",
        enabled=True,
        endpoint=KOKORO_LOCAL_ENDPOINT,
        default_model=KOKORO_DEFAULT_MODEL,
    )


def _default_local_qwen3_tts_engine() -> EngineConfig:
    return EngineConfig(
        id="qwen3-tts-local",
        name="Qwen3-TTS Local",
        role="tts",
        adapter="qwen3_tts",
        enabled=True,
        endpoint=QWEN3_TTS_LOCAL_ENDPOINT,
        default_model=QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
    )


def _get_kokoro_adapter(engine_registry: EngineRegistry | None) -> Any:
    if engine_registry is not None:
        reg_adapter = engine_registry.get_tts_adapter("kokoro_tts")
        if reg_adapter is not None:
            return reg_adapter
    return KokoroTTSAdapter()


def _get_qwen3_tts_adapter(engine_registry: EngineRegistry | None) -> Any:
    if engine_registry is not None:
        reg_adapter = engine_registry.get_tts_adapter("qwen3_tts")
        if reg_adapter is not None:
            return reg_adapter
    return Qwen3TTSAdapter()


def _qwen3_local_ready(
    engine_registry: EngineRegistry | None,
    engine: EngineConfig | None = None,
) -> bool:
    adapter = _get_qwen3_tts_adapter(engine_registry)
    checker = getattr(adapter, "is_local_runtime_available", None)
    if callable(checker):
        try:
            return bool(checker(engine))
        except TypeError:
            return bool(checker())
        except Exception:
            return False
    return is_qwen3_local_runtime_available(engine)


def _kokoro_local_ready(
    engine_registry: EngineRegistry | None,
    engine: EngineConfig | None = None,
) -> bool:
    adapter = _get_kokoro_adapter(engine_registry)
    checker = getattr(adapter, "is_local_runtime_available", None)
    if callable(checker):
        try:
            return bool(checker(engine))
        except TypeError:
            return bool(checker())
        except Exception:
            return False
    return is_local_runtime_available(engine)


def _resolve_kokoro_voice(
    adapter: Any,
    instruct: str,
    *,
    speaker: str = "",
    voice: str | None = None,
) -> str:
    selector = getattr(adapter, "select_voice", None)
    if callable(selector):
        try:
            return str(selector(instruct, speaker=speaker, voice_override=voice))
        except TypeError:
            return str(selector(instruct))
    return select_kokoro_voice(instruct, speaker=speaker, voice_override=voice)


def _resolve_tts_routing(
    config_manager: ConfigManager | None,
    engine_registry: EngineRegistry | None,
    requested_engine_id: str | None = None,
) -> tuple[str, EngineConfig | None, Any, EngineConfig | None, Any]:
    """
    Resolve active TTS tier and optional fallback Kokoro engine.

    Auto-priority order when no explicit engine is requested:
    `elevenlabs_tts` -> `openai_tts` -> `gemini_tts` -> `tiiny_ai` -> `qwen3_tts` -> `kokoro_tts`.

    Returns `(tier, primary_engine, primary_adapter, fallback_engine, fallback_adapter)`
    where `tier` is `"openai_tts"`, `"elevenlabs_tts"`, `"gemini_tts"`, `"tiiny_ai"`, `"qwen3_tts"`, `"kokoro_tts"`, or `"none"`.
    """
    engines: list[EngineConfig] = []
    if config_manager is not None:
        try:
            engines = list(config_manager.load().engines)
        except Exception:
            engines = []

    openai_tts_engines = [e for e in engines if e.enabled and e.adapter == "openai_tts"]
    elevenlabs_engines = [e for e in engines if e.enabled and e.adapter == "elevenlabs_tts"]
    gemini_tts_engines = [e for e in engines if e.enabled and e.adapter == "gemini_tts"]
    tiiny_engines = [e for e in engines if e.enabled and e.adapter == "tiiny_ai"]
    qwen3_engines = [e for e in engines if e.enabled and e.adapter == "qwen3_tts"]
    kokoro_engines = [e for e in engines if e.enabled and e.adapter == "kokoro_tts"]

    tiiny_adapter = (
        engine_registry.get_writer_adapter("tiiny_ai")
        if engine_registry is not None
        else None
    )
    if tiiny_adapter is not None and not isinstance(tiiny_adapter, TiinyAdapter) and not hasattr(
        tiiny_adapter, "synthesize_speech"
    ):
        tiiny_adapter = None
    openai_tts_adapter = (
        engine_registry.get_tts_adapter("openai_tts") if engine_registry is not None else None
    ) or OpenAITTSAdapter()
    elevenlabs_adapter = (
        engine_registry.get_tts_adapter("elevenlabs_tts") if engine_registry is not None else None
    ) or ElevenLabsTTSAdapter()
    gemini_tts_adapter = (
        engine_registry.get_tts_adapter("gemini_tts") if engine_registry is not None else None
    ) or GeminiTTSAdapter()
    qwen3_adapter = _get_qwen3_tts_adapter(engine_registry)
    kokoro_adapter = _get_kokoro_adapter(engine_registry)

    def _cloud_tts_ready(eng_cfg: EngineConfig) -> bool:
        ep = (eng_cfg.endpoint or "").strip().lower()
        if eng_cfg.adapter == "elevenlabs_tts":
            key_env = (eng_cfg.api_key_env or "ELEVENLABS_API_KEY").strip()
            return bool((os.environ.get(key_env) or "").strip())
        if eng_cfg.adapter == "gemini_tts":
            _, _, configured = resolve_secret_env(eng_cfg, ("GEMINI_API_KEY", "GOOGLE_API_KEY"))
            return configured
        if eng_cfg.adapter == "openai_tts":
            from panelpress.adapters.cloud_tts import _is_native_openai_tts

            if _is_native_openai_tts(ep):
                key_env = (eng_cfg.api_key_env or "OPENAI_API_KEY").strip()
                return bool((os.environ.get(key_env) or "").strip())
            return True
        return False

    req_id = (requested_engine_id or "").strip()
    if req_id:
        exact = next((e for e in engines if e.enabled and e.id == req_id), None)
        if exact is not None:
            if exact.adapter == "openai_tts":
                return ("openai_tts", exact, openai_tts_adapter, None, None)
            if exact.adapter == "elevenlabs_tts":
                return ("elevenlabs_tts", exact, elevenlabs_adapter, None, None)
            if exact.adapter == "gemini_tts":
                return ("gemini_tts", exact, gemini_tts_adapter, None, None)
            if exact.adapter == "tiiny_ai":
                if tiiny_adapter is not None:
                    return ("tiiny_ai", exact, tiiny_adapter, None, None)
                return ("none", None, None, None, None)
            if exact.adapter == "qwen3_tts":
                return ("qwen3_tts", exact, qwen3_adapter, None, None)
            if exact.adapter == "kokoro_tts":
                return ("kokoro_tts", exact, kokoro_adapter, None, None)
            return ("none", None, None, None, None)
        if req_id == "qwen3-tts-local":
            local_qwen3 = _default_local_qwen3_tts_engine()
            if _qwen3_local_ready(engine_registry, local_qwen3):
                return ("qwen3_tts", local_qwen3, qwen3_adapter, None, None)
            return ("none", None, None, None, None)
        if req_id == "kokoro-local":
            local_eng = _default_local_kokoro_engine()
            if _kokoro_local_ready(engine_registry, local_eng):
                return ("kokoro_tts", local_eng, kokoro_adapter, None, None)
            return ("none", None, None, None, None)
        return ("none", None, None, None, None)

    for el_eng in elevenlabs_engines:
        if _cloud_tts_ready(el_eng):
            return ("elevenlabs_tts", el_eng, elevenlabs_adapter, None, None)

    from panelpress.adapters.cloud_tts import _is_native_openai_tts

    native_openai_tts = [e for e in openai_tts_engines if _is_native_openai_tts(e.endpoint or "")]
    compat_openai_tts = [e for e in openai_tts_engines if not _is_native_openai_tts(e.endpoint or "")]
    for oa_eng in native_openai_tts + compat_openai_tts:
        if _cloud_tts_ready(oa_eng):
            return ("openai_tts", oa_eng, openai_tts_adapter, None, None)

    for gem_eng in gemini_tts_engines:
        if _cloud_tts_ready(gem_eng):
            return ("gemini_tts", gem_eng, gemini_tts_adapter, None, None)

    if tiiny_engines and tiiny_adapter is not None:
        fb_eng = qwen3_engines[0] if qwen3_engines else (kokoro_engines[0] if kokoro_engines else None)
        fb_adp = (
            qwen3_adapter
            if (fb_eng is not None and fb_eng.adapter == "qwen3_tts")
            else (kokoro_adapter if fb_eng is not None else None)
        )
        return (
            "tiiny_ai",
            tiiny_engines[0],
            tiiny_adapter,
            fb_eng,
            fb_adp,
        )

    if qwen3_engines:
        fb_kokoro = kokoro_engines[0] if kokoro_engines else None
        return (
            "qwen3_tts",
            qwen3_engines[0],
            qwen3_adapter,
            fb_kokoro,
            kokoro_adapter if fb_kokoro is not None else None,
        )

    if kokoro_engines:
        return ("kokoro_tts", kokoro_engines[0], kokoro_adapter, None, None)

    local_qwen3 = _default_local_qwen3_tts_engine()
    if _qwen3_local_ready(engine_registry, local_qwen3):
        return ("qwen3_tts", local_qwen3, qwen3_adapter, None, None)

    local_eng = _default_local_kokoro_engine()
    if _kokoro_local_ready(engine_registry, local_eng):
        return ("kokoro_tts", local_eng, kokoro_adapter, None, None)

    return ("none", None, None, None, None)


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


_TTS_ACRONYM_ALLOWLIST: frozenset[str] = frozenset(
    {
        "AI", "API", "CBZ", "CEO", "CIA", "CPU", "DNA", "EMP", "FBI", "GPU",
        "HQ", "HUD", "ID", "LCD", "LED", "MP4", "NASA", "NATO", "NPU", "OCR",
        "OK", "PDF", "PR", "RAM", "RPM", "SFX", "SOS", "SWAT", "TTS", "TV",
        "UK", "UN", "US", "USA", "USB", "VIP", "VLM", "VR", "XP",
    }
)


def normalize_tts_all_caps(text: str) -> str:
    """Convert shouty ALL-CAPS comic text to natural sentence case for TTS while keeping acronyms."""
    raw = str(text or "")
    alpha_chars = [c for c in raw if c.isalpha()]
    if len(alpha_chars) < 6:
        return raw
    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / float(len(alpha_chars))
    if upper_ratio < 0.72:
        return raw

    def _convert_word(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in _TTS_ACRONYM_ALLOWLIST or len(tok) <= 2:
            return tok
        if tok.isupper():
            return tok.lower()
        return tok

    lowered = re.sub(r"[A-Z]{3,}", _convert_word, raw)
    # Re-capitalize first alpha character after sentence boundaries (. ! ? or start)
    lowered = re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        lowered,
    )
    return lowered


def synthesize_text_cached(
    *,
    project_slug: str,
    project_dir: Path,
    text: str,
    instruct: str,
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    requested_engine_id: str | None = None,
    model_id: str | None = None,
    style: str = "speech",
    speaker: str = "",
    voice: str | None = None,
    speed: float = 1.0,
    exaggeration: float | None = None,
    cfg_weight: float | None = None,
    ref_audio: str | Path | None = None,
    ref_text: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Synthesize text via Tiiny VoiceDesign, standalone Qwen3-TTS, or Kokoro-82M with WAV caching."""
    clean_text = normalize_tts_all_caps(sanitize_comic_text(text).strip())
    if not clean_text:
        raise ValueError("Cannot synthesize empty text.")
    norm_style = str(style or "speech").strip().lower()
    if norm_style not in {"speech", "whisper", "shout", "thought"}:
        norm_style = "speech"
    clean_instruct = (instruct or DEFAULT_NARRATOR_VOICE_INSTRUCT).strip()
    hint = _STYLE_DELIVERY_HINT.get(norm_style, "")
    if hint and hint.lower() not in clean_instruct.lower():
        clean_instruct = f"{clean_instruct.rstrip('.')}; {hint}."

    tier, eng, adapter, fb_kokoro_eng, fb_kokoro_adapter = _resolve_tts_routing(
        config_manager,
        engine_registry,
        requested_engine_id=requested_engine_id,
    )

    if model_id is not None:
        if tier == "kokoro_tts" or model_id == KOKORO_DEFAULT_MODEL or model_id.startswith(f"{KOKORO_DEFAULT_MODEL}:"):
            voice_id: str | None = _resolve_kokoro_voice(
                adapter, clean_instruct, speaker=speaker, voice=voice
            )
            cache_model_id = (
                model_id if ":" in model_id else f"{KOKORO_DEFAULT_MODEL}:{voice_id}"
            )
            display_model = KOKORO_DEFAULT_MODEL
        else:
            voice_id = voice
            cache_model_id = model_id
            display_model = model_id
    elif tier == "kokoro_tts":
        voice_id = _resolve_kokoro_voice(
            adapter, clean_instruct, speaker=speaker, voice=voice
        )
        cache_model_id = f"{KOKORO_DEFAULT_MODEL}:{voice_id}"
        display_model = KOKORO_DEFAULT_MODEL
    elif tier == "openai_tts":
        base_model = eng.default_model if eng and eng.default_model else OPENAI_TTS_DEFAULT_MODEL
        probed_vs = _get_engine_probed_voices(eng, engine_registry)
        voice_id = select_openai_compat_voice(
            eng,
            clean_instruct,
            speaker=speaker,
            voice_override=voice,
            model=base_model,
            available_voices=probed_vs or None,
        )
        display_model = base_model
        cache_model_id = f"{base_model}:{voice_id}"
    elif tier == "elevenlabs_tts":
        base_model = eng.default_model if eng and eng.default_model else ELEVENLABS_TTS_DEFAULT_MODEL
        voice_id = select_elevenlabs_voice(clean_instruct, speaker=speaker, voice_override=voice)
        display_model = base_model
        cache_model_id = f"{base_model}:{voice_id}"
    elif tier == "gemini_tts":
        base_model = eng.default_model if eng and eng.default_model else GEMINI_TTS_DEFAULT_MODEL
        voice_id = select_gemini_voice(clean_instruct, speaker=speaker, voice_override=voice)
        display_model = base_model
        cache_model_id = f"{base_model}:{voice_id}"
    elif tier == "qwen3_tts":
        voice_id = voice
        base_qwen = eng.default_model if eng and eng.default_model else QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL
        display_model, cache_model_id = _qwen3_cache_model_id(base_qwen, ref_audio, ref_text=ref_text)
    else:
        voice_id = None
        display_model, cache_model_id = _tiiny_cache_model_id(ref_audio, ref_text=ref_text)

    key = audio_cache_key(
        cache_model_id,
        clean_instruct,
        clean_text,
        style=norm_style,
        speed=speed,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
    )
    audio_dir = project_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    target_path = audio_dir / f"{key}.wav"

    if not force and target_path.is_file() and target_path.stat().st_size >= 44:
        return {
            "ok": True,
            "cache_key": key,
            "style": norm_style,
            "audio_url": f"/api/projects/{project_slug}/files/audio/{key}.wav",
            "duration_sec": wav_duration_sec(target_path) or _estimate_speech_duration(clean_text),
            "cached": True,
            "engine_id": eng.id if eng is not None else None,
            "model": display_model,
            "voice": voice_id,
            "fallback_mode": None,
        }

    if eng is None or adapter is None:
        return {
            "ok": True,
            "cache_key": key,
            "style": norm_style,
            "audio_url": None,
            "duration_sec": _estimate_speech_duration(clean_text),
            "cached": False,
            "engine_id": None,
            "model": display_model,
            "voice": voice_id,
            "fallback_mode": "browser_speech",
            "warning": "No enabled TTS engine configured; using browser speech synthesis.",
        }

    eff_speed = _compute_effective_voice_speed(speed, norm_style)
    is_radio = bool(_RADIO_FX_RE.search(f"{speaker} {clean_instruct}"))
    try:
        if tier == "kokoro_tts":
            res = adapter.synthesize_speech(
                eng,
                clean_text,
                model=KOKORO_DEFAULT_MODEL,
                instruct=clean_instruct,
                voice=voice_id,
                speed=eff_speed,
                response_format="wav",
            )
            eff_voice = str(res.get("voice") or voice_id or "") or None
        elif tier == "openai_tts":
            from panelpress.adapters.cloud_tts import _is_native_openai_tts

            oa_instruct = (
                build_expressive_tts_instructions(clean_instruct, text=clean_text, style=norm_style)
                if _is_native_openai_tts(eng.endpoint or "")
                else clean_instruct
            )
            res = adapter.synthesize_speech(
                eng,
                clean_text,
                model=display_model,
                instruct=oa_instruct,
                speaker=speaker,
                voice=voice_id,
                speed=eff_speed,
                style=norm_style,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                response_format="wav",
            )
            eff_voice = str(res.get("voice") or voice_id or "") or None
        elif tier == "elevenlabs_tts":
            res = adapter.synthesize_speech(
                eng,
                clean_text,
                model=display_model,
                instruct=clean_instruct,
                voice=voice_id,
                exaggeration=exaggeration,
                response_format="wav",
            )
            eff_voice = str(res.get("voice") or voice_id or "") or None
        elif tier == "gemini_tts":
            gem_instruct = build_expressive_tts_instructions(
                clean_instruct, text=clean_text, style=norm_style
            )
            res = adapter.synthesize_speech(
                eng,
                clean_text,
                model=display_model,
                instruct=gem_instruct,
                speaker=speaker,
                voice=voice_id,
                speed=eff_speed,
                style=norm_style,
                response_format="wav",
            )
            eff_voice = str(res.get("voice") or voice_id or "") or None
        elif tier == "qwen3_tts":
            res = adapter.synthesize_speech(
                eng,
                clean_text,
                model=display_model,
                instruct=_sanitize_voicedesign_instruct(clean_instruct),
                voice=voice_id,
                ref_audio=ref_audio,
                ref_text=ref_text,
                response_format="wav",
            )
            eff_voice = str(res.get("voice") or voice_id or "") or None
        else:
            tiiny_kwargs: dict[str, Any] = {
                "model": display_model,
                "instruct": _sanitize_voicedesign_instruct(clean_instruct),
                "response_format": "wav",
            }
            if ref_audio:
                tiiny_kwargs["ref_audio"] = ref_audio
                tiiny_kwargs["ref_text"] = ref_text
            res = adapter.synthesize_speech(eng, clean_text, **tiiny_kwargs)
            eff_voice = "voice_clone" if ref_audio else None
        raw_audio = bytes(res["audio_bytes"])
        processed_audio = apply_voice_style_dsp(raw_audio, norm_style, radio_fx=is_radio)
        _atomic_write_bytes(target_path, processed_audio)

        dur = wav_duration_sec(target_path) or float(res.get("duration_sec") or 0.0) or _estimate_speech_duration(clean_text)
        return {
            "ok": True,
            "cache_key": key,
            "style": norm_style,
            "audio_url": f"/api/projects/{project_slug}/files/audio/{key}.wav",
            "duration_sec": dur,
            "cached": False,
            "engine_id": eng.id,
            "model": str(res.get("model") or display_model),
            "voice": eff_voice,
            "fallback_mode": None,
        }
    except (TiinyBusyError, Exception) as exc:
        if tier in {"tiiny_ai", "qwen3_tts"} and fb_kokoro_eng is not None and fb_kokoro_adapter is not None:
            try:
                if fb_kokoro_eng.adapter == "qwen3_tts":
                    fb_base = fb_kokoro_eng.default_model or QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL
                    fb_model, fb_cache_model = _qwen3_cache_model_id(fb_base, ref_audio, ref_text=ref_text)
                    fb_key = audio_cache_key(
                        fb_cache_model, clean_instruct, clean_text, style=norm_style, speed=speed
                    )
                    fb_path = audio_dir / f"{fb_key}.wav"
                    if not force and fb_path.is_file() and fb_path.stat().st_size >= 44:
                        return {
                            "ok": True,
                            "cache_key": fb_key,
                            "style": norm_style,
                            "audio_url": f"/api/projects/{project_slug}/files/audio/{fb_key}.wav",
                            "duration_sec": wav_duration_sec(fb_path) or _estimate_speech_duration(clean_text),
                            "cached": True,
                            "engine_id": fb_kokoro_eng.id,
                            "model": fb_model,
                            "voice": voice,
                            "fallback_mode": None,
                        }
                    fb_res = fb_kokoro_adapter.synthesize_speech(
                        fb_kokoro_eng,
                        clean_text,
                        model=fb_model,
                        instruct=_sanitize_voicedesign_instruct(clean_instruct),
                        voice=voice,
                        speed=speed,
                        ref_audio=ref_audio,
                        ref_text=ref_text,
                        response_format="wav",
                    )
                    fb_raw = bytes(fb_res["audio_bytes"])
                    fb_processed = apply_voice_style_dsp(fb_raw, norm_style)
                    _atomic_write_bytes(fb_path, fb_processed)
                    fb_dur = wav_duration_sec(fb_path) or float(fb_res.get("duration_sec") or 0.0) or _estimate_speech_duration(clean_text)
                    return {
                        "ok": True,
                        "cache_key": fb_key,
                        "style": norm_style,
                        "audio_url": f"/api/projects/{project_slug}/files/audio/{fb_key}.wav",
                        "duration_sec": fb_dur,
                        "cached": False,
                        "engine_id": fb_kokoro_eng.id,
                        "model": str(fb_res.get("model") or fb_model),
                        "voice": str(fb_res.get("voice") or voice or "") or None,
                        "fallback_mode": None,
                    }
                fb_voice = _resolve_kokoro_voice(
                    fb_kokoro_adapter, clean_instruct, speaker=speaker, voice=voice
                )
                fb_key = audio_cache_key(
                    f"{KOKORO_DEFAULT_MODEL}:{fb_voice}",
                    clean_instruct,
                    clean_text,
                    style=norm_style,
                    speed=speed,
                )
                fb_path = audio_dir / f"{fb_key}.wav"
                if not force and fb_path.is_file() and fb_path.stat().st_size >= 44:
                    return {
                        "ok": True,
                        "cache_key": fb_key,
                        "style": norm_style,
                        "audio_url": f"/api/projects/{project_slug}/files/audio/{fb_key}.wav",
                        "duration_sec": wav_duration_sec(fb_path) or _estimate_speech_duration(clean_text),
                        "cached": True,
                        "engine_id": fb_kokoro_eng.id,
                        "model": KOKORO_DEFAULT_MODEL,
                        "voice": fb_voice,
                        "fallback_mode": None,
                    }
                fb_res = fb_kokoro_adapter.synthesize_speech(
                    fb_kokoro_eng,
                    clean_text,
                    model=KOKORO_DEFAULT_MODEL,
                    instruct=clean_instruct,
                    voice=fb_voice,
                    speed=speed,
                    response_format="wav",
                )
                fb_raw = bytes(fb_res["audio_bytes"])
                fb_processed = apply_voice_style_dsp(fb_raw, norm_style)
                _atomic_write_bytes(fb_path, fb_processed)
                fb_dur = wav_duration_sec(fb_path) or float(fb_res.get("duration_sec") or 0.0) or _estimate_speech_duration(clean_text)
                return {
                    "ok": True,
                    "cache_key": fb_key,
                    "style": norm_style,
                    "audio_url": f"/api/projects/{project_slug}/files/audio/{fb_key}.wav",
                    "duration_sec": fb_dur,
                    "cached": False,
                    "engine_id": fb_kokoro_eng.id,
                    "model": str(fb_res.get("model") or KOKORO_DEFAULT_MODEL),
                    "voice": str(fb_res.get("voice") or fb_voice),
                    "fallback_mode": None,
                }
            except Exception as fb_exc:
                return {
                    "ok": True,
                    "cache_key": key,
                    "style": norm_style,
                    "audio_url": None,
                    "duration_sec": _estimate_speech_duration(clean_text),
                    "cached": False,
                    "engine_id": eng.id,
                    "model": display_model,
                    "voice": voice_id,
                    "fallback_mode": "browser_speech",
                    "warning": f"{exc}; {fb_kokoro_eng.adapter} fallback failed: {fb_exc}",
                }
        return {
            "ok": True,
            "cache_key": key,
            "style": norm_style,
            "audio_url": None,
            "duration_sec": _estimate_speech_duration(clean_text),
            "cached": False,
            "engine_id": eng.id,
            "model": display_model,
            "voice": voice_id,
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
            (
                e
                for e in cfg.engines
                if e.enabled
                and e.role in {"writer", "both"}
                and (
                    e.adapter in {"tiiny_ai", "lm_studio", "ollama", "openai_compat", "openrouter", "mlx_local"}
                    or engine_registry.get_writer_adapter(e.adapter) is not None
                )
            ),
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
                "Design distinct, natural, actor-grade voice descriptions for each comic character and the narrator. "
                "Keep each voice_description concise (10-18 words) specifying gender/age, consistent pitch register, "
                "warmth/timbre, pacing, and steady studio-clear diction. "
                "IMPORTANT: Never use codec-degrading texture words like 'gravelly', 'raspy', 'smoky', 'hoarse', "
                "'creaky', 'dry textured', or 'breathy static' — describe clean human voices instead. "
                "Never combine contradictory traits (e.g. never pair baritone/deep with high-pitched).\n"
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

    # Assign non-colliding voice IDs from the active TTS pool
    _, tts_eng, _, _, _ = _resolve_tts_routing(
        config_manager,
        engine_registry,
        requested_engine_id=project.default_tts_engine_id,
    )
    assigned_voice_ids = assign_distinct_project_voices(
        project,
        tts_eng,
        engine_registry=engine_registry,
        overwrite=overwrite,
    )

    saved = project_store.save_project(project)
    return {
        "ok": True,
        "slug": saved.slug,
        "narrator_voice_description": saved.narrator_voice_description,
        "cast_voices": updated_cast,
        "cast_voice_ids": assigned_voice_ids,
        "model": used_model,
        "project": saved.model_dump(mode="json"),
    }


def _read_wav_mono_f64(path: Path, target_sr: int = 24000) -> np.ndarray:
    """Read a PCM16 WAV file as mono float64 samples resampled cleanly to `target_sr`."""
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2 or not raw or not (1 <= nch <= 8) or not (8000 <= sr <= 192000):
        return np.zeros(0, dtype=np.float64)
    usable_bytes = len(raw) - (len(raw) % 2)
    if usable_bytes <= 0:
        return np.zeros(0, dtype=np.float64)
    arr = np.frombuffer(raw[:usable_bytes], dtype="<i2").astype(np.float64) / 32768.0
    if nch > 1:
        usable = (arr.size // nch) * nch
        arr = arr[:usable].reshape(-1, nch).mean(axis=1)
    if sr != target_sr and arr.size > 1:
        max_len = target_sr * 600
        new_len = max(1, min(max_len, int(round(arr.size * (float(target_sr) / float(sr))))))
        x_old = np.linspace(0.0, 1.0, arr.size)
        x_new = np.linspace(0.0, 1.0, new_len)
        arr = np.interp(x_new, x_old, arr)
    return arr


def _read_wav_stereo_f64(path: Path, target_sr: int = 24000) -> tuple[np.ndarray, np.ndarray]:
    """Read a PCM16 WAV file as stereo `(left, right)` float64 arrays resampled cleanly to `target_sr`."""
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2 or not raw or not (1 <= nch <= 8) or not (8000 <= sr <= 192000):
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    usable_bytes = len(raw) - (len(raw) % 2)
    if usable_bytes <= 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    arr = np.frombuffer(raw[:usable_bytes], dtype="<i2").astype(np.float64) / 32768.0
    if nch >= 2:
        usable = (arr.size // nch) * nch
        mat = arr[:usable].reshape(-1, nch)
        left, right = mat[:, 0], mat[:, 1]
    else:
        left, right = arr, arr.copy()
    if sr != target_sr and left.size > 1:
        max_len = target_sr * 600
        new_len = max(1, min(max_len, int(round(left.size * (float(target_sr) / float(sr))))))
        x_old = np.linspace(0.0, 1.0, left.size)
        x_new = np.linspace(0.0, 1.0, new_len)
        left = np.interp(x_new, x_old, left)
        right = np.interp(x_new, x_old, right)
    return left, right


def _rms_dbfs(arr: np.ndarray) -> float | None:
    if arr.size == 0:
        return None
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms <= 1e-9:
        return -96.0
    return round(20.0 * math.log10(rms), 2)


def _estimate_integrated_lufs(samples: np.ndarray, sample_rate: int) -> float:
    """Pure-NumPy ITU-R BS.1770-style K-weighted gated integrated loudness (LUFS)."""
    if samples.size == 0 or sample_rate <= 0:
        return -70.0
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_frames, n_ch = arr.shape
    # Frequency-domain K-weighting approximation: 60Hz HPF + +4dB shelf above 1.6kHz
    freqs = np.fft.rfftfreq(n_frames, d=1.0 / float(sample_rate))
    hpf = (freqs ** 2) / (freqs ** 2 + 60.0 ** 2 + 1e-12)
    shelf_boost = 1.0 + 0.585 * ((freqs ** 2) / (freqs ** 2 + 1680.0 ** 2 + 1e-12))
    k_weight = hpf * shelf_boost
    weighted = np.empty_like(arr)
    for ch in range(n_ch):
        spec = np.fft.rfft(arr[:, ch])
        weighted[:, ch] = np.fft.irfft(spec * k_weight, n=n_frames)

    block_len = max(1, int(round(0.4 * sample_rate)))
    hop = max(1, int(round(0.1 * sample_rate)))
    if n_frames < block_len:
        power = float(np.sum(np.mean(weighted * weighted, axis=0)))
        if power <= 1e-12:
            return -70.0
        return round(-0.691 + 10.0 * math.log10(power), 2)

    powers: list[float] = []
    for start in range(0, n_frames - block_len + 1, hop):
        blk = weighted[start : start + block_len]
        # BS.1770 sums mean-square power across L/R channels
        p = float(np.sum(np.mean(blk * blk, axis=0)))
        powers.append(p)
    if not powers:
        return -70.0
    p_arr = np.asarray(powers, dtype=np.float64)
    abs_thresh = 10.0 ** ((-70.0 + 0.691) / 10.0)
    gated1 = p_arr[p_arr >= abs_thresh]
    if gated1.size == 0:
        return -70.0
    mean1 = float(np.mean(gated1))
    rel_thresh = mean1 * (10.0 ** (-10.0 / 10.0))
    gated2 = gated1[gated1 >= rel_thresh]
    final_p = float(np.mean(gated2)) if gated2.size > 0 else mean1
    if final_p <= 1e-12:
        return -70.0
    return round(-0.691 + 10.0 * math.log10(final_p), 2)


def analyze_audio_mix(
    master: np.ndarray,
    sample_rate: int,
    *,
    speech_mask: np.ndarray | None = None,
    dialogue_stem: np.ndarray | None = None,
    music_stem: np.ndarray | None = None,
    include_music: bool = False,
    music_auto_trim_db: float = 0.0,
) -> dict[str, Any]:
    """Analyze final mastered comic mix loudness, peaks, dynamic range, and score-to-voice balance."""
    arr = np.asarray(master, dtype=np.float64)
    if arr.size == 0:
        return {
            "integrated_lufs": -70.0,
            "overall_rms_dbfs": -96.0,
            "true_peak_dbfs": -96.0,
            "clipping_samples": 0,
            "dialogue_rms_dbfs": None,
            "music_under_speech_dbfs": None,
            "music_in_gaps_dbfs": None,
            "music_to_dialogue_db": None,
            "dynamic_range_db": 0.0,
            "music_auto_trim_db": round(float(music_auto_trim_db), 2),
            "quality_grade": "warn",
            "diagnostics": ["Empty audio mix"],
        }

    integrated_lufs = _estimate_integrated_lufs(arr, sample_rate)
    overall_rms_dbfs = _rms_dbfs(arr)
    peak_lin = float(np.max(np.abs(arr)))
    true_peak_dbfs = round(20.0 * math.log10(peak_lin), 2) if peak_lin > 1e-9 else -96.0
    clipping_samples = int(np.sum(np.abs(arr) >= 0.995))

    mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    win = max(1, int(round(0.5 * sample_rate)))
    win_dbs: list[float] = []
    for i in range(0, max(1, mono.size - win + 1), win):
        seg = mono[i : i + win]
        r = float(np.sqrt(np.mean(seg * seg)))
        if r > 1e-5:
            win_dbs.append(20.0 * math.log10(r))
    dynamic_range_db = (
        round(float(np.percentile(win_dbs, 90) - np.percentile(win_dbs, 10)), 2)
        if len(win_dbs) >= 2
        else 0.0
    )

    dialogue_rms_dbfs: float | None = None
    music_under_speech_dbfs: float | None = None
    music_in_gaps_dbfs: float | None = None
    music_to_dialogue_db: float | None = None

    if speech_mask is not None and speech_mask.size == mono.size:
        sp = speech_mask.astype(bool)
        if dialogue_stem is not None and dialogue_stem.shape[0] == mono.size and np.any(sp):
            dialogue_rms_dbfs = _rms_dbfs(dialogue_stem[sp])
        if include_music and music_stem is not None and music_stem.shape[0] == mono.size:
            if np.any(sp):
                music_under_speech_dbfs = _rms_dbfs(music_stem[sp])
            if np.any(~sp):
                music_in_gaps_dbfs = _rms_dbfs(music_stem[~sp])
            if (
                dialogue_rms_dbfs is not None
                and music_under_speech_dbfs is not None
                and dialogue_rms_dbfs > -60.0
            ):
                music_to_dialogue_db = round(music_under_speech_dbfs - dialogue_rms_dbfs, 2)

    diagnostics: list[str] = []
    grade: Literal["pass", "warn", "fail"] = "pass"
    if clipping_samples > 0:
        diagnostics.append(f"Clipping detected ({clipping_samples} samples >= -0.04 dBFS)")
        grade = "fail"
    if integrated_lufs < -22.0:
        diagnostics.append(f"Master too quiet ({integrated_lufs:.1f} LUFS; target -16 to -12 LUFS)")
        if grade == "pass":
            grade = "warn"
    elif integrated_lufs > -10.0:
        diagnostics.append(f"Master overly loud/compressed ({integrated_lufs:.1f} LUFS)")
        if grade == "pass":
            grade = "warn"
    if include_music and music_to_dialogue_db is not None:
        if music_to_dialogue_db < -20.0:
            diagnostics.append(
                f"Musical score too quiet under dialogue ({music_to_dialogue_db:.1f} dB; target -16 to -10 dB)"
            )
            if grade == "pass":
                grade = "warn"
        elif music_to_dialogue_db > -6.5:
            diagnostics.append(
                f"Musical score competing with dialogue ({music_to_dialogue_db:.1f} dB; target -16 to -10 dB)"
            )
            if grade == "pass":
                grade = "warn"

    return {
        "integrated_lufs": integrated_lufs,
        "overall_rms_dbfs": overall_rms_dbfs,
        "true_peak_dbfs": true_peak_dbfs,
        "clipping_samples": clipping_samples,
        "dialogue_rms_dbfs": dialogue_rms_dbfs,
        "music_under_speech_dbfs": music_under_speech_dbfs,
        "music_in_gaps_dbfs": music_in_gaps_dbfs,
        "music_to_dialogue_db": music_to_dialogue_db,
        "dynamic_range_db": dynamic_range_db,
        "music_auto_trim_db": round(float(music_auto_trim_db), 2),
        "quality_grade": grade,
        "diagnostics": diagnostics,
    }


def measure_ffmpeg_ebur128(
    media_path: Path,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any] | None:
    """Measure ITU-R BS.1770 EBU R128 loudness, LRA, and true peak (dBTP) via ffmpeg."""
    target = Path(media_path)
    if not target.is_file():
        return None
    eff_bin = ffmpeg_bin
    if not eff_bin:
        from panelpress.compositor.video_export import resolve_ffmpeg_binary

        eff_bin = resolve_ffmpeg_binary()
    if not eff_bin:
        return None

    try:
        proc = subprocess.run(
            [
                eff_bin,
                "-nostdin",
                "-i",
                str(target),
                "-af",
                "ebur128=peak=true",
                "-f",
                "null",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=20.0,
            check=False,
        )
    except Exception:
        return None

    stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    if not stderr_txt:
        return None
    summary_part = stderr_txt.rsplit("Summary:", 1)[-1] if "Summary:" in stderr_txt else stderr_txt
    i_matches = re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS\b", summary_part)
    lra_matches = re.findall(r"\bLRA:\s*(-?\d+(?:\.\d+)?)\s*LU\b", summary_part)
    peak_matches = re.findall(
        r"(?:True\s+peak:\s*)?Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS\b",
        summary_part,
        flags=re.IGNORECASE,
    )
    if not (i_matches or lra_matches or peak_matches):
        return None

    return {
        "ebur128_integrated_lufs": round(float(i_matches[-1]), 2) if i_matches else None,
        "ebur128_lra_lu": round(float(lra_matches[-1]), 2) if lra_matches else None,
        "ebur128_true_peak_dbtp": round(float(peak_matches[-1]), 2) if peak_matches else None,
    }


def _render_music_track_equal_power(
    regions: list[tuple[int, int, str]],
    total_len: int,
    sr: int,
    *,
    music_gain: float,
    crossfade_sec: float,
    load_stereo: Any,
    music_wave_cache: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Render contiguous music score regions with smooth ~1.2s equal-power crossfades across boundaries.

    Returns `(mus_l, mus_r, transition_count)`.
    """
    mus_l = np.zeros(total_len, dtype=np.float64)
    mus_r = np.zeros(total_len, dtype=np.float64)
    if not regions or total_len <= 0:
        return mus_l, mus_r, 0

    # Merge adjacent regions that share the exact same music_bed_url so within-page loops stay seamless
    merged: list[tuple[int, int, str]] = []
    for st, en, url in regions:
        if not url or en <= st:
            continue
        if merged and merged[-1][2] == url and merged[-1][1] == st:
            merged[-1] = (merged[-1][0], en, url)
        else:
            merged.append((st, en, url))

    if not merged:
        return mus_l, mus_r, 0

    xf_target = max(0, int(round(max(0.0, float(crossfade_sec)) * sr)))
    transitions = 0

    def _get_wave(url: str) -> tuple[np.ndarray, np.ndarray]:
        if url not in music_wave_cache:
            loaded = load_stereo(url)
            music_wave_cache[url] = (
                loaded
                if loaded is not None
                else (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))
            )
        return music_wave_cache[url]

    # Precompute crossfade half-windows at each boundary between region i and region i+1
    # Centered around boundary `b = merged[i][1]`: [b - pre, b + post]
    boundary_xf: list[tuple[int, int]] = []
    for i in range(len(merged) - 1):
        st_a, en_a, url_a = merged[i]
        st_b, en_b, url_b = merged[i + 1]
        if url_a != url_b and en_a == st_b and xf_target > 1:
            len_a = en_a - st_a
            len_b = en_b - st_b
            half = xf_target // 2
            pre = min(half, len_a // 2)
            post = min(xf_target - pre, len_b // 2)
            if pre + post >= 2:
                boundary_xf.append((pre, post))
                transitions += 1
            else:
                boundary_xf.append((0, 0))
        else:
            boundary_xf.append((0, 0))

    gain_f = float(music_gain)
    for i, (st, en, url) in enumerate(merged):
        ms_l, ms_r = _get_wave(url)
        if ms_l.size == 0:
            continue
        in_pre, in_post = boundary_xf[i - 1] if i > 0 else (0, 0)
        out_pre, out_post = boundary_xf[i] if i < len(boundary_xf) else (0, 0)

        ext_st = max(0, st - in_pre)
        ext_en = min(total_len, en + out_post)
        span = ext_en - ext_st
        if span <= 0:
            continue

        pos = (np.arange(span, dtype=np.int64) + ext_st) % ms_l.size
        seg_l = ms_l[pos] * gain_f
        seg_r = ms_r[pos] * gain_f

        # Equal-power fade-in over [st - in_pre, st + in_post]
        xf_in_len = (st + in_post) - ext_st
        if in_pre + in_post >= 2 and xf_in_len >= 2 and xf_in_len <= span:
            u_in = np.linspace(0.0, 1.0, xf_in_len, dtype=np.float64)
            env_in = np.sin(0.5 * math.pi * u_in)
            seg_l[:xf_in_len] *= env_in
            seg_r[:xf_in_len] *= env_in

        # Equal-power fade-out over [en - out_pre, en + out_post]
        xf_out_start = (en - out_pre) - ext_st
        xf_out_len = ext_en - (en - out_pre)
        if out_pre + out_post >= 2 and xf_out_len >= 2 and 0 <= xf_out_start < span:
            actual_len = min(xf_out_len, span - xf_out_start)
            u_out = np.linspace(0.0, 1.0, actual_len, dtype=np.float64)
            env_out = np.cos(0.5 * math.pi * u_out)
            seg_l[xf_out_start : xf_out_start + actual_len] *= env_out
            seg_r[xf_out_start : xf_out_start + actual_len] *= env_out

        mus_l[ext_st:ext_en] += seg_l
        mus_r[ext_st:ext_en] += seg_r

    return mus_l, mus_r, transitions


def export_audio_drama_mix(
    *,
    slug: str,
    project_store: ProjectStore,
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    voice_mode: Literal["cast", "single"] = "cast",
    include_sfx: bool = True,
    include_ambient: bool = True,
    include_music: bool = False,
    voice_gain: float = 1.0,
    sfx_gain: float = 0.78,
    ambient_gain: float = 0.26,
    music_gain: float = 0.46,
    auto_balance_music: bool = True,
    music_theme: str | None = None,
    dynamic_page_scores: bool = True,
    score_crossfade_sec: float = 1.2,
    beat_gap_sec: float = 0.34,
    synthesize_missing: bool = True,
    requested_engine_id: str | None = None,
    sample_rate: int = 24000,
    stereo: bool = True,
    reverb_amount: float = 0.18,
    page_numbers: list[int] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Mix dialogue/captions, foley SFX, sidechain-ducked ambient beds & adaptive musical score into a mastered spatial WAV."""
    project = project_store.get_project(slug)
    pdir = project_store.project_dir(slug)
    sr = max(16000, int(sample_rate))
    eff_stereo = bool(stereo)
    eff_reverb = max(0.0, min(0.6, float(reverb_amount)))
    eff_include_music = bool(include_music and float(music_gain) > 0.001)
    eff_eng_id = requested_engine_id or project.default_tts_engine_id
    script = build_playback_script(
        project,
        pdir,
        voice_mode=voice_mode,
        include_sfx=include_sfx,
        config_manager=config_manager,
        engine_registry=engine_registry,
        requested_engine_id=eff_eng_id,
        music_theme=music_theme,
        dynamic_page_scores=dynamic_page_scores,
    )
    eff_music_theme = str(script.get("default_music_theme") or "noir_detective")
    page_music_themes = dict(script.get("page_music_themes") or {})
    selected_pages: list[int] | None = None
    if page_numbers is not None:
        cleaned_pages = sorted({int(p) for p in page_numbers if int(p) >= 1})
        if not cleaned_pages:
            raise ValueError("page_numbers must contain at least one valid page number (>= 1)")
        existing_pages = {p.page_number for p in project.pages}
        valid_pages = [p for p in cleaned_pages if p in existing_pages]
        if not valid_pages:
            raise ValueError(f"None of the requested page_numbers {cleaned_pages} exist in project {slug!r}")
        selected_pages = valid_pages
        allowed_set = set(valid_pages)
        script = dict(script)
        script["beats"] = [
            b for b in list(script.get("beats") or []) if int(b.get("page_number") or 0) in allowed_set
        ]
        page_music_themes = {
            k: v for k, v in page_music_themes.items() if int(k) in allowed_set
        }
    exports_dir = pdir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    gap_samples = max(0, int(round(max(0.05, float(beat_gap_sec)) * sr)))
    # (samples, amb_url, is_speech, pan, ambient_mood, style, beat_meta)
    timeline_chunks: list[tuple[np.ndarray, str, bool, float, str, str, dict[str, Any]]] = []
    spoken_count = 0
    sfx_count = 0
    spatial_panned_beats = 0
    amb_wave_cache: dict[str, np.ndarray] = {}
    music_wave_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _load_audio_from_url(url: str | None) -> np.ndarray | None:
        if not url or "/files/audio/" not in url:
            return None
        fname = url.rsplit("/files/audio/", 1)[-1]
        cand = resolve_safe_repo_path(f"audio/{fname}", pdir)
        if cand is not None and cand.is_file() and cand.stat().st_size >= 44:
            try:
                arr = _read_wav_mono_f64(cand, target_sr=sr)
                return arr if arr.size > 0 else None
            except Exception:
                return None
        return None

    def _load_stereo_from_url(url: str | None) -> tuple[np.ndarray, np.ndarray] | None:
        if not url or "/files/audio/" not in url:
            return None
        fname = url.rsplit("/files/audio/", 1)[-1]
        cand = resolve_safe_repo_path(f"audio/{fname}", pdir)
        if cand is not None and cand.is_file() and cand.stat().st_size >= 44:
            try:
                wl, wr = _read_wav_stereo_f64(cand, target_sr=sr)
                return (wl, wr) if wl.size > 0 else None
            except Exception:
                return None
        return None

    for beat in script["beats"]:
        kind = str(beat.get("kind") or "")
        amb_url = str(beat.get("ambient_bed_url") or "")
        amb_mood = str(beat.get("ambient_mood") or "noir_interior")
        beat_style = str(beat.get("style") or "speech")
        beat_pan = float(
            beat.get("pan")
            if beat.get("pan") is not None
            else compute_beat_stereo_pan(kind, beat.get("panel_bbox"), beat.get("item_coords"))
        )
        if abs(beat_pan) >= 0.04:
            spatial_panned_beats += 1

        if kind == "sfx":
            sfx_meta = ensure_sfx_stinger_wav(
                project_slug=project.slug,
                project_dir=pdir,
                sfx_text=str(beat.get("sfx_text") or beat.get("text") or ""),
                cache_key=str(beat.get("cache_key") or "") or None,
            )
            arr = _load_audio_from_url(sfx_meta.get("audio_url"))
            if arr is not None:
                timeline_chunks.append((arr * float(sfx_gain), amb_url, False, beat_pan, amb_mood, "speech", beat))
                sfx_count += 1
            continue
        if kind == "silent_panel" or not str(beat.get("text") or "").strip():
            sil_len = int(round(max(0.6, float(beat.get("duration_sec") or 2.0)) * sr))
            timeline_chunks.append((np.zeros(sil_len, dtype=np.float64), amb_url, False, 0.0, amb_mood, "speech", beat))
            continue

        arr = _load_audio_from_url(beat.get("audio_url"))
        if arr is None and synthesize_missing:
            member = project.cast.get(str(beat.get("cast_id") or ""))
            ref_path = (
                resolve_safe_repo_path(member.voice_ref_audio_path, pdir)
                if (member is not None and member.voice_ref_audio_path)
                else None
            )
            eff_speed = float(member.voice_speed if member else 1.0) * float(
                beat.get("prosody_speed_mult") or 1.0
            )
            beat_eng_id = resolve_beat_tts_engine_id(
                project,
                member,
                voice_mode=voice_mode,
                requested_engine_id=requested_engine_id,
            )
            synth = synthesize_text_cached(
                project_slug=project.slug,
                project_dir=pdir,
                text=str(beat["text"]),
                instruct=str(beat.get("voice_instruct") or ""),
                config_manager=config_manager,
                engine_registry=engine_registry,
                requested_engine_id=beat_eng_id,
                style=beat_style,
                speaker=str(beat.get("speaker") or ""),
                voice=member.voice_id if (member and member.voice_id) else None,
                speed=eff_speed,
                exaggeration=float(member.voice_exaggeration) if member is not None else 0.5,
                cfg_weight=float(member.voice_cfg_weight) if member is not None else 0.5,
                ref_audio=ref_path,
                ref_text=member.voice_ref_text if member else "",
            )
            arr = _load_audio_from_url(synth.get("audio_url"))
            if arr is None and synth.get("warning"):
                warnings.append(f"{beat['beat_id']}: {synth['warning']}")
        if arr is not None:
            timeline_chunks.append((arr * float(voice_gain), amb_url, True, beat_pan, amb_mood, beat_style, beat))
            spoken_count += 1
        else:
            sil_len = int(round(max(0.5, float(beat.get("duration_sec") or 1.4)) * sr))
            timeline_chunks.append((np.zeros(sil_len, dtype=np.float64), amb_url, False, 0.0, amb_mood, "speech", beat))

    beat_timings: list[dict[str, Any]] = []
    nch = 2 if eff_stereo else 1
    mix_analysis: dict[str, Any]
    music_auto_trim_db = 0.0
    score_transitions = 0
    if not timeline_chunks:
        n_empty = int(sr * 0.5)
        master = np.zeros((n_empty, 2), dtype=np.float64) if eff_stereo else np.zeros(n_empty, dtype=np.float64)
        n_frames = n_empty
        mix_analysis = analyze_audio_mix(master, sr, include_music=eff_include_music)
    else:
        tail_margin = int(round(0.18 * sr)) if eff_reverb > 0.001 else 0
        total_len = sum(c[0].size + gap_samples for c in timeline_chunks) + tail_margin
        duck_env = np.full(total_len, 1.0, dtype=np.float64)
        music_duck_env = np.full(total_len, 1.0, dtype=np.float64)
        speech_mask = np.zeros(total_len, dtype=bool)

        if eff_stereo:
            fg_l = np.zeros(total_len, dtype=np.float64)
            fg_r = np.zeros(total_len, dtype=np.float64)
            amb_l = np.zeros(total_len, dtype=np.float64)
            amb_r = np.zeros(total_len, dtype=np.float64)
            music_regions: list[tuple[int, int, str]] = []
            cursor = 0
            for idx, (clip, amb_url, is_speech, pan, amb_mood, b_style, b_meta) in enumerate(timeline_chunks):
                end = cursor + clip.size
                beat_timings.append(
                    {
                        "beat_id": str(b_meta.get("beat_id") or f"b_{idx + 1:04d}"),
                        "kind": str(b_meta.get("kind") or "balloon"),
                        "page_number": int(b_meta.get("page_number") or 1),
                        "slot_id": str(b_meta.get("slot_id") or "s1"),
                        "panel_id": str(b_meta.get("panel_id") or ""),
                        "speaker": str(b_meta.get("speaker") or ""),
                        "text": str(b_meta.get("text") or b_meta.get("display_text") or ""),
                        "style": b_style,
                        "panel_bbox": list(b_meta.get("panel_bbox") or [0.0, 0.0, 1.0, 1.0]),
                        "pan": round(float(pan), 3),
                        "ambient_mood": amb_mood,
                        "music_theme": str(b_meta.get("music_theme") or eff_music_theme),
                        "start_sec": round(cursor / float(sr), 4),
                        "end_sec": round((end + gap_samples) / float(sr), 4),
                        "speech_end_sec": round(end / float(sr), 4),
                        "duration_sec": round((clip.size + gap_samples) / float(sr), 4),
                    }
                )
                # Constant-power stereo panning law
                theta = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
                gain_l = math.cos(theta)
                gain_r = math.sin(theta)
                fg_l[cursor:end] += clip * gain_l
                fg_r[cursor:end] += clip * gain_r

                if eff_reverb > 0.001 and np.any(clip):
                    wl, wr = _apply_scene_room_reverb(
                        clip,
                        sr,
                        amb_mood,
                        style=b_style,
                        reverb_amount=eff_reverb,
                    )
                    w_end = min(total_len, cursor + wl.size)
                    fg_l[cursor:w_end] += wl[: w_end - cursor]
                    fg_r[cursor:w_end] += wr[: w_end - cursor]

                if is_speech:
                    speech_mask[cursor:end] = True
                    duck_env[cursor:end] = 0.40
                    music_duck_env[cursor:end] = 0.46
                span = min(total_len - cursor, clip.size + gap_samples + (tail_margin if idx == len(timeline_chunks) - 1 else 0))
                if include_ambient and amb_url:
                    if amb_url not in amb_wave_cache:
                        loaded_amb = _load_audio_from_url(amb_url)
                        amb_wave_cache[amb_url] = loaded_amb if loaded_amb is not None else np.zeros(0, dtype=np.float64)
                    amb_src = amb_wave_cache[amb_url]
                    if amb_src.size > 0:
                        # Uncorrelated non-harmonic loop-phase offset prevents 14ms Haas pull & comb filtering
                        decorr_shift = (
                            max(int(0.45 * sr), int(amb_src.size * 0.3713)) % amb_src.size
                            if amb_src.size > int(0.6 * sr)
                            else max(1, int(amb_src.size * 0.43)) % max(1, amb_src.size)
                        )
                        pos_l = (np.arange(span) + cursor) % amb_src.size
                        pos_r = (np.arange(span) + cursor + decorr_shift) % amb_src.size
                        bed_l = amb_src[pos_l] * float(ambient_gain)
                        bed_r = amb_src[pos_r] * float(ambient_gain)
                        prev_url = timeline_chunks[idx - 1][1] if idx > 0 else amb_url
                        if idx > 0 and prev_url != amb_url:
                            xf_out = min(cursor, int(0.05 * sr))
                            if xf_out > 1:
                                fade_out = np.linspace(1.0, 0.0, xf_out)
                                amb_l[cursor - xf_out : cursor] *= fade_out
                                amb_r[cursor - xf_out : cursor] *= fade_out
                            xf = min(span // 4, int(0.05 * sr))
                            if xf > 1:
                                ramp = np.linspace(0.0, 1.0, xf)
                                bed_l[:xf] *= ramp
                                bed_r[:xf] *= ramp
                        amb_l[cursor : cursor + span] += bed_l
                        amb_r[cursor : cursor + span] += bed_r
                if eff_include_music:
                    mus_url = str(b_meta.get("music_bed_url") or "")
                    if mus_url:
                        music_regions.append((cursor, cursor + span, mus_url))
                cursor = end + gap_samples

            mus_l, mus_r, score_transitions = (
                _render_music_track_equal_power(
                    music_regions,
                    total_len,
                    sr,
                    music_gain=float(music_gain),
                    crossfade_sec=score_crossfade_sec,
                    load_stereo=_load_stereo_from_url,
                    music_wave_cache=music_wave_cache,
                )
                if eff_include_music
                else (
                    np.zeros(total_len, dtype=np.float64),
                    np.zeros(total_len, dtype=np.float64),
                    0,
                )
            )

            win = max(1, int(0.14 * sr))
            mix_l = fg_l.copy()
            mix_r = fg_r.copy()
            if include_ambient:
                if win > 1 and total_len > win:
                    padded = np.pad(duck_env, (win // 2, win - 1 - win // 2), mode="edge")
                    csum = np.cumsum(np.insert(padded, 0, 0.0))
                    smooth_duck = (csum[win:] - csum[:-win]) / float(win)
                    mix_l += amb_l * smooth_duck
                    mix_r += amb_r * smooth_duck
                else:
                    mix_l += amb_l * duck_env
                    mix_r += amb_r * duck_env

            ducked_mus_l = np.zeros(total_len, dtype=np.float64)
            ducked_mus_r = np.zeros(total_len, dtype=np.float64)
            if eff_include_music:
                mwin = max(1, int(0.22 * sr))
                if mwin > 1 and total_len > mwin:
                    mpad = np.pad(music_duck_env, (mwin // 2, mwin - 1 - mwin // 2), mode="edge")
                    mcsum = np.cumsum(np.insert(mpad, 0, 0.0))
                    smooth_mduck = (mcsum[mwin:] - mcsum[:-mwin]) / float(mwin)
                    ducked_mus_l = mus_l * smooth_mduck
                    ducked_mus_r = mus_r * smooth_mduck
                else:
                    ducked_mus_l = mus_l * music_duck_env
                    ducked_mus_r = mus_r * music_duck_env

                # Closed-loop score-to-dialogue balance verification & auto-trim
                if auto_balance_music and np.any(speech_mask):
                    dlg_rms = float(
                        np.sqrt(0.5 * (np.mean(fg_l[speech_mask] ** 2) + np.mean(fg_r[speech_mask] ** 2)))
                    )
                    mus_sp_rms = float(
                        np.sqrt(
                            0.5
                            * (
                                np.mean(ducked_mus_l[speech_mask] ** 2)
                                + np.mean(ducked_mus_r[speech_mask] ** 2)
                            )
                        )
                    )
                    if dlg_rms > 1e-5 and mus_sp_rms > 1e-6:
                        ratio_db = 20.0 * math.log10(mus_sp_rms / dlg_rms)
                        if ratio_db < -13.2 or ratio_db > -9.8:
                            target_db = -11.5
                            trim_lin = max(0.35, min(3.5, 10.0 ** ((target_db - ratio_db) / 20.0)))
                            ducked_mus_l *= trim_lin
                            ducked_mus_r *= trim_lin
                            music_auto_trim_db = 20.0 * math.log10(trim_lin)

                mix_l += ducked_mus_l
                mix_r += ducked_mus_r

            # Joint-channel stereo RMS mastering (~-15.0 LUFS ITU-R BS.1770 target) preserving L/R spatial balance
            master_gain = 1.0
            rms = float(np.sqrt(0.5 * (np.mean(mix_l * mix_l) + np.mean(mix_r * mix_r))))
            if rms > 1e-6:
                gain = min(4.5, 0.145 / rms)
                mix_l = mix_l * gain
                mix_r = mix_r * gain
                master_gain *= gain
            peak = float(max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r))))
            if peak > 0.88:
                scale = 0.88 / peak
                mix_l = mix_l * scale
                mix_r = mix_r * scale
                master_gain *= scale
            mix_l = _apply_edge_fades(mix_l, sr, fade_in_sec=0.02, fade_out_sec=0.12)
            mix_r = _apply_edge_fades(mix_r, sr, fade_in_sec=0.02, fade_out_sec=0.12)
            master = np.stack([mix_l, mix_r], axis=1)
            n_frames = int(mix_l.size)
            mix_analysis = analyze_audio_mix(
                master,
                sr,
                speech_mask=speech_mask,
                dialogue_stem=np.stack([fg_l * master_gain, fg_r * master_gain], axis=1),
                music_stem=np.stack([ducked_mus_l * master_gain, ducked_mus_r * master_gain], axis=1)
                if eff_include_music
                else None,
                include_music=eff_include_music,
                music_auto_trim_db=music_auto_trim_db,
            )
        else:
            fg = np.zeros(total_len, dtype=np.float64)
            amb_track = np.zeros(total_len, dtype=np.float64)
            music_regions_m: list[tuple[int, int, str]] = []
            cursor = 0
            for idx, (clip, amb_url, is_speech, pan, amb_mood, b_style, b_meta) in enumerate(timeline_chunks):
                end = cursor + clip.size
                beat_timings.append(
                    {
                        "beat_id": str(b_meta.get("beat_id") or f"b_{idx + 1:04d}"),
                        "kind": str(b_meta.get("kind") or "balloon"),
                        "page_number": int(b_meta.get("page_number") or 1),
                        "slot_id": str(b_meta.get("slot_id") or "s1"),
                        "panel_id": str(b_meta.get("panel_id") or ""),
                        "speaker": str(b_meta.get("speaker") or ""),
                        "text": str(b_meta.get("text") or b_meta.get("display_text") or ""),
                        "style": b_style,
                        "panel_bbox": list(b_meta.get("panel_bbox") or [0.0, 0.0, 1.0, 1.0]),
                        "pan": round(float(pan), 3),
                        "ambient_mood": amb_mood,
                        "music_theme": str(b_meta.get("music_theme") or eff_music_theme),
                        "start_sec": round(cursor / float(sr), 4),
                        "end_sec": round((end + gap_samples) / float(sr), 4),
                        "speech_end_sec": round(end / float(sr), 4),
                        "duration_sec": round((clip.size + gap_samples) / float(sr), 4),
                    }
                )
                fg[cursor:end] += clip
                if eff_reverb > 0.001 and np.any(clip):
                    wl, wr = _apply_scene_room_reverb(
                        clip,
                        sr,
                        amb_mood,
                        style=b_style,
                        reverb_amount=eff_reverb,
                    )
                    wet_m = 0.5 * (wl + wr)
                    w_end = min(total_len, cursor + wet_m.size)
                    fg[cursor:w_end] += wet_m[: w_end - cursor]
                if is_speech:
                    speech_mask[cursor:end] = True
                    duck_env[cursor:end] = 0.40
                    music_duck_env[cursor:end] = 0.46
                span = min(total_len - cursor, clip.size + gap_samples + (tail_margin if idx == len(timeline_chunks) - 1 else 0))
                if include_ambient and amb_url:
                    if amb_url not in amb_wave_cache:
                        loaded_amb = _load_audio_from_url(amb_url)
                        amb_wave_cache[amb_url] = loaded_amb if loaded_amb is not None else np.zeros(0, dtype=np.float64)
                    amb_src = amb_wave_cache[amb_url]
                    if amb_src.size > 0:
                        pos_idx = (np.arange(span) + cursor) % amb_src.size
                        bed_slice = amb_src[pos_idx] * float(ambient_gain)
                        prev_url = timeline_chunks[idx - 1][1] if idx > 0 else amb_url
                        if idx > 0 and prev_url != amb_url:
                            xf_out = min(cursor, int(0.05 * sr))
                            if xf_out > 1:
                                amb_track[cursor - xf_out : cursor] *= np.linspace(1.0, 0.0, xf_out)
                            xf = min(span // 4, int(0.05 * sr))
                            if xf > 1:
                                bed_slice[:xf] *= np.linspace(0.0, 1.0, xf)
                        amb_track[cursor : cursor + span] += bed_slice
                if eff_include_music:
                    mus_url = str(b_meta.get("music_bed_url") or "")
                    if mus_url:
                        music_regions_m.append((cursor, cursor + span, mus_url))
                cursor = end + gap_samples

            if eff_include_music:
                ml_tmp, mr_tmp, score_transitions = _render_music_track_equal_power(
                    music_regions_m,
                    total_len,
                    sr,
                    music_gain=float(music_gain),
                    crossfade_sec=score_crossfade_sec,
                    load_stereo=_load_stereo_from_url,
                    music_wave_cache=music_wave_cache,
                )
                mus_track = 0.5 * (ml_tmp + mr_tmp)
            else:
                mus_track = np.zeros(total_len, dtype=np.float64)

            win = max(1, int(0.14 * sr))
            mixed = fg.copy()
            if include_ambient:
                if win > 1 and total_len > win:
                    padded = np.pad(duck_env, (win // 2, win - 1 - win // 2), mode="edge")
                    csum = np.cumsum(np.insert(padded, 0, 0.0))
                    smooth_duck = (csum[win:] - csum[:-win]) / float(win)
                    mixed += amb_track * smooth_duck
                else:
                    mixed += amb_track * duck_env

            ducked_mus = np.zeros(total_len, dtype=np.float64)
            if eff_include_music:
                mwin = max(1, int(0.22 * sr))
                if mwin > 1 and total_len > mwin:
                    mpad = np.pad(music_duck_env, (mwin // 2, mwin - 1 - mwin // 2), mode="edge")
                    mcsum = np.cumsum(np.insert(mpad, 0, 0.0))
                    smooth_mduck = (mcsum[mwin:] - mcsum[:-mwin]) / float(mwin)
                    ducked_mus = mus_track * smooth_mduck
                else:
                    ducked_mus = mus_track * music_duck_env
                if auto_balance_music and np.any(speech_mask):
                    dlg_rms = float(np.sqrt(np.mean(fg[speech_mask] ** 2)))
                    mus_sp_rms = float(np.sqrt(np.mean(ducked_mus[speech_mask] ** 2)))
                    if dlg_rms > 1e-5 and mus_sp_rms > 1e-6:
                        ratio_db = 20.0 * math.log10(mus_sp_rms / dlg_rms)
                        if ratio_db < -13.2 or ratio_db > -9.8:
                            target_db = -11.5
                            trim_lin = max(0.35, min(3.5, 10.0 ** ((target_db - ratio_db) / 20.0)))
                            ducked_mus *= trim_lin
                            music_auto_trim_db = 20.0 * math.log10(trim_lin)
                mixed += ducked_mus

            pre_rms = float(np.sqrt(np.mean(mixed * mixed)))
            master = _rms_master(mixed, target_rms=0.185, peak_ceiling=0.88, max_gain=4.5)
            post_rms = float(np.sqrt(np.mean(master * master)))
            eff_master_gain = (post_rms / pre_rms) if pre_rms > 1e-9 else 1.0
            master = _apply_edge_fades(master, sr, fade_in_sec=0.02, fade_out_sec=0.12)
            n_frames = int(master.size)
            mix_analysis = analyze_audio_mix(
                master,
                sr,
                speech_mask=speech_mask,
                dialogue_stem=fg * eff_master_gain,
                music_stem=(ducked_mus * eff_master_gain) if eff_include_music else None,
                include_music=eff_include_music,
                music_auto_trim_db=music_auto_trim_db,
            )

    page_suffix = build_page_range_suffix(selected_pages)
    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            out_rel = str(out_path.relative_to(pdir)).replace("\\", "/")
        except ValueError:
            out_rel = str(out_path)
    else:
        out_rel = f"exports/{project.slug}_audio_drama{page_suffix}.wav"
        out_path = exports_dir / f"{project.slug}_audio_drama{page_suffix}.wav"
    _atomic_write_bytes(out_path, _encode_pcm16_wav(master, sample_rate=sr, nchannels=nch))
    ebur128_stats = measure_ffmpeg_ebur128(out_path)
    if ebur128_stats is not None:
        mix_analysis.update(ebur128_stats)
    out_size = int(out_path.stat().st_size) if out_path.is_file() else 0
    dur = round(float(n_frames) / float(sr), 3)
    return {
        "ok": True,
        "slug": project.slug,
        "audio_path": out_rel,
        "audio_url": f"/api/projects/{project.slug}/files/{out_rel}",
        "size_bytes": out_size,
        "duration_sec": dur,
        "beat_count": len(script["beats"]),
        "spoken_count": spoken_count,
        "sfx_count": sfx_count,
        "sample_rate": sr,
        "channels": nch,
        "stereo": eff_stereo,
        "reverb_amount": round(eff_reverb, 3),
        "include_music": eff_include_music,
        "music_gain": round(float(music_gain), 3) if eff_include_music else 0.0,
        "music_theme": eff_music_theme if eff_include_music else None,
        "dynamic_page_scores": bool(dynamic_page_scores),
        "page_music_themes": page_music_themes if eff_include_music else {},
        "score_transitions": score_transitions if eff_include_music else 0,
        "spatial_panned_beats": spatial_panned_beats if eff_stereo else 0,
        "page_numbers": selected_pages,
        "beat_timings": beat_timings,
        "mix_analysis": mix_analysis,
        "warnings": warnings[:20],
    }
