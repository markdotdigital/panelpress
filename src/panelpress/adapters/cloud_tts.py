"""BYO-Cloud & OpenAI-compatible TTS adapters (`openai_tts`, `elevenlabs_tts`, `gemini_tts`).

Supports:
- OpenAI Cloud TTS (`gpt-4o-mini-tts` with acting `instructions`, `tts-1`, `tts-1-hd`)
- Any local OpenAI-compatible TTS server (Kokoro-FastAPI, Chatterbox-TTS-Server,
  Orpheus-FastAPI, mlx-audio, etc.) without requiring an API key on non-OpenAI hosts
- ElevenLabs Cloud TTS (`eleven_multilingual_v2`, `eleven_flash_v2_5`, etc.)
- Google Gemini Native Audio TTS (`gemini-2.5-flash-preview-tts`, `gemini-2.5-pro-preview-tts`)
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
import wave
from typing import Any, ClassVar

import numpy as np

from panelpress.adapters.base import EngineProbeResult
from panelpress.adapters.cloud_image import redact_secret, resolve_secret_env
from panelpress.adapters.kokoro_tts import encode_pcm16_wav
from panelpress.models import EngineConfig

OPENAI_TTS_DEFAULT_ENDPOINT = "https://api.openai.com/v1"
OPENAI_TTS_DEFAULT_MODEL = "gpt-4o-mini-tts"
OPENAI_TTS_DEFAULT_KEY_ENV = "OPENAI_API_KEY"
OPENAI_TTS_SAMPLE_RATE = 24000

ELEVENLABS_TTS_DEFAULT_ENDPOINT = "https://api.elevenlabs.io/v1"
ELEVENLABS_TTS_DEFAULT_MODEL = "eleven_multilingual_v2"
ELEVENLABS_TTS_DEFAULT_KEY_ENV = "ELEVENLABS_API_KEY"
ELEVENLABS_TTS_SAMPLE_RATE = 24000

GEMINI_TTS_DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_TTS_DEFAULT_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_TTS_CATALOG_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
)
GEMINI_TTS_DEFAULT_KEY_ENV = "GEMINI_API_KEY"
GEMINI_TTS_SAMPLE_RATE = 24000

GEMINI_TTS_FEMALE_VOICES: tuple[str, ...] = (
    "Kore",
    "Zephyr",
    "Aoede",
    "Leda",
    "Callirrhoe",
    "Autonoe",
    "Despina",
    "Erinome",
    "Laomedeia",
    "Pulcherrima",
    "Vindemiatrix",
    "Sulafat",
)
GEMINI_TTS_MALE_VOICES: tuple[str, ...] = (
    "Charon",
    "Puck",
    "Fenrir",
    "Orus",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Algenib",
    "Rasalgethi",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Achird",
    "Zubenelgenubi",
    "Sadachbia",
    "Sadaltager",
    "Achernar",
)
GEMINI_TTS_VOICES: tuple[str, ...] = GEMINI_TTS_FEMALE_VOICES + GEMINI_TTS_MALE_VOICES
_GEMINI_VOICE_BY_LOWER: dict[str, str] = {v.lower(): v for v in GEMINI_TTS_VOICES}

OPENAI_VOICES: tuple[str, ...] = (
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "nova",
    "onyx",
    "sage",
    "shimmer",
    "verse",
)
_OPENAI_VOICE_SET = frozenset(OPENAI_VOICES)

CLASSIC_OPENAI_VOICES: tuple[str, ...] = (
    "alloy",
    "echo",
    "fable",
    "onyx",
    "nova",
    "shimmer",
)

KOKORO_COMPAT_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_aoede",
    "af_kore",
    "am_michael",
    "am_fenrir",
    "am_adam",
    "am_eric",
    "am_onyx",
    "bf_emma",
    "bf_isabella",
    "bm_george",
    "bm_lewis",
)
_KOKORO_COMPAT_VOICE_SET = frozenset(KOKORO_COMPAT_VOICES)

# Stable premade ElevenLabs public voice IDs grouped by register/persona.
ELEVENLABS_PREMADE_VOICES: dict[str, str] = {
    "aria": "9BWtsMINqrJLrRacOk9x",
    "roger": "CwhRBWXzGAHq8TQ4Fs17",
    "sarah": "EXAVITQu4vr4xnSDxMaL",
    "laura": "FGY2WhTYpPnrIDTdsKH5",
    "charlie": "IKne3meq5aSn9XLyUdCD",
    "george": "JBFqnCBsd6RMkjVDRZzb",
    "callum": "N2lVS1w4EtoT3dr4eOWO",
    "river": "SAz9YHcvj6GT2YYXdXww",
    "liam": "TX3LPaxmHKxFdv7VOQHJ",
    "charlotte": "XB0fDUnXU5powFXDhCwa",
    "alice": "Xb7hH8MSUJpSbSDYk0k2",
    "matilda": "XrExE9yKIg1WjnnlVkGX",
    "will": "bIHbv24MWmeRgasZH58o",
    "jessica": "cgSgspJ2msm6clMCkdW9",
    "eric": "cjVigY5qzO86Huf0OWal",
    "chris": "iP95p4xoKVk53GoZ742B",
    "brian": "nPczCjzI2devNBz1zQrb",
    "daniel": "onwK4e9ZLuTAKqWW03F9",
    "lily": "pFZP5JQG7iQjIQuC4Bku",
    "bill": "pqHfZKP75CvOlQylNhV4",
}

_EXPLICIT_VOICE_RE = re.compile(r"\bvoice\s*:\s*([A-Za-z0-9_+\-]{2,64})\b", re.IGNORECASE)
_MALE_CUES = (
    "male",
    "man",
    "boy",
    "baritone",
    "bass",
    "tenor",
    "detective",
    "enforcer",
    "commander",
    "captain",
    "father",
    "brother",
    "gentleman",
    "guy",
    "adult man",
)
_FEMALE_CUES = (
    "female",
    "woman",
    "girl",
    "heroine",
    "princess",
    "queen",
    "mother",
    "sister",
    "lady",
    "soprano",
    "alto",
    "adult woman",
)
_YOUNG_CUES = ("young", "teen", "agile", "bright", "energetic", "boy", "girl", "spirited")
_DEEP_CUES = ("deep", "low", "baritone", "commanding", "resonant", "authoritative", "older", "mature", "villain")
_BRITISH_CUES = ("british", "uk ", "london", "english accent", "posh", "aristocrat", "oxford", "victorian")


def _redact_secret(text: str, secret: str | None) -> str:
    msg = str(text or "")
    if secret and len(secret) >= 4:
        msg = msg.replace(secret, "[REDACTED]")
    return msg


def _wav_duration_from_bytes(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate > 0 else 0.0
    except Exception:
        return 0.0


def _repair_streaming_wav_bytes(wav_bytes: bytes) -> bytes:
    """Repair streaming 0xFFFFFFFF RIFF headers and convert IEEE float32 WAV (tag 3) to PCM16."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return wav_bytes
    pos = 12
    fmt_tag = 1
    channels = 1
    sample_rate = OPENAI_TTS_SAMPLE_RATE
    bits_per_sample = 16
    data_offset = -1
    data_size = 0
    while pos + 8 <= len(wav_bytes):
        chunk_id = wav_bytes[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
        if chunk_id == b"fmt " and chunk_size >= 16 and pos + 8 + 16 <= len(wav_bytes):
            fmt_tag, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = (
                struct.unpack_from("<HHIIHH", wav_bytes, pos + 8)
            )
        elif chunk_id == b"data":
            data_offset = pos
            data_size = chunk_size
            break
        if chunk_size >= 0xFFFFFFF0:
            break
        pos += 8 + chunk_size + (chunk_size % 2)
    if data_offset < 0:
        return wav_bytes
    actual_data_len = len(wav_bytes) - (data_offset + 8)
    raw_payload = wav_bytes[data_offset + 8 :]

    # Convert IEEE float32 WAV (tag 3) to canonical 16-bit mono PCM WAV so stdlib `wave` works everywhere.
    if fmt_tag == 3 and bits_per_sample == 32:
        usable = len(raw_payload) - (len(raw_payload) % 4)
        samples = np.frombuffer(raw_payload[:usable], dtype="<f4").astype(np.float32)
        if channels > 1:
            trim = len(samples) - (len(samples) % channels)
            samples = samples[:trim].reshape(-1, channels).mean(axis=1)
        pcm_wav, _ = encode_pcm16_wav(samples, sample_rate)
        return pcm_wav

    expected_riff_len = len(wav_bytes) - 8
    declared_riff_len = struct.unpack_from("<I", wav_bytes, 4)[0]
    if data_size == actual_data_len and declared_riff_len == expected_riff_len:
        return wav_bytes
    buf = bytearray(wav_bytes)
    struct.pack_into("<I", buf, 4, expected_riff_len)
    struct.pack_into("<I", buf, data_offset + 4, actual_data_len)
    return bytes(buf)


def _read_bounded_response(resp: Any, max_bytes: int) -> bytes:
    """Read up to `max_bytes + 1` bytes from an HTTP response (fallback for zero-arg test stubs)."""
    try:
        return resp.read(max_bytes + 1)
    except TypeError:
        return resp.read()


def _pick_by_speaker(candidates: tuple[str, ...], speaker: str) -> str:
    if not candidates:
        return ""
    clean = str(speaker or "").strip().lower()
    if not clean:
        return candidates[0]
    digest = hashlib.sha256(clean.encode("utf-8")).digest()
    return candidates[digest[0] % len(candidates)]


def _is_native_openai_tts(endpoint: str) -> bool:
    raw = str(endpoint or "").strip()
    if not raw:
        return True
    try:
        parsed = urllib.parse.urlparse(raw)
        host = (parsed.hostname or "").lower()
        return parsed.scheme.lower() == "https" and host == "api.openai.com"
    except Exception:
        return False


def _resolve_secret(engine: EngineConfig, default_env: str) -> tuple[str, str | None, bool]:
    env_name = (engine.api_key_env or default_env).strip()
    val = (os.environ.get(env_name) or "").strip() if env_name else ""
    return env_name, (val or None), bool(val)


def _has_cue(text: str, cues: tuple[str, ...]) -> bool:
    return any(re.search(r"\b" + re.escape(tok.strip()) + r"\b", text) for tok in cues)


def select_openai_voice(
    instruct: str,
    *,
    speaker: str = "",
    voice_override: str | None = None,
) -> str:
    """Choose a locked OpenAI voice name using explicit override, cues, and speaker hash."""
    if voice_override and str(voice_override).strip():
        return str(voice_override).strip()
    raw = str(instruct or "")
    m = _EXPLICIT_VOICE_RE.search(raw)
    if m:
        return m.group(1).strip()

    low = raw.lower()
    is_male = _has_cue(low, _MALE_CUES) and not _has_cue(low, _FEMALE_CUES)
    is_female = _has_cue(low, _FEMALE_CUES) and not _has_cue(low, _MALE_CUES)
    is_young = _has_cue(low, _YOUNG_CUES)
    is_deep = _has_cue(low, _DEEP_CUES)
    is_british = _has_cue(low, _BRITISH_CUES)
    is_narrator = _has_cue(low, ("narrator", "storyteller", "audiobook"))

    if is_male:
        if is_british:
            return "fable"
        if is_deep:
            return _pick_by_speaker(("onyx", "ash", "ballad"), speaker)
        if is_young:
            return _pick_by_speaker(("echo", "verse"), speaker)
        return _pick_by_speaker(("ash", "echo", "onyx", "verse", "ballad"), speaker)
    if is_female:
        if is_young:
            return _pick_by_speaker(("nova", "coral", "shimmer"), speaker)
        if is_deep or is_narrator:
            return _pick_by_speaker(("sage", "coral", "alloy"), speaker)
        return _pick_by_speaker(("nova", "coral", "sage", "shimmer", "alloy"), speaker)
    if is_narrator:
        return _pick_by_speaker(("ballad", "fable", "sage", "onyx"), speaker)
    return _pick_by_speaker(OPENAI_VOICES, speaker)


def is_kokoro_compat_engine(engine: EngineConfig | None, model: str | None = None) -> bool:
    """Return True when an OpenAI-compatible TTS engine targets Kokoro voice IDs."""
    if engine is None:
        return False
    extra = engine.extra or {}
    tokens = " ".join(
        str(v or "")
        for v in (
            model,
            engine.default_model,
            engine.id,
            extra.get("voice_preset"),
        )
    ).lower()
    return "kokoro" in tokens


def is_chatterbox_compat_engine(engine: EngineConfig | None, model: str | None = None) -> bool:
    """Return True when an OpenAI-compatible TTS engine targets Chatterbox expressive synthesis."""
    if engine is None:
        return False
    extra = engine.extra or {}
    tokens = " ".join(
        str(v or "")
        for v in (
            model,
            engine.default_model,
            engine.id,
            extra.get("voice_preset"),
        )
    ).lower()
    return "chatterbox" in tokens


def compute_chatterbox_expressive_params(
    style: str = "speech",
    *,
    base_exaggeration: float | None = None,
    base_cfg_weight: float | None = None,
) -> tuple[float, float]:
    """Map comic balloon style + character baseline to Chatterbox (exaggeration, cfg_weight)."""
    exg = float(base_exaggeration if base_exaggeration is not None else 0.5)
    cfg = float(base_cfg_weight if base_cfg_weight is not None else 0.5)
    norm_style = str(style or "speech").strip().lower()
    if norm_style == "shout":
        exg += 0.45
        cfg -= 0.10
    elif norm_style == "whisper":
        exg -= 0.18
        cfg += 0.12
    elif norm_style == "thought":
        exg -= 0.12
        cfg += 0.08
    exg = round(max(0.25, min(2.0, exg)), 2)
    cfg = round(max(0.0, min(1.0, cfg)), 2)
    return exg, cfg


def _select_kokoro_compat_voice(
    instruct: str,
    *,
    speaker: str = "",
    voice_override: str | None = None,
) -> str:
    if voice_override and str(voice_override).strip():
        return str(voice_override).strip()
    raw = str(instruct or "")
    m = _EXPLICIT_VOICE_RE.search(raw)
    if m:
        return m.group(1).strip()

    low = raw.lower()
    is_male = _has_cue(low, _MALE_CUES) and not _has_cue(low, _FEMALE_CUES)
    is_female = _has_cue(low, _FEMALE_CUES) and not _has_cue(low, _MALE_CUES)
    is_young = _has_cue(low, _YOUNG_CUES)
    is_deep = _has_cue(low, _DEEP_CUES)
    is_british = _has_cue(low, _BRITISH_CUES)
    is_narrator = _has_cue(low, ("narrator", "storyteller", "audiobook"))

    if is_male:
        if is_british:
            return _pick_by_speaker(("bm_george", "bm_lewis"), speaker)
        if is_deep:
            return _pick_by_speaker(("bm_george", "am_onyx", "am_fenrir"), speaker)
        if is_young:
            return _pick_by_speaker(("am_michael", "am_eric"), speaker)
        if is_narrator:
            return _pick_by_speaker(("bm_george", "am_adam", "am_onyx"), speaker)
        return _pick_by_speaker(("am_michael", "am_eric", "am_adam", "am_fenrir", "am_onyx"), speaker)
    if is_female:
        if is_british:
            return _pick_by_speaker(("bf_emma", "bf_isabella"), speaker)
        if is_deep or is_narrator:
            return _pick_by_speaker(("af_kore", "af_nicole", "bf_emma"), speaker)
        if is_young:
            return _pick_by_speaker(("af_heart", "af_bella", "af_aoede"), speaker)
        return _pick_by_speaker(("af_heart", "af_bella", "af_aoede", "af_kore", "af_nicole"), speaker)
    if is_narrator:
        return _pick_by_speaker(("bm_george", "af_kore", "am_adam"), speaker)
    return _pick_by_speaker(KOKORO_COMPAT_VOICES, speaker)


def _select_classic_openai_voice(
    instruct: str,
    *,
    speaker: str = "",
    voice_override: str | None = None,
    allowed_voices: tuple[str, ...] | None = None,
) -> str:
    if voice_override and str(voice_override).strip():
        return str(voice_override).strip()
    raw = str(instruct or "")
    m = _EXPLICIT_VOICE_RE.search(raw)
    if m:
        return m.group(1).strip()
    if allowed_voices:
        return _pick_by_speaker(allowed_voices, speaker)

    low = raw.lower()
    is_male = _has_cue(low, _MALE_CUES) and not _has_cue(low, _FEMALE_CUES)
    is_female = _has_cue(low, _FEMALE_CUES) and not _has_cue(low, _MALE_CUES)
    is_young = _has_cue(low, _YOUNG_CUES)
    is_deep = _has_cue(low, _DEEP_CUES)
    is_british = _has_cue(low, _BRITISH_CUES)
    is_narrator = _has_cue(low, ("narrator", "storyteller", "audiobook"))

    if is_male:
        if is_british:
            return "fable"
        if is_deep:
            return _pick_by_speaker(("onyx", "fable"), speaker)
        if is_young:
            return _pick_by_speaker(("echo", "alloy"), speaker)
        return _pick_by_speaker(("onyx", "echo", "fable"), speaker)
    if is_female:
        if is_young:
            return _pick_by_speaker(("nova", "shimmer"), speaker)
        if is_deep or is_narrator:
            return _pick_by_speaker(("alloy", "nova"), speaker)
        return _pick_by_speaker(("nova", "shimmer", "alloy"), speaker)
    if is_narrator:
        return _pick_by_speaker(("fable", "onyx", "alloy"), speaker)
    return _pick_by_speaker(CLASSIC_OPENAI_VOICES, speaker)


def select_openai_compat_voice(
    engine: EngineConfig | None,
    instruct: str,
    *,
    speaker: str = "",
    voice_override: str | None = None,
    model: str | None = None,
    available_voices: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Select a voice ID compatible with native OpenAI, Kokoro-FastAPI, or generic compat servers."""
    if engine is None:
        return select_openai_voice(instruct, speaker=speaker, voice_override=voice_override)
    base = (engine.endpoint or OPENAI_TTS_DEFAULT_ENDPOINT).strip().rstrip("/")
    if _is_native_openai_tts(base):
        return select_openai_voice(instruct, speaker=speaker, voice_override=voice_override)
    raw_voices = available_voices if available_voices else (engine.extra or {}).get("voices")
    probed_voices = (
        tuple(str(v).strip() for v in raw_voices if isinstance(v, str) and str(v).strip())
        if isinstance(raw_voices, (list, tuple))
        else None
    )
    if is_kokoro_compat_engine(engine, model=model):
        chosen = _select_kokoro_compat_voice(instruct, speaker=speaker, voice_override=voice_override)
        # Allow any explicit custom Kokoro blend/voice override; default picks come from pool
        if voice_override or _EXPLICIT_VOICE_RE.search(str(instruct or "")):
            return chosen
        if probed_voices:
            if chosen in probed_voices:
                return chosen
            # Prefer matching gender prefix inside probed list (e.g. Timbre Studio af_*/am_*)
            prefix = chosen[:2] if len(chosen) >= 3 and chosen[2] == "_" else ""
            if prefix:
                same_pfx = tuple(v for v in probed_voices if v.startswith(f"{prefix}_"))
                if same_pfx:
                    return _pick_by_speaker(same_pfx, speaker)
        return chosen if chosen in _KOKORO_COMPAT_VOICE_SET else _pick_by_speaker(KOKORO_COMPAT_VOICES, speaker)
    # Non-Kokoro compat server (e.g. Chatterbox / Orpheus on Timbre Studio): respect gender prefix when available
    if probed_voices and not voice_override and not _EXPLICIT_VOICE_RE.search(str(instruct or "")):
        low = str(instruct or "").lower()
        is_male = _has_cue(low, _MALE_CUES) and not _has_cue(low, _FEMALE_CUES)
        is_female = _has_cue(low, _FEMALE_CUES) and not _has_cue(low, _MALE_CUES)
        if is_male:
            m_pool = tuple(v for v in probed_voices if v.startswith(("am_", "bm_")))
            if m_pool:
                return _pick_by_speaker(m_pool, speaker)
        elif is_female:
            f_pool = tuple(v for v in probed_voices if v.startswith(("af_", "bf_")))
            if f_pool:
                return _pick_by_speaker(f_pool, speaker)
    return _select_classic_openai_voice(
        instruct,
        speaker=speaker,
        voice_override=voice_override,
        allowed_voices=probed_voices or None,
    )


def select_elevenlabs_voice(
    instruct: str,
    *,
    speaker: str = "",
    voice_override: str | None = None,
) -> str:
    """Choose a locked ElevenLabs premade voice ID using explicit override, cues, and speaker hash."""
    if voice_override and str(voice_override).strip():
        cand = str(voice_override).strip()
        return ELEVENLABS_PREMADE_VOICES.get(cand.lower(), cand)
    raw = str(instruct or "")
    m = _EXPLICIT_VOICE_RE.search(raw)
    if m:
        cand = m.group(1).strip()
        return ELEVENLABS_PREMADE_VOICES.get(cand.lower(), cand)

    low = raw.lower()
    is_male = _has_cue(low, _MALE_CUES) and not _has_cue(low, _FEMALE_CUES)
    is_female = _has_cue(low, _FEMALE_CUES) and not _has_cue(low, _MALE_CUES)
    is_young = _has_cue(low, _YOUNG_CUES)
    is_deep = _has_cue(low, _DEEP_CUES)
    is_british = _has_cue(low, _BRITISH_CUES)
    is_narrator = _has_cue(low, ("narrator", "storyteller", "audiobook"))

    if is_male:
        if is_british:
            name = _pick_by_speaker(("george", "daniel"), speaker)
        elif is_deep:
            name = _pick_by_speaker(("brian", "george", "bill", "daniel"), speaker)
        elif is_young:
            name = _pick_by_speaker(("liam", "charlie", "will"), speaker)
        else:
            name = _pick_by_speaker(("eric", "chris", "roger", "liam", "callum"), speaker)
        return ELEVENLABS_PREMADE_VOICES[name]
    if is_female:
        if is_british:
            name = _pick_by_speaker(("alice", "lily", "charlotte"), speaker)
        elif is_young:
            name = _pick_by_speaker(("jessica", "laura", "aria"), speaker)
        else:
            name = _pick_by_speaker(("sarah", "matilda", "aria", "charlotte", "lily"), speaker)
        return ELEVENLABS_PREMADE_VOICES[name]
    if is_narrator:
        name = _pick_by_speaker(("george", "brian", "river", "matilda"), speaker)
        return ELEVENLABS_PREMADE_VOICES[name]
    name = _pick_by_speaker(tuple(ELEVENLABS_PREMADE_VOICES.keys()), speaker)
    return ELEVENLABS_PREMADE_VOICES[name]


def _elevenlabs_voice_settings(style: str, instruct: str) -> dict[str, float]:
    low_style = str(style or "speech").strip().lower()
    low_inst = str(instruct or "").lower()
    if low_style == "shout" or "shout" in low_inst:
        return {"stability": 0.32, "similarity_boost": 0.78, "style": 0.70}
    if low_style == "whisper" or "whisper" in low_inst:
        return {"stability": 0.45, "similarity_boost": 0.80, "style": 0.28}
    if low_style == "thought":
        return {"stability": 0.58, "similarity_boost": 0.82, "style": 0.18}
    return {"stability": 0.50, "similarity_boost": 0.80, "style": 0.35}


def _infer_style_from_instruct(instruct: str) -> str:
    low = str(instruct or "").lower()
    if "shout" in low or "explosive high-energy" in low:
        return "shout"
    if "whisper" in low or "hushed, breathy" in low:
        return "whisper"
    if "internal monologue" in low or "introspective" in low:
        return "thought"
    return "speech"


class OpenAITTSAdapter:
    """OpenAI Cloud TTS (`gpt-4o-mini-tts`) and local OpenAI-compatible HTTP TTS servers."""

    adapter_type: ClassVar[str] = "openai_tts"

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        base = (engine.endpoint or OPENAI_TTS_DEFAULT_ENDPOINT).strip().rstrip("/")
        native_openai = _is_native_openai_tts(base)
        env_name, secret_val, configured = _resolve_secret(engine, OPENAI_TTS_DEFAULT_KEY_ENV)
        default_model = (engine.default_model or OPENAI_TTS_DEFAULT_MODEL).strip()

        if native_openai:
            if not configured:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=self.adapter_type,
                    status="offline",
                    online=False,
                    url=base,
                    protocol="https",
                    active_model=default_model,
                    models=[default_model, "tts-1-hd", "tts-1"],
                    secret_env=env_name,
                    secret_configured=False,
                    error=f"Missing {env_name} in environment for OpenAI TTS.",
                    details={"mode": "openai_tts_cloud", "voices": list(OPENAI_VOICES)},
                )
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=self.adapter_type,
                status="online",
                online=True,
                url=base,
                protocol="https",
                active_model=default_model,
                models=[default_model, "tts-1-hd", "tts-1"],
                secret_env=env_name,
                secret_configured=True,
                details={"mode": "openai_tts_cloud", "voices": list(OPENAI_VOICES)},
            )

        # Local / self-hosted OpenAI-compatible TTS server (Kokoro-FastAPI, Chatterbox, Orpheus, mlx-audio)
        headers: dict[str, str] = {}
        if secret_val:
            headers["Authorization"] = f"Bearer {secret_val}"
        models: list[str] = []
        voices: list[str] = []
        reachable = False
        last_err = ""
        for probe_path in ("/models", "/audio/voices", "/health"):
            url = f"{base}{probe_path}"
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    if 200 <= resp.status < 300:
                        reachable = True
                        raw = resp.read()
                        try:
                            data = json.loads(raw.decode("utf-8"))
                            if probe_path == "/models":
                                items = data.get("data") if isinstance(data, dict) else None
                                if isinstance(items, list):
                                    models = [
                                        str(it.get("id") or "")
                                        for it in items
                                        if isinstance(it, dict) and str(it.get("id") or "").strip()
                                    ]
                            elif probe_path == "/audio/voices":
                                raw_v = data if isinstance(data, list) else (data.get("voices") if isinstance(data, dict) else None)
                                if isinstance(raw_v, list):
                                    voices = [
                                        str(v.get("id") or v.get("name") or "") if isinstance(v, dict) else str(v)
                                        for v in raw_v
                                    ]
                                    voices = [v.strip() for v in voices if v.strip()]
                        except Exception:
                            pass
            except Exception as exc:
                last_err = _redact_secret(str(exc), secret_val)

        if reachable:
            active = default_model or (models[0] if models else "openai-tts-compat")
            details: dict[str, Any] = {"mode": "openai_tts_compat"}
            if voices:
                details["voices"] = voices
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=self.adapter_type,
                status="online",
                online=True,
                url=base,
                protocol=urllib.parse.urlparse(base).scheme or "http",
                active_model=active,
                models=models or [active],
                secret_env=env_name if configured else None,
                secret_configured=configured if configured else None,
                details=details,
            )

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=self.adapter_type,
            status="offline",
            online=False,
            url=base,
            protocol=urllib.parse.urlparse(base).scheme or "http",
            active_model=default_model,
            error=last_err or f"Unable to reach OpenAI-compatible TTS endpoint at {base}.",
            details={"mode": "openai_tts_compat"},
        )

    def synthesize_speech(
        self,
        engine: EngineConfig,
        text: str,
        *,
        model: str | None = None,
        instruct: str = "",
        speaker: str = "",
        voice: str | None = None,
        speed: float = 1.0,
        style: str = "speech",
        exaggeration: float | None = None,
        cfg_weight: float | None = None,
        ref_audio: Any = None,  # noqa: ARG002
        ref_text: str = "",  # noqa: ARG002
        response_format: str = "wav",
        timeout: float = 90.0,
    ) -> dict[str, Any]:
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")
        base = (engine.endpoint or OPENAI_TTS_DEFAULT_ENDPOINT).strip().rstrip("/")
        native_openai = _is_native_openai_tts(base)
        env_name, secret_val, configured = _resolve_secret(engine, OPENAI_TTS_DEFAULT_KEY_ENV)
        if native_openai and not configured:
            raise RuntimeError(f"Missing {env_name} in environment for OpenAI TTS.")

        chosen_model = (model or engine.default_model or OPENAI_TTS_DEFAULT_MODEL).strip()
        chosen_voice = select_openai_compat_voice(
            engine,
            instruct,
            speaker=speaker,
            voice_override=voice,
            model=chosen_model,
        )
        if native_openai and chosen_voice not in _OPENAI_VOICE_SET:
            chosen_voice = select_openai_voice(instruct, speaker=speaker)

        eff_speed = max(0.7, min(1.4, float(speed or 1.0)))
        payload: dict[str, Any] = {
            "model": chosen_model,
            "input": clean_text,
            "voice": chosen_voice,
            "speed": round(eff_speed, 2),
            "response_format": response_format or "wav",
        }
        chatterbox_mode = not native_openai and is_chatterbox_compat_engine(engine, chosen_model)
        eff_exaggeration: float | None = None
        eff_cfg_weight: float | None = None
        if chatterbox_mode:
            eff_style = style if style in {"speech", "whisper", "shout", "thought"} else _infer_style_from_instruct(instruct)
            eff_exaggeration, eff_cfg_weight = compute_chatterbox_expressive_params(
                eff_style,
                base_exaggeration=exaggeration,
                base_cfg_weight=cfg_weight,
            )
            payload["exaggeration"] = eff_exaggeration
            payload["cfg_weight"] = eff_cfg_weight
        clean_instruct = str(instruct or "").strip()
        low_model = chosen_model.lower()
        send_instructions = (
            native_openai and low_model not in {"tts-1", "tts-1-hd"}
        ) or bool((engine.extra or {}).get("send_instructions"))
        if clean_instruct and send_instructions:
            payload["instructions"] = clean_instruct

        headers = {"Content-Type": "application/json"}
        if secret_val:
            headers["Authorization"] = f"Bearer {secret_val}"

        url = f"{base}/audio/speech"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        max_tts_bytes = 25 * 1024 * 1024
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = _read_bounded_response(resp, max_tts_bytes)
        except urllib.error.HTTPError as exc:
            body = _redact_secret(exc.read().decode("utf-8", errors="replace")[:400], secret_val)
            raise RuntimeError(f"OpenAI TTS HTTP {exc.code}: {body}") from exc
        except Exception as exc:
            raise RuntimeError(f"OpenAI TTS request failed: {_redact_secret(str(exc), secret_val)}") from exc
        if len(raw_bytes) > max_tts_bytes:
            raise RuntimeError("OpenAI TTS response exceeded 25 MiB limit.")

        if not raw_bytes or len(raw_bytes) < 44:
            raise RuntimeError("OpenAI TTS returned empty or truncated audio.")
        if raw_bytes[:4] == b"RIFF":
            wav_bytes = _repair_streaming_wav_bytes(raw_bytes)
            dur = _wav_duration_from_bytes(wav_bytes)
        else:
            # Treat unexpected raw stream as 24kHz signed 16-bit mono PCM if even length
            usable = raw_bytes[: len(raw_bytes) - (len(raw_bytes) % 2)]
            samples = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
            wav_bytes, dur = encode_pcm16_wav(samples, OPENAI_TTS_SAMPLE_RATE)

        out_meta: dict[str, Any] = {
            "audio_bytes": wav_bytes,
            "content_type": "audio/wav",
            "duration_sec": dur,
            "model": chosen_model,
            "voice": chosen_voice,
            "mode": "openai_tts_cloud" if native_openai else "openai_tts_compat",
        }
        if eff_exaggeration is not None:
            out_meta["exaggeration"] = eff_exaggeration
        if eff_cfg_weight is not None:
            out_meta["cfg_weight"] = eff_cfg_weight
        return out_meta


class ElevenLabsTTSAdapter:
    """ElevenLabs Cloud TTS adapter returning 24kHz PCM wrapped as RIFF WAV."""

    adapter_type: ClassVar[str] = "elevenlabs_tts"

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        base = (engine.endpoint or ELEVENLABS_TTS_DEFAULT_ENDPOINT).strip().rstrip("/")
        env_name, secret_val, configured = _resolve_secret(engine, ELEVENLABS_TTS_DEFAULT_KEY_ENV)
        default_model = (engine.default_model or ELEVENLABS_TTS_DEFAULT_MODEL).strip()

        if not configured:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=self.adapter_type,
                status="offline",
                online=False,
                url=base,
                protocol="https",
                active_model=default_model,
                models=[default_model, "eleven_flash_v2_5", "eleven_turbo_v2_5"],
                secret_env=env_name,
                secret_configured=False,
                error=f"Missing {env_name} in environment for ElevenLabs TTS.",
                details={"mode": "elevenlabs_tts"},
            )

        models: list[str] = []
        req = urllib.request.Request(
            f"{base}/models",
            headers={"xi-api-key": secret_val or "", "Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if 200 <= resp.status < 300:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, list):
                        models = [
                            str(it.get("model_id") or "")
                            for it in data
                            if isinstance(it, dict) and str(it.get("model_id") or "").strip()
                        ]
        except Exception:
            # Key may be scoped to TTS-only without models_read permission; keep online with default catalog.
            pass

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=self.adapter_type,
            status="online",
            online=True,
            url=base,
            protocol="https",
            active_model=default_model,
            models=models or [default_model, "eleven_flash_v2_5", "eleven_turbo_v2_5"],
            secret_env=env_name,
            secret_configured=True,
            details={"mode": "elevenlabs_tts"},
        )

    def synthesize_speech(
        self,
        engine: EngineConfig,
        text: str,
        *,
        model: str | None = None,
        instruct: str = "",
        voice: str | None = None,
        exaggeration: float | None = None,
        ref_audio: Any = None,  # noqa: ARG002
        ref_text: str = "",  # noqa: ARG002
        response_format: str = "wav",  # noqa: ARG002
        timeout: float = 90.0,
    ) -> dict[str, Any]:
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")
        base = (engine.endpoint or ELEVENLABS_TTS_DEFAULT_ENDPOINT).strip().rstrip("/")
        env_name, secret_val, configured = _resolve_secret(engine, ELEVENLABS_TTS_DEFAULT_KEY_ENV)
        if not configured:
            raise RuntimeError(f"Missing {env_name} in environment for ElevenLabs TTS.")

        chosen_model = (model or engine.default_model or ELEVENLABS_TTS_DEFAULT_MODEL).strip()
        voice_id = select_elevenlabs_voice(instruct, voice_override=voice)
        eff_style = _infer_style_from_instruct(instruct)
        v_settings = dict(_elevenlabs_voice_settings(eff_style, instruct))
        if exaggeration is not None and abs(float(exaggeration) - 0.5) >= 0.01:
            scale = max(0.35, min(2.0, float(exaggeration) / 0.5))
            v_settings["style"] = round(max(0.0, min(1.0, v_settings["style"] * scale)), 2)
        payload = {
            "text": clean_text,
            "model_id": chosen_model,
            "voice_settings": v_settings,
        }
        url = f"{base}/text-to-speech/{urllib.parse.quote(voice_id, safe='')}?output_format=pcm_24000"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": secret_val or "",
                "Content-Type": "application/json",
                "Accept": "application/octet-stream",
            },
            method="POST",
        )
        max_tts_bytes = 25 * 1024 * 1024
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = _read_bounded_response(resp, max_tts_bytes)
        except urllib.error.HTTPError as exc:
            body = _redact_secret(exc.read().decode("utf-8", errors="replace")[:400], secret_val)
            raise RuntimeError(f"ElevenLabs TTS HTTP {exc.code}: {body}") from exc
        except Exception as exc:
            raise RuntimeError(
                f"ElevenLabs TTS request failed: {_redact_secret(str(exc), secret_val)}"
            ) from exc
        if len(raw_bytes) > max_tts_bytes:
            raise RuntimeError("ElevenLabs TTS response exceeded 25 MiB limit.")

        if not raw_bytes or len(raw_bytes) < 64:
            raise RuntimeError("ElevenLabs TTS returned empty or truncated audio.")

        if raw_bytes[:4] == b"RIFF":
            wav_bytes = _repair_streaming_wav_bytes(raw_bytes)
            dur = _wav_duration_from_bytes(wav_bytes)
        else:
            usable = raw_bytes[: len(raw_bytes) - (len(raw_bytes) % 2)]
            samples = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
            wav_bytes, dur = encode_pcm16_wav(samples, ELEVENLABS_TTS_SAMPLE_RATE)

        return {
            "audio_bytes": wav_bytes,
            "content_type": "audio/wav",
            "duration_sec": dur,
            "model": chosen_model,
            "voice": voice_id,
            "mode": "elevenlabs_tts",
        }


def select_gemini_voice(
    instruct: str,
    *,
    speaker: str = "",
    voice_override: str | None = None,
) -> str:
    """Choose a Gemini prebuilt voice name using explicit override, cues, and speaker hash."""
    if voice_override and str(voice_override).strip():
        cand = str(voice_override).strip()
        return _GEMINI_VOICE_BY_LOWER.get(cand.lower(), cand)
    raw = str(instruct or "")
    m = _EXPLICIT_VOICE_RE.search(raw)
    if m:
        cand = m.group(1).strip()
        return _GEMINI_VOICE_BY_LOWER.get(cand.lower(), cand)

    low = raw.lower()
    is_male = _has_cue(low, _MALE_CUES) and not _has_cue(low, _FEMALE_CUES)
    is_female = _has_cue(low, _FEMALE_CUES) and not _has_cue(low, _MALE_CUES)
    is_young = _has_cue(low, _YOUNG_CUES)
    is_deep = _has_cue(low, _DEEP_CUES)
    is_narrator = _has_cue(low, ("narrator", "storyteller", "audiobook"))

    if is_male:
        if is_deep:
            return _pick_by_speaker(("Charon", "Algenib", "Orus", "Gacrux"), speaker)
        if is_young:
            return _pick_by_speaker(("Puck", "Fenrir", "Sadachbia", "Achird"), speaker)
        return _pick_by_speaker(
            ("Charon", "Puck", "Fenrir", "Orus", "Algenib", "Iapetus", "Schedar"),
            speaker,
        )
    if is_female:
        if is_young:
            return _pick_by_speaker(("Zephyr", "Leda", "Aoede", "Laomedeia"), speaker)
        if is_deep or is_narrator:
            return _pick_by_speaker(("Kore", "Sulafat", "Despina", "Autonoe"), speaker)
        return _pick_by_speaker(
            ("Kore", "Zephyr", "Aoede", "Leda", "Despina", "Sulafat"),
            speaker,
        )
    if is_narrator:
        return _pick_by_speaker(("Charon", "Kore", "Schedar", "Sulafat"), speaker)
    return _pick_by_speaker(GEMINI_TTS_VOICES, speaker)


def _time_scale_pcm16_wav(wav_bytes: bytes, speed: float) -> bytes:
    """Deterministic pitch-preserving Hann-windowed WSOLA time-scaling for non-1.0 speech speed."""
    eff = max(0.7, min(1.4, float(speed or 1.0)))
    if abs(eff - 1.0) < 0.03 or not wav_bytes or len(wav_bytes) < 44:
        return wav_bytes
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return wav_bytes
    if sw != 2 or nch != 1 or sr < 8000 or not raw:
        return wav_bytes

    usable = len(raw) - (len(raw) % 2)
    samples = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
    win = max(256, int(round(0.040 * sr)))
    if win % 2 != 0:
        win += 1
    hop_s = win // 2
    if samples.size < win * 2:
        return wav_bytes

    # Periodic Hann window satisfies unity-gain COLA at 50% overlap.
    hann = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(win, dtype=np.float32) / float(win)))).astype(
        np.float32
    )
    hop_a = max(16.0, float(hop_s) * eff)
    tol = max(16, int(round(0.006 * sr)))
    est_frames = max(2, int((samples.size - win) / hop_a) + 2)
    out = np.zeros(est_frames * hop_s + win, dtype=np.float32)
    out[:win] += samples[:win] * hann

    written_end = win
    m = 1
    while True:
        nom = int(round(m * hop_a))
        if nom + win > samples.size:
            break
        out_pos = m * hop_s
        ref = out[out_pos : out_pos + hop_s]
        ref_norm = float(np.linalg.norm(ref))
        best_pos = nom
        if ref_norm > 1e-6:
            lo = max(0, nom - tol)
            hi = min(samples.size - win, nom + tol)
            best_score = -1.0
            for cand in range(lo, hi + 1, 2):
                seg = samples[cand : cand + hop_s]
                denom = ref_norm * float(np.linalg.norm(seg))
                if denom > 1e-6:
                    score = float(np.dot(ref, seg) / denom)
                    if score > best_score:
                        best_score = score
                        best_pos = cand
        out[out_pos : out_pos + win] += samples[best_pos : best_pos + win] * hann
        written_end = out_pos + win
        m += 1

    # Append remaining tail samples smoothly if any
    tail_src = int(round(m * hop_a))
    if tail_src < samples.size and written_end > hop_s:
        tail = samples[tail_src:]
        if tail.size > 0:
            fade = min(hop_s, tail.size)
            out_pos = m * hop_s
            need_len = out_pos + tail.size
            if need_len > out.size:
                out = np.pad(out, (0, need_len - out.size))
            ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
            seg_tail = tail.copy()
            seg_tail[:fade] *= ramp
            out[out_pos : out_pos + tail.size] += seg_tail
            written_end = max(written_end, need_len)

    scaled = np.clip(out[:written_end], -1.0, 1.0)
    wav_out, _ = encode_pcm16_wav(scaled, sr)
    return wav_out


def _gemini_pacing_cue(speed: float) -> str:
    eff = float(speed or 1.0)
    if eff >= 1.12:
        return "speak noticeably brisker with urgent momentum"
    if eff >= 1.03:
        return "speak slightly brisker than normal"
    if eff <= 0.88:
        return "speak slowly, deliberately, and measured"
    if eff <= 0.97:
        return "speak at a slightly unhurried, deliberate pace"
    return ""


def _parse_sample_rate_from_mime(mime_type: str | None, default_rate: int = GEMINI_TTS_SAMPLE_RATE) -> int:
    m = re.search(r"rate\s*=\s*(\d{4,6})", str(mime_type or ""), re.IGNORECASE)
    if m:
        sr = int(m.group(1))
        if 8000 <= sr <= 96000:
            return sr
    return default_rate


def _extract_gemini_audio_part(payload: dict[str, Any]) -> tuple[bytes, str]:
    prompt_fb = payload.get("promptFeedback")
    if isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
        raise RuntimeError(f"Gemini TTS blocked prompt: {prompt_fb.get('blockReason')}")

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise RuntimeError(f"Gemini TTS response missing candidates[0]: {str(payload)[:240]}")

    cand0 = candidates[0]
    content = cand0.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict):
                raw_b64 = str(inline.get("data") or "").strip()
                mime = str(inline.get("mimeType") or inline.get("mime_type") or "audio/pcm").strip()
                if raw_b64:
                    try:
                        decoded = base64.b64decode(raw_b64, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise RuntimeError(f"Invalid base64 audio payload from Gemini TTS: {exc}") from exc
                    if decoded:
                        return decoded, mime

    finish_reason = str(cand0.get("finishReason") or cand0.get("finish_reason") or "").strip()
    if finish_reason and finish_reason.upper() not in {"STOP", "MAX_TOKENS"}:
        raise RuntimeError(f"Gemini TTS stopped with finishReason={finish_reason}")
    raise RuntimeError(f"Gemini TTS response did not include an audio part: {str(cand0)[:240]}")


class GeminiTTSAdapter:
    """Native Google Gemini REST TTS adapter (`gemini-2.5-flash-preview-tts`, `gemini-2.5-pro-preview-tts`)."""

    adapter_type: ClassVar[str] = "gemini_tts"

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        base = (engine.endpoint or GEMINI_TTS_DEFAULT_ENDPOINT).strip().rstrip("/")
        env_name, secret_val, configured = resolve_secret_env(
            engine, (GEMINI_TTS_DEFAULT_KEY_ENV, "GOOGLE_API_KEY")
        )
        eff_env = env_name or GEMINI_TTS_DEFAULT_KEY_ENV
        default_model = (engine.default_model or GEMINI_TTS_DEFAULT_MODEL).strip()
        protocol = urllib.parse.urlparse(base).scheme or "https"

        if not configured or not secret_val:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=self.adapter_type,
                status="offline",
                online=False,
                url=base,
                protocol=protocol,
                active_model=default_model,
                models=list(GEMINI_TTS_CATALOG_MODELS),
                shared_secret_missing=True,
                secret_env=eff_env,
                secret_configured=False,
                error=f"Missing {eff_env} in environment for Gemini TTS.",
                details={"mode": "gemini_tts", "voices": list(GEMINI_TTS_VOICES)},
            )

        req = urllib.request.Request(
            f"{base}/models",
            headers={"x-goog-api-key": secret_val, "Accept": "application/json"},
            method="GET",
        )
        discovered: list[str] = []
        try:
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                if 200 <= resp.status < 300:
                    data = json.loads(_read_bounded_response(resp, 4 * 1024 * 1024).decode("utf-8"))
                    for item in data.get("models") or []:
                        if not isinstance(item, dict):
                            continue
                        clean_name = str(item.get("name") or "").strip().removeprefix("models/").strip()
                        if clean_name and "tts" in clean_name.lower() and clean_name not in discovered:
                            discovered.append(clean_name)
        except urllib.error.HTTPError as exc:
            body = _redact_secret(
                redact_secret(exc.read().decode("utf-8", errors="replace")[:400], secret_val),
                secret_val,
            )
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=self.adapter_type,
                status="offline",
                online=False,
                url=base,
                protocol=protocol,
                active_model=default_model,
                models=[],
                shared_secret_missing=False,
                secret_env=eff_env,
                secret_configured=True,
                error=f"Gemini TTS HTTP {exc.code}: {body}",
                details={"mode": "gemini_tts", "voices": list(GEMINI_TTS_VOICES)},
            )
        except Exception as exc:
            err = _redact_secret(redact_secret(str(exc), secret_val), secret_val)
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=self.adapter_type,
                status="offline",
                online=False,
                url=base,
                protocol=protocol,
                active_model=default_model,
                models=[],
                shared_secret_missing=False,
                secret_env=eff_env,
                secret_configured=True,
                error=f"Gemini TTS probe failed: {err}",
                details={"mode": "gemini_tts", "voices": list(GEMINI_TTS_VOICES)},
            )

        if not discovered:
            discovered = list(GEMINI_TTS_CATALOG_MODELS)
        if default_model and default_model not in discovered:
            discovered.insert(0, default_model)

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=self.adapter_type,
            status="online",
            online=True,
            url=base,
            protocol=protocol,
            active_model=default_model or discovered[0],
            models=discovered,
            shared_secret_missing=False,
            secret_env=eff_env,
            secret_configured=True,
            details={"mode": "gemini_tts", "voices": list(GEMINI_TTS_VOICES)},
        )

    def synthesize_speech(
        self,
        engine: EngineConfig,
        text: str,
        *,
        model: str | None = None,
        instruct: str = "",
        speaker: str = "",
        voice: str | None = None,
        speed: float = 1.0,
        style: str = "speech",
        exaggeration: float | None = None,  # noqa: ARG002
        cfg_weight: float | None = None,  # noqa: ARG002
        ref_audio: Any = None,  # noqa: ARG002
        ref_text: str = "",  # noqa: ARG002
        response_format: str = "wav",  # noqa: ARG002
        timeout: float = 90.0,
    ) -> dict[str, Any]:
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")
        base = (engine.endpoint or GEMINI_TTS_DEFAULT_ENDPOINT).strip().rstrip("/")
        env_name, secret_val, configured = resolve_secret_env(
            engine, (GEMINI_TTS_DEFAULT_KEY_ENV, "GOOGLE_API_KEY")
        )
        eff_env = env_name or GEMINI_TTS_DEFAULT_KEY_ENV
        if not configured or not secret_val:
            raise RuntimeError(f"Missing {eff_env} in environment for Gemini TTS.")

        chosen_model = (model or engine.default_model or GEMINI_TTS_DEFAULT_MODEL).strip()
        if chosen_model.startswith("models/"):
            chosen_model = chosen_model[len("models/") :].strip()
        chosen_voice = select_gemini_voice(instruct, speaker=speaker, voice_override=voice)
        eff_speed = max(0.7, min(1.4, float(speed or 1.0)))

        from panelpress.audio_service import build_expressive_tts_instructions

        acting_dir = build_expressive_tts_instructions(
            instruct,
            text=clean_text,
            style=style,
        ).strip()
        pacing_cue = _gemini_pacing_cue(eff_speed)
        if pacing_cue and pacing_cue.lower() not in acting_dir.lower():
            acting_dir = f"{acting_dir.rstrip('.')}; {pacing_cue}."

        directed_prompt = (
            f"[Acting direction: {acting_dir}]\n"
            f"Speak this line naturally in character (do NOT read the brackets aloud):\n"
            f"{clean_text}"
        )
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": directed_prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": chosen_voice}
                    }
                },
            },
        }

        url = f"{base}/models/{urllib.parse.quote(chosen_model, safe='')}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-goog-api-key": secret_val,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        max_tts_bytes = 25 * 1024 * 1024
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_json = _read_bounded_response(resp, max_tts_bytes)
        except urllib.error.HTTPError as exc:
            body = _redact_secret(
                redact_secret(exc.read().decode("utf-8", errors="replace")[:400], secret_val),
                secret_val,
            )
            raise RuntimeError(f"Gemini TTS HTTP {exc.code}: {body}") from exc
        except Exception as exc:
            err = _redact_secret(redact_secret(str(exc), secret_val), secret_val)
            raise RuntimeError(f"Gemini TTS request failed: {err}") from exc
        if len(raw_json) > max_tts_bytes:
            raise RuntimeError("Gemini TTS response exceeded 25 MiB limit.")

        try:
            parsed = json.loads(raw_json.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Invalid JSON from Gemini TTS: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Gemini TTS returned non-object JSON payload.")

        audio_raw, mime_type = _extract_gemini_audio_part(parsed)
        if len(audio_raw) < 44:
            raise RuntimeError("Gemini TTS returned empty or truncated audio.")

        sample_rate = _parse_sample_rate_from_mime(mime_type, default_rate=GEMINI_TTS_SAMPLE_RATE)
        if audio_raw[:4] == b"RIFF":
            wav_bytes = _repair_streaming_wav_bytes(audio_raw)
        else:
            usable = audio_raw[: len(audio_raw) - (len(audio_raw) % 2)]
            samples = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
            wav_bytes, _ = encode_pcm16_wav(samples, sample_rate)

        wav_bytes = _time_scale_pcm16_wav(wav_bytes, eff_speed)
        dur = _wav_duration_from_bytes(wav_bytes)
        return {
            "audio_bytes": wav_bytes,
            "content_type": "audio/wav",
            "duration_sec": dur,
            "model": chosen_model,
            "voice": chosen_voice,
            "mode": "gemini_tts",
        }
