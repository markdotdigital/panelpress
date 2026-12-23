"""BYO-Cloud & OpenAI-compatible TTS adapters (`openai_tts`, `elevenlabs_tts`).

Supports:
- OpenAI Cloud TTS (`gpt-4o-mini-tts` with acting `instructions`, `tts-1`, `tts-1-hd`)
- Any local OpenAI-compatible TTS server (Kokoro-FastAPI, Chatterbox-TTS-Server,
  Orpheus-FastAPI, mlx-audio, etc.) without requiring an API key on non-OpenAI hosts
- ElevenLabs Cloud TTS (`eleven_multilingual_v2`, `eleven_flash_v2_5`, etc.)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import wave
from typing import Any, ClassVar

import numpy as np

from panelpress.adapters.base import EngineProbeResult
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

_EXPLICIT_VOICE_RE = re.compile(r"\bvoice\s*:\s*([A-Za-z0-9_-]{2,64})\b", re.IGNORECASE)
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


def _pick_by_speaker(candidates: tuple[str, ...], speaker: str) -> str:
    if not candidates:
        return ""
    clean = str(speaker or "").strip().lower()
    if not clean:
        return candidates[0]
    digest = hashlib.sha256(clean.encode("utf-8")).digest()
    return candidates[digest[0] % len(candidates)]


def _is_native_openai_tts(endpoint: str) -> bool:
    raw = str(endpoint or "").strip().lower()
    if not raw:
        return True
    try:
        host = (urllib.parse.urlparse(raw).hostname or "").lower()
    except Exception:
        host = ""
    return host == "api.openai.com" or "api.openai.com" in raw


def _resolve_secret(engine: EngineConfig, default_env: str) -> tuple[str, str | None, bool]:
    env_name = (engine.api_key_env or default_env).strip()
    val = (os.environ.get(env_name) or "").strip() if env_name else ""
    return env_name, (val or None), bool(val)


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

    low = f" {raw.lower()} "
    is_male = any(tok in low for tok in _MALE_CUES) and not any(tok in low for tok in _FEMALE_CUES)
    is_female = any(tok in low for tok in _FEMALE_CUES) and not any(tok in low for tok in _MALE_CUES)
    is_young = any(tok in low for tok in _YOUNG_CUES)
    is_deep = any(tok in low for tok in _DEEP_CUES)
    is_british = any(tok in low for tok in _BRITISH_CUES)
    is_narrator = any(tok in low for tok in ("narrator", "storyteller", "audiobook"))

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

    low = f" {raw.lower()} "
    is_male = any(tok in low for tok in _MALE_CUES) and not any(tok in low for tok in _FEMALE_CUES)
    is_female = any(tok in low for tok in _FEMALE_CUES) and not any(tok in low for tok in _MALE_CUES)
    is_young = any(tok in low for tok in _YOUNG_CUES)
    is_deep = any(tok in low for tok in _DEEP_CUES)
    is_british = any(tok in low for tok in _BRITISH_CUES)
    is_narrator = any(tok in low for tok in ("narrator", "storyteller", "audiobook"))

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
        last_err = ""
        for probe_path in ("/models", "/health"):
            url = f"{base}{probe_path}"
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    if 200 <= resp.status < 300:
                        raw = resp.read()
                        try:
                            data = json.loads(raw.decode("utf-8"))
                            items = data.get("data") if isinstance(data, dict) else None
                            if isinstance(items, list):
                                models = [
                                    str(it.get("id") or "")
                                    for it in items
                                    if isinstance(it, dict) and str(it.get("id") or "").strip()
                                ]
                        except Exception:
                            pass
                        active = default_model or (models[0] if models else "openai-tts-compat")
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
                            details={"mode": "openai_tts_compat"},
                        )
            except Exception as exc:
                last_err = _redact_secret(str(exc), secret_val)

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
        voice: str | None = None,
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
        chosen_voice = select_openai_voice(instruct, voice_override=voice)
        if native_openai and chosen_voice not in _OPENAI_VOICE_SET:
            chosen_voice = select_openai_voice(instruct)

        payload: dict[str, Any] = {
            "model": chosen_model,
            "input": clean_text,
            "voice": chosen_voice,
            "response_format": response_format or "wav",
        }
        clean_instruct = str(instruct or "").strip()
        if clean_instruct and chosen_model.lower() not in {"tts-1", "tts-1-hd"}:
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
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            body = _redact_secret(exc.read().decode("utf-8", errors="replace")[:400], secret_val)
            raise RuntimeError(f"OpenAI TTS HTTP {exc.code}: {body}") from exc
        except Exception as exc:
            raise RuntimeError(f"OpenAI TTS request failed: {_redact_secret(str(exc), secret_val)}") from exc

        if not raw_bytes or len(raw_bytes) < 44:
            raise RuntimeError("OpenAI TTS returned empty or truncated audio.")
        if raw_bytes[:4] == b"RIFF":
            wav_bytes = raw_bytes
            dur = _wav_duration_from_bytes(wav_bytes)
        else:
            # Treat unexpected raw stream as 24kHz signed 16-bit mono PCM if even length
            usable = raw_bytes[: len(raw_bytes) - (len(raw_bytes) % 2)]
            samples = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
            wav_bytes, dur = encode_pcm16_wav(samples, OPENAI_TTS_SAMPLE_RATE)

        return {
            "audio_bytes": wav_bytes,
            "content_type": "audio/wav",
            "duration_sec": dur,
            "model": chosen_model,
            "voice": chosen_voice,
            "mode": "openai_tts_cloud" if native_openai else "openai_tts_compat",
        }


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
        payload = {
            "text": clean_text,
            "model_id": chosen_model,
            "voice_settings": _elevenlabs_voice_settings(eff_style, instruct),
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
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            body = _redact_secret(exc.read().decode("utf-8", errors="replace")[:400], secret_val)
            raise RuntimeError(f"ElevenLabs TTS HTTP {exc.code}: {body}") from exc
        except Exception as exc:
            raise RuntimeError(
                f"ElevenLabs TTS request failed: {_redact_secret(str(exc), secret_val)}"
            ) from exc

        if not raw_bytes or len(raw_bytes) < 64:
            raise RuntimeError("ElevenLabs TTS returned empty or truncated audio.")

        if raw_bytes[:4] == b"RIFF":
            wav_bytes = raw_bytes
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
