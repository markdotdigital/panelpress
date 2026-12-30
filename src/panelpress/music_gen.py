"""Google Lyria generative film-score engine (strictly instrumental, loop-seamless stereo WAV).

Calls Google's Gemini Developer API ``v1beta/models/{model}:generateContent`` endpoint
with ``responseModalities: ["AUDIO"]`` using the user's configured ``GEMINI_API_KEY``
(never exposed in logs, errors, or filenames).

Generated tracks are decoded via ffmpeg (or directly parsed if PCM/WAV), folded with a
``1.2s`` overlap-add loop-seam crossfade so browser and WAV/MP4 loops never click or pop,
RMS-normalized to match PanelPress's cinematic underscore calibration (``0.165`` RMS,
peak ceiling ``0.88``), and cached atomically under::

    projects/{slug}/audio/scores/lyria_p{page_number}_{theme}.wav
    projects/{slug}/audio/scores/lyria_theme_{theme}.wav
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

from panelpress.adapters.cloud_image import redact_secret, resolve_secret_env
from panelpress.compositor.video_export import resolve_ffmpeg_binary
from panelpress.score_synth import SCORE_THEMES, normalize_music_theme

LYRIA_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
LYRIA_KEY_ENV = "GEMINI_API_KEY"
LYRIA_DEFAULT_MODEL = "lyria-3-clip-preview"
LYRIA_CATALOG_MODELS: tuple[str, ...] = (
    "lyria-3-clip-preview",
    "lyria-3-pro-preview",
    "lyria-3.5",
    "lyria-4",
)
LYRIA_SAMPLE_RATE = 24000
LYRIA_TARGET_RMS = 0.165
LYRIA_PEAK_CEILING = 0.88
LYRIA_LOOP_CROSSFADE_SEC = 1.2

LYRIA_THEME_PROMPTS: dict[str, str] = {
    "noir_detective": (
        "Strictly instrumental cinematic noir detective film score, no vocals, no singing, no lyrics, no speech. "
        "Warm brooding minor-9th felt piano and Rhodes chords, slow woody upright double bass, muted distant brushed snare "
        "and rain-soaked analog string swell, late-night coastal harbor mystery, seamless atmospheric underscore, ~76 BPM."
    ),
    "art_deco_jazz": (
        "Strictly instrumental 1920s Art Deco gilded jazz lounge film score, no vocals, no singing, no lyrics. "
        "Warm muted trumpet harmonies, lush upright bass walk, brushed jazz drums, velvet Rhodes piano voicings, "
        "sophisticated smoke-filled speakeasy intrigue, smooth loopable underscore, ~92 BPM."
    ),
    "shonen_heroic": (
        "Strictly instrumental heroic adventure orchestral-rock anime film score, no vocals, no choir words, no lyrics. "
        "Driving taiko-and-tom percussion, soaring French horns, warm cello ostinato, crisp electric bass pulse, "
        "determined cinematic momentum, loopable dramatic underscore, ~118 BPM."
    ),
    "cyber_synthwave": (
        "Strictly instrumental widescreen cyberpunk synthwave film score, no vocals, no singing, no lyrics. "
        "Warm analog CS-80 brass pads, deep pulsing bass arpeggio, glassy distant rain synth plucks, subtle gated percussion, "
        "neon midnight rain atmosphere, loopable cinematic underscore, ~102 BPM."
    ),
    "edo_shamisen": (
        "Strictly instrumental Edo-period Japanese cinematic film score, no vocals, no singing, no lyrics. "
        "Expressive plucked shamisen phrases in Japanese In-scale, breathy shakuhachi bamboo flute over warm low taiko "
        "and subtle koto resonance, moonlit rain bridge tension, loopable underscore, ~88 BPM."
    ),
    "whimsical_storybook": (
        "Strictly instrumental whimsical European storybook film score, no vocals, no singing, no lyrics. "
        "Gentle celesta music box chimes, warm pizzicato strings, soft clarinet counter-melody, subtle wooden waltz pulse, "
        "charming coastal sunlit adventure, loopable cinematic underscore, ~92 BPM."
    ),
    "gothic_cathedral": (
        "Strictly instrumental gothic cathedral film score, no vocals, no choir lyrics, no speech. "
        "Deep resonant pipe organ minor chords, mournful solo cello, distant bronze bell harmonics, warm low pedal drone, "
        "solemn candlelit stone abbey atmosphere, loopable cinematic underscore, ~64 BPM."
    ),
    "chiptune_16bit": (
        "Strictly instrumental warm 16-bit SNES/orchestral hybrid RPG adventure score, no vocals, no singing, no lyrics. "
        "Nostalgic warm analog synth harp arpeggios, expressive lead flute-synth melody, punchy warm bassline, "
        "classic cozy dungeon exploration underscore, seamless loop, ~108 BPM."
    ),
    "quiet_melancholy": (
        "Strictly instrumental intimate quiet melancholy film score, no vocals, no singing, no lyrics, no speech. "
        "Warm close-mic felt piano broken chords, soft chamber string ensemble pads, deep gentle acoustic cello sustain, "
        "bittersweet dawn aftermath over calm water, emotionally moving loopable underscore, ~68 BPM."
    ),
    "tense_thriller": (
        "Strictly instrumental tense thriller film score, no vocals, no singing, no lyrics, no speech. "
        "Tight low cello spiccato ostinato, muted heartbeat bass pulse, metallic distant brass swell, delicate clockwork "
        "tick percussion, rising claustrophobic suspense inside a storm-lashed tower, loopable underscore, ~108 BPM."
    ),
}

_SAFE_THEME_RE = re.compile(r"[^a-z0-9_]+")
_RATE_RE = re.compile(r"rate=(\d{4,6})", re.IGNORECASE)
_CHANNELS_RE = re.compile(r"channels=(\d)", re.IGNORECASE)


class LyriaUnavailableError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or Lyria cannot be invoked."""


class LyriaGenerationError(RuntimeError):
    """Raised when a Lyria API call fails or returns unusable audio."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


def is_lyria_configured(config_manager: Any = None) -> bool:
    """Return True if a non-empty GEMINI_API_KEY is available in the environment / config."""
    key = _resolve_gemini_api_key(config_manager)
    return bool(key)


def _resolve_gemini_api_key(config_manager: Any = None) -> str:
    env_key = str(os.environ.get(LYRIA_KEY_ENV) or "").strip()
    if env_key:
        return env_key
    if config_manager is not None:
        try:
            cfg = config_manager.load()
            for eng in getattr(cfg, "engines", ()) or ():
                if eng.adapter in {"gemini_tts", "gemini_image"}:
                    _, secret_val, configured = resolve_secret_env(eng, (LYRIA_KEY_ENV,))
                    if configured and secret_val:
                        return str(secret_val).strip()
        except Exception:
            pass
    return ""


def validate_lyria_model(model: str | None) -> str:
    clean = str(model or LYRIA_DEFAULT_MODEL).strip()
    if clean.startswith("models/"):
        clean = clean[len("models/") :]
    if clean not in LYRIA_CATALOG_MODELS:
        raise ValueError(
            f"Unsupported Lyria model {model!r}; choose one of: {', '.join(LYRIA_CATALOG_MODELS)}"
        )
    return clean


def _lyria_rel_path(theme: str, page_number: int | None = None) -> str:
    norm = normalize_music_theme(theme) or "noir_detective"
    safe_theme = _SAFE_THEME_RE.sub("_", norm).strip("_") or "noir_detective"
    if page_number is not None and int(page_number) >= 1:
        return f"audio/scores/lyria_p{int(page_number):02d}_{safe_theme}.wav"
    return f"audio/scores/lyria_theme_{safe_theme}.wav"


def find_cached_lyria_score(
    project_slug: str,
    project_dir: Path,
    theme: str,
    *,
    page_number: int | None = None,
) -> dict[str, Any] | None:
    """Return metadata for a cached Lyria score WAV (page-specific first, then theme-wide)."""
    norm = normalize_music_theme(theme) or "noir_detective"
    candidates: list[str] = []
    if page_number is not None and int(page_number) >= 1:
        candidates.append(_lyria_rel_path(norm, page_number=int(page_number)))
    candidates.append(_lyria_rel_path(norm, page_number=None))

    for rel in candidates:
        wav_path = project_dir / rel
        if wav_path.is_file() and wav_path.stat().st_size >= 44:
            dur = 0.0
            try:
                with wave.open(str(wav_path), "rb") as wf:
                    if wf.getframerate() > 0:
                        dur = round(wf.getnframes() / float(wf.getframerate()), 3)
            except Exception:
                continue
            model_name = LYRIA_DEFAULT_MODEL
            meta_path = wav_path.with_suffix(".json")
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and meta.get("model"):
                        model_name = str(meta["model"])
                except Exception:
                    pass
            return {
                "cache_key": rel,
                "rel_path": rel,
                "theme": norm,
                "audio_url": f"/api/projects/{project_slug}/files/{rel}",
                "duration_sec": dur,
                "cached": True,
                "model": model_name,
                "source": "lyria",
            }
    return None


def build_lyria_prompt(
    theme: str,
    *,
    title: str = "",
    scene_header: str = "",
    style_preset: str | None = None,
    custom_prompt: str | None = None,
) -> str:
    """Build a tightly-grounded, strictly instrumental film-score prompt for Lyria."""
    if custom_prompt and str(custom_prompt).strip():
        base = str(custom_prompt).strip()
        if "no vocals" not in base.lower():
            base = f"Strictly instrumental film score, no vocals, no singing, no lyrics. {base}"
        return base[:900]

    norm = normalize_music_theme(theme) or "noir_detective"
    base = LYRIA_THEME_PROMPTS.get(norm, LYRIA_THEME_PROMPTS["noir_detective"])
    extras: list[str] = []
    if style_preset:
        extras.append(f"Visual mood: {str(style_preset).replace('_', ' ')}")
    if scene_header:
        clean_hdr = re.sub(r"\s+", " ", str(scene_header)).strip()[:100]
        if clean_hdr and clean_hdr.upper() not in {"FRONT COVER", "BACK COVER", "BACK COVER DOSSIER"}:
            extras.append(f"Scene: {clean_hdr}")
    if title:
        extras.append(f"Story tone: {str(title).strip()[:80]}")
    if extras:
        return f"{base} {' '.join(extras)}."[:900]
    return base


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".lyria_", suffix=dest.suffix, dir=str(dest.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _decode_audio_to_stereo_float(
    audio_bytes: bytes,
    mime_type: str,
    *,
    target_sr: int = LYRIA_SAMPLE_RATE,
) -> np.ndarray:
    """Decode arbitrary audio bytes (MP3, WAV, OGG, FLAC, or audio/L16 PCM) to float64 `(n, 2)`."""
    if not audio_bytes:
        raise LyriaGenerationError("Lyria returned empty audio payload")

    low_mime = str(mime_type or "").lower()
    if "audio/l16" in low_mime or "audio/pcm" in low_mime:
        rate_m = _RATE_RE.search(low_mime)
        ch_m = _CHANNELS_RE.search(low_mime)
        in_sr = int(rate_m.group(1)) if rate_m else target_sr
        in_ch = max(1, min(2, int(ch_m.group(1)) if ch_m else 1))
        usable = (len(audio_bytes) // (2 * in_ch)) * (2 * in_ch)
        if usable <= 0:
            raise LyriaGenerationError("Lyria returned truncated PCM16 audio payload")
        arr = np.frombuffer(audio_bytes[:usable], dtype="<i2").astype(np.float64) / 32768.0
        if in_ch == 2:
            stereo = arr.reshape(-1, 2)
        else:
            stereo = np.column_stack([arr, arr])
        if in_sr != target_sr and stereo.shape[0] > 1:
            new_n = max(1, int(round(stereo.shape[0] * (target_sr / float(in_sr)))))
            old_x = np.linspace(0.0, 1.0, stereo.shape[0])
            new_x = np.linspace(0.0, 1.0, new_n)
            stereo = np.column_stack(
                [np.interp(new_x, old_x, stereo[:, 0]), np.interp(new_x, old_x, stereo[:, 1])]
            )
        return stereo

    if "audio/wav" in low_mime or "audio/x-wav" in low_mime or audio_bytes[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                in_sr = wf.getframerate()
                in_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2 and in_sr > 0 and raw:
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
                if in_ch >= 2:
                    stereo = arr.reshape(-1, in_ch)[:, :2]
                else:
                    stereo = np.column_stack([arr, arr])
                if in_sr != target_sr and stereo.shape[0] > 1:
                    new_n = max(1, int(round(stereo.shape[0] * (target_sr / float(in_sr)))))
                    old_x = np.linspace(0.0, 1.0, stereo.shape[0])
                    new_x = np.linspace(0.0, 1.0, new_n)
                    stereo = np.column_stack(
                        [np.interp(new_x, old_x, stereo[:, 0]), np.interp(new_x, old_x, stereo[:, 1])]
                    )
                return stereo
        except Exception:
            pass

    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin:
        raise LyriaGenerationError(f"ffmpeg is required to decode Lyria audio MIME {mime_type!r}")

    suffix = ".mp3"
    if "ogg" in low_mime:
        suffix = ".ogg"
    elif "flac" in low_mime:
        suffix = ".flac"
    elif "wav" in low_mime:
        suffix = ".wav"
    elif "mp4" in low_mime or "m4a" in low_mime or "aac" in low_mime:
        suffix = ".m4a"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(audio_bytes)
        in_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-i",
                str(in_path),
                "-ac",
                "2",
                "-ar",
                str(target_sr),
                "-f",
                "s16le",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            err_tail = proc.stderr.decode("utf-8", errors="replace")[-240:]
            raise LyriaGenerationError(f"ffmpeg decode failed for Lyria audio ({suffix}): {err_tail}")
        usable = (len(proc.stdout) // 4) * 4
        if usable <= 0:
            raise LyriaGenerationError("Decoded Lyria PCM payload is empty")
        return (np.frombuffer(proc.stdout[:usable], dtype="<i2").astype(np.float64) / 32768.0).reshape(-1, 2)
    finally:
        in_path.unlink(missing_ok=True)


def master_loopable_score_wav(
    stereo: np.ndarray,
    *,
    sample_rate: int = LYRIA_SAMPLE_RATE,
    crossfade_sec: float = LYRIA_LOOP_CROSSFADE_SEC,
    target_rms: float = LYRIA_TARGET_RMS,
    peak_ceiling: float = LYRIA_PEAK_CEILING,
) -> tuple[bytes, dict[str, Any]]:
    """Fold tail into head for a seamless loop, normalize RMS, cap peak, and encode PCM16 WAV."""
    if stereo.ndim != 2 or stereo.shape[1] != 2 or stereo.shape[0] == 0:
        raise LyriaGenerationError("Expected non-empty stereo `(n, 2)` audio buffer")

    buf = np.nan_to_num(stereo.astype(np.float64, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    # Remove per-channel DC offset
    buf -= np.mean(buf, axis=0, keepdims=True)

    # Gentle > 10 kHz safety? Keep full lush Lyria bandwidth; trim leading/trailing dead silence (< -50 dBFS)
    env = np.max(np.abs(buf), axis=1)
    active = np.flatnonzero(env > 0.003)
    if active.size > sample_rate:
        buf = buf[int(active[0]) : int(active[-1]) + 1].copy()

    # Overlap-add equal-power loop-seam fold (last `xf` samples folded into first `xf` samples)
    xf = int(round(max(0.0, float(crossfade_sec)) * sample_rate))
    if xf >= 16 and buf.shape[0] > xf * 3:
        angle = np.linspace(0.0, math.pi * 0.5, xf, dtype=np.float64)[:, None]
        fade_in = np.sin(angle)
        fade_out = np.cos(angle)
        head = buf[:xf]
        tail = buf[-xf:]
        body = buf[xf:-xf]
        seam = head * fade_in + tail * fade_out
        buf = np.vstack([seam, body])

    rms = float(np.sqrt(np.mean(buf * buf)))
    if rms > 1e-7:
        gain = min(8.0, float(target_rms) / rms)
        buf *= gain

    peak = float(np.max(np.abs(buf)))
    if peak > peak_ceiling:
        buf *= float(peak_ceiling) / peak

    # Soft safety clamp and PCM16 encode
    pcm = np.clip(np.round(buf * 32767.0), -32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())

    final_rms = float(np.sqrt(np.mean(buf * buf)))
    final_peak = float(np.max(np.abs(buf)))
    dur_sec = round(buf.shape[0] / float(sample_rate), 3)
    metrics = {
        "duration_sec": dur_sec,
        "sample_rate": int(sample_rate),
        "rms": round(final_rms, 4),
        "rms_dbfs": round(20.0 * math.log10(max(1e-7, final_rms)), 2),
        "peak": round(final_peak, 4),
        "peak_dbfs": round(20.0 * math.log10(max(1e-7, final_peak)), 2),
    }
    return out.getvalue(), metrics


def _extract_audio_part(resp_json: dict[str, Any]) -> tuple[bytes, str]:
    """Extract first inline audio payload `(bytes, mime_type)` from a Gemini generateContent response."""
    for cand in resp_json.get("candidates") or []:
        content = cand.get("content") if isinstance(cand, dict) else None
        for part in (content or {}).get("parts") or []:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if not isinstance(inline, dict):
                continue
            mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
            raw_b64 = inline.get("data")
            if raw_b64 and ("audio" in mime.lower() or not mime):
                try:
                    return base64.b64decode(str(raw_b64)), mime or "audio/mpeg"
                except Exception as exc:
                    raise LyriaGenerationError(f"Failed to base64-decode Lyria audio part: {exc}") from exc
    # Also support Interactions-style top-level outputs if returned
    for out in resp_json.get("outputs") or []:
        if not isinstance(out, dict):
            continue
        if out.get("type") == "audio" and out.get("data"):
            mime = str(out.get("mime_type") or out.get("mimeType") or "audio/mpeg")
            return base64.b64decode(str(out["data"])), mime
    raise LyriaGenerationError("Lyria API returned no inline audio data in response")


def generate_lyria_score_bytes(
    prompt: str,
    *,
    model: str = LYRIA_DEFAULT_MODEL,
    api_key: str,
    timeout_sec: float = 120.0,
) -> tuple[bytes, str, dict[str, Any]]:
    """Call Google Lyria v1beta generateContent and return `(raw_audio_bytes, mime_type, meta)`."""
    clean_model = validate_lyria_model(model)
    clean_key = str(api_key or "").strip()
    if not clean_key:
        raise LyriaUnavailableError(f"{LYRIA_KEY_ENV} is not configured")

    url = f"{LYRIA_API_BASE}/models/{urllib.parse.quote(clean_model, safe='-_.')}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": str(prompt).strip()}]}],
        "generationConfig": {"responseModalities": ["AUDIO"]},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": clean_key,
        },
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=float(timeout_sec)) as resp:
            raw_body = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        safe_body = redact_secret(body[:320], clean_key)
        raise LyriaGenerationError(f"Lyria {clean_model} HTTP {exc.code}: {safe_body}") from exc
    except Exception as exc:
        safe_msg = redact_secret(str(exc), clean_key)
        raise LyriaGenerationError(f"Lyria {clean_model} request failed: {safe_msg}") from exc

    try:
        data = json.loads(raw_body.decode("utf-8"))
    except Exception as exc:
        raise LyriaGenerationError(f"Lyria {clean_model} returned invalid JSON") from exc

    audio_bytes, mime_type = _extract_audio_part(data)
    meta = {
        "model": clean_model,
        "mime_type": mime_type,
        "raw_bytes": len(audio_bytes),
        "prompt_sha1": hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12],
    }
    return audio_bytes, mime_type, meta


def generate_project_lyria_score(
    project_slug: str,
    project_dir: Path,
    theme: str,
    *,
    page_number: int | None = None,
    model: str = LYRIA_DEFAULT_MODEL,
    title: str = "",
    scene_header: str = "",
    style_preset: str | None = None,
    custom_prompt: str | None = None,
    force: bool = False,
    config_manager: Any = None,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Generate (or reuse cached) loop-seamless stereo Lyria score WAV for a project theme/page."""
    norm_theme = normalize_music_theme(theme) or "noir_detective"
    clean_model = validate_lyria_model(model)
    rel = _lyria_rel_path(norm_theme, page_number=page_number)
    target = project_dir / rel
    meta_path = target.with_suffix(".json")

    if not force and target.is_file() and target.stat().st_size >= 44:
        cached = find_cached_lyria_score(project_slug, project_dir, norm_theme, page_number=page_number)
        if cached is not None:
            return {
                "ok": True,
                "page_number": page_number,
                "theme": norm_theme,
                "rel_path": cached["rel_path"],
                "audio_url": cached["audio_url"],
                "duration_sec": cached["duration_sec"],
                "cached": True,
                "model": cached["model"],
                "source": "lyria",
            }

    api_key = _resolve_gemini_api_key(config_manager)
    if not api_key:
        raise LyriaUnavailableError(
            f"{LYRIA_KEY_ENV} is not configured; set {LYRIA_KEY_ENV} to compose Google Lyria film scores."
        )

    prompt = build_lyria_prompt(
        norm_theme,
        title=title,
        scene_header=scene_header,
        style_preset=style_preset,
        custom_prompt=custom_prompt,
    )
    raw_audio, mime_type, raw_meta = generate_lyria_score_bytes(
        prompt,
        model=clean_model,
        api_key=api_key,
        timeout_sec=timeout_sec,
    )
    stereo = _decode_audio_to_stereo_float(raw_audio, mime_type, target_sr=LYRIA_SAMPLE_RATE)
    wav_bytes, master_metrics = master_loopable_score_wav(stereo, sample_rate=LYRIA_SAMPLE_RATE)

    _atomic_write_bytes(target, wav_bytes)
    sidecar = {
        "model": clean_model,
        "theme": norm_theme,
        "page_number": page_number,
        "prompt": prompt,
        "mime_type": mime_type,
        "raw_bytes": raw_meta["raw_bytes"],
        **master_metrics,
    }
    _atomic_write_bytes(meta_path, json.dumps(sidecar, indent=2).encode("utf-8"))

    return {
        "ok": True,
        "page_number": page_number,
        "theme": norm_theme,
        "rel_path": rel,
        "audio_url": f"/api/projects/{project_slug}/files/{rel}",
        "duration_sec": master_metrics["duration_sec"],
        "cached": False,
        "model": clean_model,
        "source": "lyria",
        "rms_dbfs": master_metrics["rms_dbfs"],
        "peak_dbfs": master_metrics["peak_dbfs"],
    }


__all__ = [
    "LYRIA_API_BASE",
    "LYRIA_CATALOG_MODELS",
    "LYRIA_DEFAULT_MODEL",
    "LYRIA_KEY_ENV",
    "LYRIA_LOOP_CROSSFADE_SEC",
    "LYRIA_PEAK_CEILING",
    "LYRIA_SAMPLE_RATE",
    "LYRIA_TARGET_RMS",
    "LYRIA_THEME_PROMPTS",
    "SCORE_THEMES",
    "LyriaGenerationError",
    "LyriaUnavailableError",
    "build_lyria_prompt",
    "find_cached_lyria_score",
    "generate_lyria_score_bytes",
    "generate_project_lyria_score",
    "is_lyria_configured",
    "master_loopable_score_wav",
    "validate_lyria_model",
]
