"""Apache-2.0 Kokoro-82M local CPU/GPU and OpenAI-compatible HTTP sidecar TTS adapter."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from panelpress.adapters.base import EngineProbeResult
from panelpress.models import EngineConfig

KOKORO_DEFAULT_MODEL = "kokoro-82m"
KOKORO_LOCAL_ENDPOINT = "local://kokoro-82m"
KOKORO_SAMPLE_RATE = 24000

KOKORO_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sky",
    "bf_emma",
    "bf_isabella",
    "am_adam",
    "am_michael",
    "am_onyx",
    "bm_george",
    "bm_lewis",
)
_KOKORO_VOICE_SET = frozenset(KOKORO_VOICES)

_EXPLICIT_VOICE_PREFIX_RE = re.compile(r"\bvoice\s*:\s*([a-z]{2}_[a-z0-9_]+)\b", re.IGNORECASE)
_VOICE_TOKEN_RE = re.compile(r"\b([ab][fm]_[a-z0-9_]+)\b", re.IGNORECASE)

_BRITISH_TOKENS = (
    "british",
    "uk ",
    " uk",
    "london",
    "english accent",
    "posh",
    "aristocrat",
    "lord ",
    "lady ",
    "oxford",
    "victorian",
    "butler",
    "england",
)
_MALE_TOKENS = (
    "male",
    "man",
    "boy",
    "baritone",
    "bass",
    "tenor",
    "gruff",
    "gravelly",
    "raspy",
    "deep ",
    "husky",
    "detective",
    "mob boss",
    "don ",
    "commander",
    "captain",
    "professor",
    "father",
    "brother",
    "gentleman",
    "butler",
    "goblin",
    "monster",
    "he ",
    "his ",
    "mr.",
    "mr ",
)
_FEMALE_TOKENS = (
    "female",
    "woman",
    "girl",
    "heroine",
    "princess",
    "queen",
    "sister",
    "mother",
    "lady ",
    "soprano",
    "alto",
    "she ",
    "her ",
    "ms.",
    "mrs.",
)


def _is_module_available(module_name: str) -> bool:
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _candidate_onnx_dirs(engine: EngineConfig | None = None) -> list[Path]:
    dirs: list[Path] = []
    if engine is not None:
        raw_extra = str(engine.extra.get("model_path") or "").strip()
        if raw_extra:
            p = Path(raw_extra).expanduser()
            dirs.append(p if p.is_dir() else p.parent)
    env_path = (os.environ.get("PANELPRESS_KOKORO_MODEL_PATH") or "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        dirs.append(p if p.is_dir() else p.parent)
    home = Path.home()
    dirs.extend(
        [
            home / ".cache" / "panelpress" / "kokoro",
            home / ".cache" / "kokoro-onnx",
        ]
    )
    return dirs


def _find_kokoro_onnx_paths(engine: EngineConfig | None = None) -> tuple[Path | None, Path | None]:
    explicit_model: Path | None = None
    explicit_voices: Path | None = None
    if engine is not None:
        mp = str(engine.extra.get("model_path") or "").strip()
        vp = str(engine.extra.get("voices_path") or "").strip()
        if mp:
            explicit_model = Path(mp).expanduser()
        if vp:
            explicit_voices = Path(vp).expanduser()
    if explicit_model is None:
        env_mp = (os.environ.get("PANELPRESS_KOKORO_MODEL_PATH") or "").strip()
        if env_mp:
            explicit_model = Path(env_mp).expanduser()
    if explicit_voices is None:
        env_vp = (os.environ.get("PANELPRESS_KOKORO_VOICES_PATH") or "").strip()
        if env_vp:
            explicit_voices = Path(env_vp).expanduser()

    found_model: Path | None = None
    if explicit_model is not None:
        if explicit_model.is_file():
            found_model = explicit_model
        elif explicit_model.is_dir():
            for cand_name in ("kokoro-v1.0.onnx", "kokoro-v0.19.onnx"):
                cand = explicit_model / cand_name
                if cand.is_file():
                    found_model = cand
                    break
            if found_model is None:
                onnx_files = sorted(explicit_model.glob("*.onnx"))
                if onnx_files:
                    found_model = onnx_files[0]

    if found_model is None:
        for d in _candidate_onnx_dirs(engine):
            if not d.is_dir():
                continue
            for cand_name in ("kokoro-v1.0.onnx", "kokoro-v0.19.onnx"):
                cand = d / cand_name
                if cand.is_file():
                    found_model = cand
                    break
            if found_model is not None:
                break

    found_voices: Path | None = None
    if explicit_voices is not None and explicit_voices.is_file():
        found_voices = explicit_voices
    if found_voices is None and found_model is not None:
        for v_name in ("voices-v1.0.bin", "voices.bin", "voices.json"):
            cand = found_model.parent / v_name
            if cand.is_file():
                found_voices = cand
                break
    if found_voices is None:
        for d in _candidate_onnx_dirs(engine):
            if not d.is_dir():
                continue
            for v_name in ("voices-v1.0.bin", "voices.bin", "voices.json"):
                cand = d / v_name
                if cand.is_file():
                    found_voices = cand
                    break
            if found_voices is not None:
                break

    return found_model, found_voices


def _find_kokoro_torch_weights(engine: EngineConfig | None = None) -> Path | None:
    candidates: list[Path] = []
    if engine is not None:
        mp = str(engine.extra.get("model_path") or "").strip()
        if mp:
            candidates.append(Path(mp).expanduser())
    env_mp = (os.environ.get("PANELPRESS_KOKORO_MODEL_PATH") or "").strip()
    if env_mp:
        candidates.append(Path(env_mp).expanduser())
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")).expanduser()
    candidates.append(hf_home / "hub" / "models--hexgrad--Kokoro-82M")
    candidates.append(Path.home() / ".cache" / "panelpress" / "kokoro" / "Kokoro-82M")

    for cand in candidates:
        if cand.is_file():
            return cand
        if cand.is_dir() and any(cand.iterdir()):
            return cand
    return None


def is_local_runtime_available(engine: EngineConfig | None = None) -> bool:
    """Fast check verifying local kokoro_onnx or kokoro runtime + weights without downloading."""
    if _is_module_available("kokoro_onnx"):
        mpath, vpath = _find_kokoro_onnx_paths(engine)
        if mpath is not None and vpath is not None:
            return True
    if _is_module_available("kokoro"):
        if _find_kokoro_torch_weights(engine) is not None:
            return True
    return False


def encode_pcm16_wav(samples: Any, sample_rate: int = KOKORO_SAMPLE_RATE) -> tuple[bytes, float]:
    """Encode a 1D/ND float waveform in [-1, 1] into mono 16-bit PCM RIFF WAV bytes."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    sr = max(8000, int(sample_rate or KOKORO_SAMPLE_RATE))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    dur = round(float(arr.size) / float(sr), 3) if sr > 0 else 0.0
    return buf.getvalue(), dur


def _wav_duration_from_bytes(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate > 0 else 0.0
    except Exception:
        return 0.0


def _match_voice_from_text(text: str) -> str | None:
    if not text:
        return None
    m_pref = _EXPLICIT_VOICE_PREFIX_RE.search(text)
    if m_pref:
        cand = m_pref.group(1).lower()
        return cand
    for m_tok in _VOICE_TOKEN_RE.finditer(text):
        cand = m_tok.group(1).lower()
        if cand in _KOKORO_VOICE_SET:
            return cand
    return None


def _classify_voice_from_cues(cue_text: str, *, allow_narrator_default: bool = True) -> str | None:
    low = f" {cue_text.lower()} "
    is_british = any(tok in low for tok in _BRITISH_TOKENS)
    is_male = any(tok in low for tok in _MALE_TOKENS)
    is_female = any(tok in low for tok in _FEMALE_TOKENS)
    is_narrator = any(tok in low for tok in ("narrator", "storyteller", "audiobook", "caption"))

    if is_british:
        if is_male and not is_female:
            if any(tok in low for tok in ("dry", "sardonic", "sharp", "young", "tenor", "crisp")):
                return "bm_lewis"
            return "bm_george"
        if is_female or is_narrator:
            if any(tok in low for tok in ("warm", "soft", "gentle", "velvet", "melodic")):
                return "bf_isabella"
            return "bf_emma"
        if any(tok in low for tok in ("dry", "sardonic", "sharp", "young", "tenor")):
            return "bm_lewis"
        return "bm_george"

    if is_male and not is_female:
        if any(
            tok in low
            for tok in (
                "commanding",
                "cold",
                "dark",
                "robot",
                "metallic",
                "villain",
                "deep",
                "resonant",
                "mob boss",
                "don ",
                "authoritative",
            )
        ):
            return "am_onyx"
        if any(tok in low for tok in ("warm", "friendly", "young", "smooth", "bright", "energetic")):
            return "am_michael"
        return "am_adam"

    if is_female:
        if any(tok in low for tok in ("whisper", "breathy", "smoky", "intimate", "quiet", "noir")):
            return "af_nicole"
        if any(tok in low for tok in ("young", "bright", "energetic", "cheerful", "spirited", "crisp")):
            return "af_sky"
        if any(tok in low for tok in ("expressive", "sharp", "dramatic", "intense", "rich")):
            return "af_bella"
        return "af_heart"

    if allow_narrator_default and is_narrator:
        if any(tok in low for tok in ("crisp", "noir", "smoky", "composed", "gravity")):
            return "bf_emma"
        return "af_heart"

    return None


def select_kokoro_voice(
    instruct: str,
    *,
    speaker: str = "",
    voice_override: str | None = None,
) -> str:
    """Deterministically map a VoiceDesign instruction or speaker to a canonical Kokoro-82M voice."""
    if voice_override:
        clean_ov = str(voice_override).strip()
        if clean_ov.lower().startswith("voice:"):
            clean_ov = clean_ov.split(":", 1)[1].strip()
        if clean_ov.lower() in _KOKORO_VOICE_SET:
            return clean_ov.lower()
        if _VOICE_TOKEN_RE.fullmatch(clean_ov):
            return clean_ov.lower()

    raw_instruct = str(instruct or "").strip()
    raw_speaker = str(speaker or "").strip()

    explicit = _match_voice_from_text(raw_instruct) or _match_voice_from_text(raw_speaker)
    if explicit:
        return explicit

    # Prefer cues inside instruct so callers without `speaker` (e.g. chapter_runner) match identically.
    from_instruct = _classify_voice_from_cues(raw_instruct, allow_narrator_default=True)
    if from_instruct is not None:
        return from_instruct

    if raw_speaker:
        from_both = _classify_voice_from_cues(
            f"{raw_speaker} {raw_instruct}", allow_narrator_default=True
        )
        if from_both is not None:
            return from_both

    return "af_heart"


def _is_http_endpoint(endpoint: str | None) -> bool:
    ep = str(endpoint or "").strip().lower()
    return ep.startswith("http://") or ep.startswith("https://")


def _http_urls(endpoint: str) -> dict[str, str]:
    base = endpoint.strip().rstrip("/")
    if base.lower().endswith("/v1"):
        root = base[:-3].rstrip("/")
        v1 = base
    else:
        root = base
        v1 = f"{base}/v1"
    return {
        "health": f"{root}/health",
        "voices": f"{v1}/audio/voices",
        "models": f"{v1}/models",
        "speech": f"{v1}/audio/speech",
    }


def _auth_headers(engine: EngineConfig, *, json_content: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    if json_content:
        headers["Content-Type"] = "application/json"
    env_name = (engine.api_key_env or engine.secret_env or "").strip()
    if env_name:
        token = (os.environ.get(env_name) or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def _http_get_json(url: str, headers: dict[str, str], timeout: float = 2.5) -> Any:
    req = urllib.request.Request(url, method="GET", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def _http_post_bytes(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 60.0,
) -> bytes:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class KokoroTTSAdapter:
    """Apache-2.0 Kokoro-82M TTS adapter supporting local ONNX/PyTorch and OpenAI-compat HTTP sidecars."""

    adapter_type: ClassVar[str] = "kokoro_tts"

    def __init__(self) -> None:
        self._runtime_lock = threading.Lock()
        self._onnx_cache: dict[tuple[int, str, str], Any] = {}
        self._torch_cache: dict[tuple[int, str, str], Any] = {}

    @staticmethod
    def select_voice(
        instruct: str,
        *,
        speaker: str = "",
        voice_override: str | None = None,
    ) -> str:
        return select_kokoro_voice(instruct, speaker=speaker, voice_override=voice_override)

    def is_local_runtime_available(self, engine: EngineConfig | None = None) -> bool:
        return is_local_runtime_available(engine)

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        endpoint = (engine.endpoint or KOKORO_LOCAL_ENDPOINT).strip()
        active_model = (engine.default_model or KOKORO_DEFAULT_MODEL).strip() or KOKORO_DEFAULT_MODEL

        if _is_http_endpoint(endpoint):
            urls = _http_urls(endpoint)
            hdrs = _auth_headers(engine)
            voices: list[str] = []
            models: list[str] = [KOKORO_DEFAULT_MODEL]
            reachable = False
            last_error: str | None = None

            for probe_url in (urls["voices"], urls["models"], urls["health"]):
                try:
                    data = _http_get_json(probe_url, hdrs, timeout=2.5)
                    reachable = True
                    if isinstance(data, dict):
                        raw_voices = data.get("voices")
                        if isinstance(raw_voices, list):
                            voices = [str(v).strip() for v in raw_voices if str(v).strip()]
                        raw_models = data.get("data") or data.get("models")
                        if isinstance(raw_models, list):
                            parsed_models = [
                                str(item.get("id") if isinstance(item, dict) else item).strip()
                                for item in raw_models
                            ]
                            parsed_models = [m for m in parsed_models if m]
                            if parsed_models:
                                models = parsed_models
                    elif isinstance(data, list) and probe_url == urls["voices"]:
                        voices = [str(v).strip() for v in data if str(v).strip()]
                    if voices:
                        break
                except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                    last_error = str(exc)

            if not reachable:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="offline",
                    online=False,
                    url=endpoint,
                    protocol="http",
                    active_model=active_model,
                    models=models,
                    error=last_error or f"Kokoro HTTP sidecar unreachable at {endpoint}",
                )

            if not voices:
                voices = list(KOKORO_VOICES)

            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                url=endpoint,
                protocol="http",
                active_model=active_model,
                models=models,
                inventory={"voices": voices},
                details={"voices": voices, "license": "Apache-2.0"},
            )

        ready = self.is_local_runtime_available(engine)
        if ready:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                url=endpoint,
                protocol="local",
                active_model=active_model,
                models=[KOKORO_DEFAULT_MODEL],
                inventory={"voices": list(KOKORO_VOICES)},
                details={"voices": list(KOKORO_VOICES), "license": "Apache-2.0"},
            )

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="offline",
            online=False,
            url=endpoint,
            protocol="local",
            active_model=active_model,
            models=[KOKORO_DEFAULT_MODEL],
            error=(
                "Kokoro-82M local runtime or weights not installed. "
                "Install kokoro-onnx (or kokoro) and set PANELPRESS_KOKORO_MODEL_PATH, "
                "or configure an OpenAI-compatible Kokoro HTTP sidecar."
            ),
        )

    def _synthesize_http(
        self,
        engine: EngineConfig,
        text: str,
        *,
        voice_id: str,
        speed: float,
    ) -> dict[str, Any]:
        endpoint = str(engine.endpoint or "").strip()
        urls = _http_urls(endpoint)
        hdrs = _auth_headers(engine, json_content=True)
        timeout = float(engine.extra.get("timeout") or 60.0)
        payload = {
            "model": "kokoro",
            "input": text,
            "voice": voice_id,
            "speed": speed,
            "response_format": "wav",
        }
        wav_bytes = _http_post_bytes(urls["speech"], payload, hdrs, timeout=timeout)
        if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
            raise RuntimeError("Kokoro HTTP sidecar did not return a valid RIFF WAV payload.")
        dur = _wav_duration_from_bytes(wav_bytes)
        return {
            "audio_bytes": wav_bytes,
            "mime_type": "audio/wav",
            "duration_sec": dur,
            "model": KOKORO_DEFAULT_MODEL,
            "voice": voice_id,
        }

    def _synthesize_local(
        self,
        engine: EngineConfig,
        text: str,
        *,
        voice_id: str,
        speed: float,
    ) -> dict[str, Any]:
        if _is_module_available("kokoro_onnx"):
            import kokoro_onnx  # type: ignore[import-not-found]

            mpath, vpath = _find_kokoro_onnx_paths(engine)
            if mpath is None or vpath is None:
                raise RuntimeError(
                    "Kokoro-82M ONNX model or voices file not found. "
                    "Set PANELPRESS_KOKORO_MODEL_PATH / PANELPRESS_KOKORO_VOICES_PATH."
                )
            kokoro_cls = kokoro_onnx.Kokoro
            cache_key = (id(kokoro_cls), str(mpath), str(vpath))
            with self._runtime_lock:
                instance = self._onnx_cache.get(cache_key)
                if instance is None:
                    instance = kokoro_cls(str(mpath), str(vpath))
                    self._onnx_cache[cache_key] = instance

            lang = "en-gb" if voice_id.startswith("b") else "en-us"
            samples, sample_rate = instance.create(text, voice=voice_id, speed=speed, lang=lang)
            wav_bytes, dur = encode_pcm16_wav(samples, sample_rate=int(sample_rate or KOKORO_SAMPLE_RATE))
            return {
                "audio_bytes": wav_bytes,
                "mime_type": "audio/wav",
                "duration_sec": dur,
                "model": KOKORO_DEFAULT_MODEL,
                "voice": voice_id,
            }

        if _is_module_available("kokoro"):
            import kokoro  # type: ignore[import-not-found]

            lang_code = "b" if voice_id.startswith("b") else "a"
            device = str(engine.extra.get("device") or "").strip()
            pipeline_cls = kokoro.KPipeline
            cache_key = (id(pipeline_cls), lang_code, device)
            with self._runtime_lock:
                pipeline = self._torch_cache.get(cache_key)
                if pipeline is None:
                    init_kwargs: dict[str, Any] = {"lang_code": lang_code}
                    if device:
                        init_kwargs["device"] = device
                    try:
                        import inspect

                        if "repo_id" in inspect.signature(pipeline_cls.__init__).parameters:
                            init_kwargs["repo_id"] = "hexgrad/Kokoro-82M"
                    except (TypeError, ValueError):
                        pass
                    pipeline = pipeline_cls(**init_kwargs)
                    self._torch_cache[cache_key] = pipeline

            chunks: list[np.ndarray] = []
            for item in pipeline(text, voice=voice_id, speed=speed):
                if hasattr(item, "audio"):
                    raw_audio = item.audio
                elif isinstance(item, (tuple, list)) and len(item) >= 3:
                    raw_audio = item[2]
                else:
                    raw_audio = item
                if raw_audio is None:
                    continue
                if hasattr(raw_audio, "detach"):
                    arr = raw_audio.detach().cpu().numpy()
                else:
                    arr = np.asarray(raw_audio, dtype=np.float32)
                flat = np.asarray(arr, dtype=np.float32).reshape(-1)
                if flat.size > 0:
                    chunks.append(flat)
            if not chunks:
                raise RuntimeError("Kokoro KPipeline returned no audio frames.")
            combined = np.concatenate(chunks)
            wav_bytes, dur = encode_pcm16_wav(combined, sample_rate=KOKORO_SAMPLE_RATE)
            return {
                "audio_bytes": wav_bytes,
                "mime_type": "audio/wav",
                "duration_sec": dur,
                "model": KOKORO_DEFAULT_MODEL,
                "voice": voice_id,
            }

        raise RuntimeError(
            "No local Kokoro-82M Python runtime installed (requires kokoro-onnx or kokoro)."
        )

    def synthesize_speech(
        self,
        engine: EngineConfig,
        text: str,
        *,
        model: str = KOKORO_DEFAULT_MODEL,
        instruct: str = "",
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "wav",
    ) -> dict[str, Any]:
        del model, response_format
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")
        eff_speed = max(0.5, min(2.0, float(speed or 1.0)))
        voice_id = self.select_voice(instruct, voice_override=voice)

        endpoint = (engine.endpoint or KOKORO_LOCAL_ENDPOINT).strip()
        if _is_http_endpoint(endpoint):
            return self._synthesize_http(engine, clean_text, voice_id=voice_id, speed=eff_speed)
        return self._synthesize_local(engine, clean_text, voice_id=voice_id, speed=eff_speed)
