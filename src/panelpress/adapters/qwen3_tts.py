"""Standalone local Qwen3-TTS adapter (VoiceDesign + 3-second zero-shot voice cloning, non-Tiiny)."""

from __future__ import annotations

import base64
import importlib
import importlib.util
import inspect
import io
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from panelpress.adapters.base import (
    EngineProbeResult,
    release_accelerator_cache,
    resolve_max_cached_models,
)
from panelpress.adapters.cloud_image import redact_secret
from panelpress.models import EngineConfig

QWEN3_TTS_LOCAL_ENDPOINT = "local://qwen3-tts"
QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
QWEN3_TTS_DEFAULT_CLONE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN3_TTS_SAMPLE_RATE = 24000

QWEN3_TTS_MODELS: tuple[str, ...] = (
    QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
    QWEN3_TTS_DEFAULT_CLONE_MODEL,
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
)


def _is_module_available(module_name: str) -> bool:
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def is_qwen_tts_python_available() -> bool:
    return _is_module_available("qwen_tts")


def is_mlx_audio_available() -> bool:
    return _is_module_available("mlx_audio")


def is_qwen3_local_runtime_available(_engine: EngineConfig | None = None) -> bool:
    return is_qwen_tts_python_available() or is_mlx_audio_available()


def _is_http_endpoint(endpoint: str | None) -> bool:
    ep = (endpoint or "").strip().lower()
    return ep.startswith("http://") or ep.startswith("https://")


def _encode_pcm16_wav(samples: np.ndarray, sample_rate: int = QWEN3_TTS_SAMPLE_RATE) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise RuntimeError("Qwen3-TTS returned empty audio waveform")
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / peak
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate or QWEN3_TTS_SAMPLE_RATE))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _validate_wav_bytes(raw: bytes) -> bytes:
    if not raw or len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise RuntimeError("Qwen3-TTS did not return valid RIFF/WAVE audio bytes")
    return raw


def _wav_info_from_bytes(raw: bytes) -> tuple[float, int]:
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            frames = wf.getnframes()
            rate = int(wf.getframerate() or QWEN3_TTS_SAMPLE_RATE)
            dur = round(frames / float(rate), 3) if rate > 0 else 0.0
            return dur, rate
    except Exception:
        return 0.0, QWEN3_TTS_SAMPLE_RATE


def resolve_qwen3_target_model(
    model: str | None,
    default_model: str | None,
    *,
    is_clone: bool,
) -> str:
    """Select compatible Qwen3-TTS checkpoint (Base for zero-shot cloning, VoiceDesign otherwise)."""
    m_clean = (model or "").strip()
    d_clean = (default_model or "").strip()
    if is_clone:
        if m_clean and "voicedesign" not in m_clean.lower():
            return m_clean
        if d_clean and "voicedesign" not in d_clean.lower():
            return d_clean
        return QWEN3_TTS_DEFAULT_CLONE_MODEL
    if m_clean and m_clean != QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL:
        return m_clean
    if d_clean:
        return d_clean
    return QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL


def _coerce_mlx_audio_result(result: Any, out_dir: Path) -> bytes:
    """Coerce file-writing, generator, tuple, or ndarray outputs from mlx_audio into RIFF WAV bytes."""
    wav_files = sorted(out_dir.glob("*.wav"))
    if wav_files:
        return _validate_wav_bytes(wav_files[0].read_bytes())

    if isinstance(result, (bytes, bytearray)):
        return _validate_wav_bytes(bytes(result))
    if isinstance(result, (str, Path)):
        cand = Path(result)
        if cand.is_file():
            return _validate_wav_bytes(cand.read_bytes())
    if isinstance(result, tuple) and len(result) >= 2:
        return _encode_pcm16_wav(result[0], sample_rate=int(result[1] or QWEN3_TTS_SAMPLE_RATE))

    # Support generators or iterables of GenerationResult objects (.audio, .sample_rate)
    if result is not None and not isinstance(result, (np.ndarray, bool)) and hasattr(result, "__iter__"):
        chunks: list[np.ndarray] = []
        sr = QWEN3_TTS_SAMPLE_RATE
        for item in result:
            audio_part = item.audio if hasattr(item, "audio") else item
            if hasattr(item, "sample_rate") and item.sample_rate:
                sr = int(item.sample_rate)
            arr = np.asarray(audio_part, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                chunks.append(arr)
        if chunks:
            return _encode_pcm16_wav(np.concatenate(chunks), sample_rate=sr)

    if hasattr(result, "audio"):
        sr = int(getattr(result, "sample_rate", None) or QWEN3_TTS_SAMPLE_RATE)
        return _encode_pcm16_wav(result.audio, sample_rate=sr)

    if isinstance(result, bool):
        raise RuntimeError(
            "mlx_audio generate_audio did not write a WAV file to output_path"
        )
    return _encode_pcm16_wav(result, sample_rate=QWEN3_TTS_SAMPLE_RATE)


class Qwen3TTSAdapter:
    """
    Standalone local Qwen3-TTS adapter supporting both natural-language VoiceDesign
    and 3-second zero-shot voice cloning without requiring Tiiny NPU hardware.
    """

    adapter_type: ClassVar[str] = "qwen3_tts"

    def __init__(self, max_cached_models: int = 1) -> None:
        self._lock = threading.RLock()
        self._max_cached_models = max(1, int(max_cached_models))
        self._model_cache: OrderedDict[str, Any] = OrderedDict()

    def clear_cache(self) -> None:
        with self._lock:
            self._model_cache.clear()
        release_accelerator_cache()

    def is_local_runtime_available(self, engine: EngineConfig | None = None) -> bool:
        return is_qwen3_local_runtime_available(engine)

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        endpoint = (engine.endpoint or QWEN3_TTS_LOCAL_ENDPOINT).strip() or QWEN3_TTS_LOCAL_ENDPOINT
        if _is_http_endpoint(endpoint):
            return self._probe_http(engine, endpoint)
        return self._probe_local(engine, endpoint)

    def _probe_http(self, engine: EngineConfig, endpoint: str) -> EngineProbeResult:
        base = endpoint.rstrip("/")
        headers: dict[str, str] = {"Accept": "application/json"}
        secret_val: str | None = None
        env_key = (engine.api_key_env or engine.secret_env or "").strip()
        if env_key:
            secret_val = (os.environ.get(env_key) or "").strip() or None
            if secret_val:
                headers["Authorization"] = f"Bearer {secret_val}"

        last_err = ""
        for suffix in ("/health", "/v1/models"):
            url = f"{base}{suffix}"
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    payload = json.loads(raw) if raw.strip().startswith("{") else {}
                models = list(QWEN3_TTS_MODELS)
                if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                    found = [
                        str(item.get("id") or "").strip()
                        for item in payload["data"]
                        if isinstance(item, dict) and str(item.get("id") or "").strip()
                    ]
                    if found:
                        models = found
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="online",
                    online=True,
                    url=endpoint,
                    protocol="http",
                    active_model=engine.default_model or models[0],
                    models=models,
                    details={
                        "mode": "qwen3_tts_http_sidecar",
                        "supports_voice_design": True,
                        "supports_voice_cloning": True,
                    },
                )
            except Exception as exc:
                last_err = redact_secret(str(exc), secret_val)

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="offline",
            online=False,
            url=endpoint,
            protocol="http",
            active_model=engine.default_model or QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
            models=list(QWEN3_TTS_MODELS),
            error=last_err or "Standalone Qwen3-TTS sidecar unreachable",
        )

    def _probe_local(self, engine: EngineConfig, endpoint: str) -> EngineProbeResult:
        has_qwen_tts = is_qwen_tts_python_available()
        has_mlx_audio = is_mlx_audio_available()
        ready = has_qwen_tts or has_mlx_audio
        active_model = engine.default_model or QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL
        if not ready:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=endpoint,
                protocol="local",
                active_model=active_model,
                models=list(QWEN3_TTS_MODELS),
                error="Install standalone Qwen3-TTS runtime with: pip install qwen-tts (or mlx-audio on Apple Silicon)",
                details={
                    "mode": "qwen3_tts_local",
                    "qwen_tts_installed": False,
                    "mlx_audio_installed": False,
                    "supports_voice_design": True,
                    "supports_voice_cloning": True,
                    "install_hint": "pip install qwen-tts",
                },
            )
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online" if engine.enabled else "offline",
            online=bool(engine.enabled),
            url=endpoint,
            protocol="local",
            active_model=active_model,
            models=list(QWEN3_TTS_MODELS),
            loaded_models=list(self._model_cache.keys()),
            details={
                "mode": "qwen3_tts_local",
                "qwen_tts_installed": has_qwen_tts,
                "mlx_audio_installed": has_mlx_audio,
                "supports_voice_design": True,
                "supports_voice_cloning": True,
            },
        )

    def _load_qwen_tts_model(
        self, model_id: str, *, max_cached_models: int | None = None
    ) -> Any:
        limit = max(
            1,
            int(max_cached_models if max_cached_models is not None else self._max_cached_models),
        )
        evicted = False
        with self._lock:
            if model_id in self._model_cache:
                self._model_cache.move_to_end(model_id)
                return self._model_cache[model_id]
            while len(self._model_cache) >= limit:
                self._model_cache.popitem(last=False)
                evicted = True
        if evicted:
            release_accelerator_cache()

        qwen_mod = importlib.import_module("qwen_tts")
        cls = getattr(qwen_mod, "Qwen3TTSModel", None)
        if cls is None:
            raise RuntimeError("qwen_tts module does not expose Qwen3TTSModel")
        model = cls.from_pretrained(model_id)

        trimmed = False
        with self._lock:
            self._model_cache[model_id] = model
            self._model_cache.move_to_end(model_id)
            while len(self._model_cache) > limit and len(self._model_cache) > 1:
                self._model_cache.popitem(last=False)
                trimmed = True
        if trimmed:
            release_accelerator_cache()
        return model

    def synthesize_speech(
        self,
        engine: EngineConfig,
        text: str,
        *,
        model: str = QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
        instruct: str = "",
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "wav",
        language: str = "English",
        ref_audio: str | Path | None = None,
        ref_text: str = "",
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        del speed, response_format
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text with Qwen3-TTS")

        endpoint = (engine.endpoint or QWEN3_TTS_LOCAL_ENDPOINT).strip() or QWEN3_TTS_LOCAL_ENDPOINT
        eff_ref_audio = ref_audio or (engine.extra or {}).get("ref_audio")
        eff_ref_text = (ref_text or str((engine.extra or {}).get("ref_text") or "")).strip()
        is_clone = bool(eff_ref_audio)

        target_model = resolve_qwen3_target_model(
            model,
            engine.default_model,
            is_clone=is_clone,
        )

        if _is_http_endpoint(endpoint):
            wav_bytes = self._synthesize_http(
                engine,
                endpoint,
                text=clean_text,
                instruct=instruct,
                voice=voice,
                model=target_model,
                language=language,
                ref_audio=eff_ref_audio,
                ref_text=eff_ref_text,
                timeout=timeout,
            )
            mode = "qwen3_tts_http_sidecar"
        elif is_qwen_tts_python_available():
            max_cached = resolve_max_cached_models(
                self._max_cached_models,
                engine,
                env_var="PANELPRESS_TTS_MAX_CACHED_MODELS",
            )
            tts_model = self._load_qwen_tts_model(target_model, max_cached_models=max_cached)
            if is_clone:
                ref_path = Path(str(eff_ref_audio)).expanduser()
                if not ref_path.is_file():
                    raise FileNotFoundError(f"Voice clone reference audio not found: {ref_path}")
                wavs, sr = tts_model.generate_voice_clone(
                    text=clean_text,
                    language=language,
                    ref_audio=str(ref_path),
                    ref_text=eff_ref_text or None,
                )
            else:
                wavs, sr = tts_model.generate_voice_design(
                    text=clean_text,
                    language=language,
                    instruct=instruct or (voice or "Clear, expressive comic narrator voice."),
                )
            first = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
            wav_bytes = _encode_pcm16_wav(first, sample_rate=int(sr or QWEN3_TTS_SAMPLE_RATE))
            mode = "qwen3_tts_local_clone" if is_clone else "qwen3_tts_local_voicedesign"
        elif is_mlx_audio_available():
            mlx_tts = importlib.import_module("mlx_audio.tts.generate")
            gen_fn = getattr(mlx_tts, "generate_audio", None) or getattr(mlx_tts, "generate", None)
            if not callable(gen_fn):
                raise RuntimeError("mlx_audio.tts.generate does not expose generate_audio/generate")
            try:
                sig_params = set(inspect.signature(gen_fn).parameters.keys())
            except (TypeError, ValueError):
                sig_params = set()

            use_file_output = "output_path" in sig_params and "file_prefix" in sig_params
            lang_low = (language or "en").strip().lower()
            lang_code = (
                "zh"
                if lang_low.startswith(("zh", "chinese", "mandarin"))
                else ("ja" if lang_low.startswith(("ja", "japanese")) else "en")
            )

            with tempfile.TemporaryDirectory(prefix="panelpress_mlx_tts_") as tmpdir:
                kwargs: dict[str, Any] = {"text": clean_text}
                if "model" in sig_params and "model_path" not in sig_params:
                    kwargs["model"] = target_model
                else:
                    kwargs["model_path"] = target_model
                if instruct:
                    kwargs["instruct"] = instruct
                if voice and "voice" in sig_params:
                    kwargs["voice"] = voice
                if "lang_code" in sig_params:
                    kwargs["lang_code"] = lang_code
                if use_file_output:
                    kwargs["output_path"] = tmpdir
                    kwargs["file_prefix"] = "panelpress_tts"
                    if "audio_format" in sig_params:
                        kwargs["audio_format"] = "wav"
                    if "join_audio" in sig_params:
                        kwargs["join_audio"] = True
                    if "play" in sig_params:
                        kwargs["play"] = False
                    if "verbose" in sig_params:
                        kwargs["verbose"] = False
                if is_clone:
                    ref_path = Path(str(eff_ref_audio)).expanduser()
                    if not ref_path.is_file():
                        raise FileNotFoundError(f"Voice clone reference audio not found: {ref_path}")
                    kwargs["ref_audio"] = str(ref_path)
                    if eff_ref_text:
                        kwargs["ref_text"] = eff_ref_text

                result = gen_fn(**kwargs)
                wav_bytes = _coerce_mlx_audio_result(result, Path(tmpdir))
            mode = "qwen3_tts_mlx_audio"
        else:
            raise RuntimeError(
                "Standalone Qwen3-TTS local runtime is unavailable. "
                "Install `qwen-tts` (or `mlx-audio` on Apple Silicon) or point endpoint to an HTTP Qwen3-TTS sidecar."
            )

        dur_sec, actual_sr = _wav_info_from_bytes(wav_bytes)
        return {
            "audio_bytes": wav_bytes,
            "model": target_model,
            "voice": voice or ("voice_clone" if is_clone else "voice_design"),
            "duration_sec": dur_sec,
            "sample_rate": actual_sr,
            "mode": mode,
            "voice_cloned": is_clone,
        }

    def _synthesize_http(
        self,
        engine: EngineConfig,
        endpoint: str,
        *,
        text: str,
        instruct: str,
        voice: str | None,
        model: str,
        language: str,
        ref_audio: str | Path | None,
        ref_text: str,
        timeout: float,
    ) -> bytes:
        base = endpoint.rstrip("/")
        url = f"{base}/audio/speech" if base.endswith("/v1") else f"{base}/v1/audio/speech"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "audio/wav, application/octet-stream",
        }
        secret_val: str | None = None
        env_key = (engine.api_key_env or engine.secret_env or "").strip()
        if env_key:
            secret_val = (os.environ.get(env_key) or "").strip() or None
            if secret_val:
                headers["Authorization"] = f"Bearer {secret_val}"

        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "text": text,
            "instruct": instruct,
            "language": language,
            "response_format": "wav",
        }
        if voice:
            payload["voice"] = voice
        if ref_audio:
            ref_path = Path(str(ref_audio)).expanduser()
            if not ref_path.is_file():
                raise FileNotFoundError(f"Voice clone reference audio not found: {ref_path}")
            payload["ref_audio_b64"] = base64.b64encode(ref_path.read_bytes()).decode("ascii")
            if ref_text:
                payload["ref_text"] = ref_text

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as http_err:
            try:
                detail = http_err.read().decode("utf-8", errors="replace")
            finally:
                http_err.close()
            raise RuntimeError(
                redact_secret(f"Qwen3-TTS HTTP {http_err.code}: {detail[:300]}", secret_val)
            ) from http_err
        except Exception as exc:
            raise RuntimeError(redact_secret(f"Qwen3-TTS request failed: {exc}", secret_val)) from exc

        return _validate_wav_bytes(raw)
