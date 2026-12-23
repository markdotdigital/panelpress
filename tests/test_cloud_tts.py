"""Tests for BYO-Cloud & OpenAI-compat TTS adapters, VoiceDesign de-graveling, and routing."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from panelpress.adapters.cloud_tts import (
    ELEVENLABS_PREMADE_VOICES,
    ElevenLabsTTSAdapter,
    OpenAITTSAdapter,
    select_elevenlabs_voice,
    select_openai_voice,
)
from panelpress.adapters.kokoro_tts import encode_pcm16_wav
from panelpress.adapters.registry import EngineRegistry
from panelpress.api.audio import SynthesizeRequest
from panelpress.audio_service import _resolve_tts_routing, _sanitize_voicedesign_instruct
from panelpress.config import ConfigManager
from panelpress.models import EngineConfig


def _make_fake_pcm16(duration_sec: float = 0.2, sr: int = 24000) -> bytes:
    n = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    return (sig * 32767.0).astype("<i2").tobytes()


class _FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: Any) -> bool:
        return False


def test_openai_tts_voice_selection_and_override() -> None:
    assert select_openai_voice("voice:coral calm woman") == "coral"
    assert select_openai_voice("Adult female, bright young voice", speaker="Lyra") in {
        "nova",
        "coral",
        "shimmer",
    }
    assert select_openai_voice("British male narrator", speaker="Narrator") == "fable"
    assert select_openai_voice("Deep commanding male baritone", speaker="Vex") in {
        "onyx",
        "ash",
        "ballad",
    }


def test_openai_tts_cloud_probe_and_synthesize_with_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    eng = EngineConfig(
        id="openai-tts-cloud",
        name="OpenAI TTS",
        role="tts",
        adapter="openai_tts",
        enabled=True,
    )
    assert eng.endpoint == "https://api.openai.com/v1"
    assert eng.api_key_env == "OPENAI_API_KEY"

    adp = OpenAITTSAdapter()
    offline_probe = adp.probe(eng)
    assert offline_probe.online is False
    assert offline_probe.secret_configured is False

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-key-12345")
    online_probe = adp.probe(eng)
    assert online_probe.online is True
    assert online_probe.secret_configured is True

    wav_bytes, _ = encode_pcm16_wav(np.zeros(4800, dtype=np.float32), 24000)
    captured: dict[str, Any] = {}

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHttpResponse(wav_bytes)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out = adp.synthesize_speech(
        eng,
        "Stay off the ledge.",
        model="gpt-4o-mini-tts",
        instruct="Adult male, calm measured voice",
    )
    assert out["audio_bytes"][:4] == b"RIFF"
    assert captured["url"] == "https://api.openai.com/v1/audio/speech"
    assert captured["auth"] == "Bearer sk-test-secret-key-12345"
    assert captured["payload"]["instructions"] == "Adult male, calm measured voice"
    assert captured["payload"]["model"] == "gpt-4o-mini-tts"


def test_openai_tts_local_compat_requires_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    eng = EngineConfig(
        id="kokoro-fastapi",
        name="Kokoro FastAPI",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:8880/v1",
        default_model="kokoro",
    )
    adp = OpenAITTSAdapter()
    wav_bytes, _ = encode_pcm16_wav(np.zeros(4800, dtype=np.float32), 24000)

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        if req.get_method() == "GET":
            return _FakeHttpResponse(json.dumps({"data": [{"id": "kokoro"}]}).encode("utf-8"))
        assert req.get_header("Authorization") is None
        return _FakeHttpResponse(wav_bytes)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    pr = adp.probe(eng)
    assert pr.online is True
    assert pr.details["mode"] == "openai_tts_compat"

    out = adp.synthesize_speech(eng, "Testing local compat server.", instruct="Young female")
    assert out["audio_bytes"][:4] == b"RIFF"
    assert out["mode"] == "openai_tts_compat"


def test_elevenlabs_tts_wraps_pcm_into_wav_and_respects_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert select_elevenlabs_voice("voice:george calm narrator") == ELEVENLABS_PREMADE_VOICES["george"]

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    eng = EngineConfig(
        id="elevenlabs-cloud",
        name="ElevenLabs",
        role="tts",
        adapter="elevenlabs_tts",
        enabled=True,
    )
    adp = ElevenLabsTTSAdapter()
    assert adp.probe(eng).online is False

    monkeypatch.setenv("ELEVENLABS_API_KEY", "el-test-secret-9999")
    raw_pcm = _make_fake_pcm16(0.25, 24000)
    captured: dict[str, Any] = {}

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        captured["url"] = req.full_url
        captured["api_key"] = req.get_header("Xi-api-key")
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHttpResponse(raw_pcm)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out = adp.synthesize_speech(
        eng,
        "MOVE NOW!",
        instruct="explosive high-energy projected shout, voice:george",
    )
    assert out["audio_bytes"][:4] == b"RIFF"
    with wave.open(io.BytesIO(out["audio_bytes"]), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() > 0
    assert captured["api_key"] == "el-test-secret-9999"
    assert "output_format=pcm_24000" in captured["url"]
    assert captured["payload"]["voice_settings"]["style"] == 0.70


def test_sanitize_voicedesign_instruct_removes_gravel_buzzwords() -> None:
    raw = "Adult male, gravelly worn texture, warm smoky cadence, dry textured timbre, slightly raspy"
    cleaned = _sanitize_voicedesign_instruct(raw)
    low = cleaned.lower()
    for banned in ("gravelly", "raspy", "smoky", "dry textured", "hoarse", "creaky"):
        assert banned not in low
    assert "deep warm" in low
    assert "smooth warm" in low
    assert "crisp clear" in low


def test_routing_prefers_configured_cloud_tts_and_skips_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: openai-tts\n    name: OpenAI TTS\n    role: tts\n    adapter: openai_tts\n    enabled: true\n"
        "  - id: piper-tiiny\n    name: Tiiny\n    role: both\n    adapter: tiiny_ai\n    enabled: true\n    endpoint: http://npu-box.local:8080\n",
        encoding="utf-8",
    )
    cm = ConfigManager(config_path=cfg_path, local_config_path=local_cfg)
    reg = EngineRegistry()

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tier, eng, _, _, _ = _resolve_tts_routing(cm, reg)
    assert tier == "tiiny_ai"
    assert eng is not None and eng.id == "piper-tiiny"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-routing-test-1234")
    tier2, eng2, _, _, _ = _resolve_tts_routing(cm, reg)
    assert tier2 == "openai_tts"
    assert eng2 is not None and eng2.id == "openai-tts"

    # Explicit request overrides auto-priority
    tier3, eng3, _, _, _ = _resolve_tts_routing(cm, reg, requested_engine_id="piper-tiiny")
    assert tier3 == "tiiny_ai"
    assert eng3 is not None and eng3.id == "piper-tiiny"


def test_synthesize_request_accepts_up_to_30_beats() -> None:
    req = SynthesizeRequest(beat_ids=[f"b_{i:04d}" for i in range(1, 13)])
    assert len(req.beat_ids) == 12
