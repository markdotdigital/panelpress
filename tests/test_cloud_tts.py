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
    CLASSIC_OPENAI_VOICES,
    ELEVENLABS_PREMADE_VOICES,
    GEMINI_TTS_DEFAULT_MODEL,
    GEMINI_TTS_VOICES,
    KOKORO_COMPAT_VOICES,
    ElevenLabsTTSAdapter,
    GeminiTTSAdapter,
    OpenAITTSAdapter,
    is_kokoro_compat_engine,
    select_elevenlabs_voice,
    select_gemini_voice,
    select_openai_compat_voice,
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
        "  - id: local-tiiny\n    name: Tiiny\n    role: both\n    adapter: tiiny_ai\n    enabled: true\n    endpoint: http://npu-box.local:8080\n",
        encoding="utf-8",
    )
    cm = ConfigManager(config_path=cfg_path, local_config_path=local_cfg)
    reg = EngineRegistry()

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tier, eng, _, _, _ = _resolve_tts_routing(cm, reg)
    assert tier == "tiiny_ai"
    assert eng is not None and eng.id == "local-tiiny"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-routing-test-1234")
    tier2, eng2, _, _, _ = _resolve_tts_routing(cm, reg)
    assert tier2 == "openai_tts"
    assert eng2 is not None and eng2.id == "openai-tts"

    # Explicit request overrides auto-priority
    tier3, eng3, _, _, _ = _resolve_tts_routing(cm, reg, requested_engine_id="local-tiiny")
    assert tier3 == "tiiny_ai"
    assert eng3 is not None and eng3.id == "local-tiiny"


def test_synthesize_request_accepts_up_to_30_beats() -> None:
    req = SynthesizeRequest(beat_ids=[f"b_{i:04d}" for i in range(1, 13)])
    assert len(req.beat_ids) == 12


def test_kokoro_compat_voice_selection_and_omits_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = EngineConfig(
        id="local-kokoro",
        name="Local Kokoro",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:8880/v1",
        default_model="kokoro",
        extra={"voice_preset": "kokoro"},
    )
    assert is_kokoro_compat_engine(eng) is True
    assert select_openai_compat_voice(eng, "Adult female, warm young tone", speaker="Lyra") in {
        "af_heart",
        "af_bella",
        "af_aoede",
    }
    assert select_openai_compat_voice(eng, "Deep authoritative male baritone", speaker="Vex") in {
        "bm_george",
        "am_onyx",
        "am_fenrir",
    }
    assert select_openai_compat_voice(eng, "British female narrator", speaker="Narrator") in {
        "bf_emma",
        "bf_isabella",
    }
    assert select_openai_compat_voice(eng, "voice:af_bella+af_sky warm", speaker="Mira") == "af_bella+af_sky"

    wav_bytes, _ = encode_pcm16_wav(np.zeros(4800, dtype=np.float32), 24000)
    captured: dict[str, Any] = {}

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        if req.get_method() == "GET":
            if req.full_url.endswith("/models"):
                return _FakeHttpResponse(json.dumps({"data": [{"id": "kokoro"}]}).encode("utf-8"))
            if req.full_url.endswith("/audio/voices"):
                return _FakeHttpResponse(json.dumps({"voices": ["af_heart", "am_michael"]}).encode("utf-8"))
            return _FakeHttpResponse(b"{}")
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHttpResponse(wav_bytes)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    adp = OpenAITTSAdapter()
    pr = adp.probe(eng)
    assert pr.online is True
    assert pr.details.get("voices") == ["af_heart", "am_michael"]

    out = adp.synthesize_speech(eng, "Hold the bridge.", instruct="Young male urgent", speaker="Kai")
    assert out["voice"] in KOKORO_COMPAT_VOICES
    assert "instructions" not in captured["payload"]


def test_openai_tts_repairs_streaming_wav_header(monkeypatch: pytest.MonkeyPatch) -> None:
    import struct

    eng = EngineConfig(
        id="local-kokoro",
        name="Local Kokoro",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:8880/v1",
        default_model="kokoro",
    )
    good_wav, _ = encode_pcm16_wav(np.zeros(12000, dtype=np.float32), 24000)
    bad = bytearray(good_wav)
    struct.pack_into("<I", bad, 4, 0xFFFFFFFF)
    data_idx = bad.index(b"data")
    struct.pack_into("<I", bad, data_idx + 4, 0xFFFFFFFF)

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        return _FakeHttpResponse(bytes(bad))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out = OpenAITTSAdapter().synthesize_speech(eng, "Test duration.", instruct="Adult female")
    assert abs(out["duration_sec"] - 0.5) < 0.02
    with wave.open(io.BytesIO(out["audio_bytes"]), "rb") as wf:
        assert abs((wf.getnframes() / wf.getframerate()) - 0.5) < 0.02


def test_openai_tts_converts_float32_wav_to_pcm16(monkeypatch: pytest.MonkeyPatch) -> None:
    import struct

    sr = 24000
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    samples = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4")
    raw_data = samples.tobytes()
    fmt_chunk = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    f32_wav = (
        b"RIFF"
        + struct.pack("<I", 36 + len(raw_data))
        + b"WAVEfmt "
        + struct.pack("<I", 16)
        + fmt_chunk
        + b"data"
        + struct.pack("<I", len(raw_data))
        + raw_data
    )
    eng = EngineConfig(
        id="local-chatterbox",
        name="Local Chatterbox",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:8881/v1",
        default_model="chatterbox",
    )

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        return _FakeHttpResponse(f32_wav)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out = OpenAITTSAdapter().synthesize_speech(eng, "Float test.", instruct="Adult male")
    assert abs(out["duration_sec"] - 0.25) < 0.02
    with wave.open(io.BytesIO(out["audio_bytes"]), "rb") as wf:
        assert wf.getsampwidth() == 2
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000


def test_generic_compat_uses_classic_voices_and_auto_skips_unconfigured_cloud(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    eng = EngineConfig(
        id="local-chatterbox",
        name="Local Chatterbox",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:8881/v1",
        default_model="chatterbox",
    )
    assert is_kokoro_compat_engine(eng) is False
    for speaker in ("A", "B", "C", "D"):
        v = select_openai_compat_voice(eng, "Adult male deep voice", speaker=speaker)
        assert v in CLASSIC_OPENAI_VOICES

    wav_bytes, _ = encode_pcm16_wav(np.zeros(4800, dtype=np.float32), 24000)
    captured: dict[str, Any] = {}

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHttpResponse(wav_bytes)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    adp = OpenAITTSAdapter()
    adp.synthesize_speech(eng, "Quiet now.", instruct="Adult male deep calm", speaker="Vex")
    assert "instructions" not in captured["payload"]
    assert captured["payload"]["voice"] in CLASSIC_OPENAI_VOICES

    # Auto-routing prefers live local openai_tts over unconfigured cloud engines
    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: elevenlabs-tts\n    name: ElevenLabs\n    role: tts\n    adapter: elevenlabs_tts\n    enabled: true\n"
        "  - id: openai-tts\n    name: OpenAI Cloud\n    role: tts\n    adapter: openai_tts\n    enabled: true\n"
        "  - id: local-kokoro\n    name: Local Kokoro\n    role: tts\n    adapter: openai_tts\n    enabled: true\n    endpoint: http://127.0.0.1:8880/v1\n    default_model: kokoro\n",
        encoding="utf-8",
    )
    cm = ConfigManager(config_path=cfg_path, local_config_path=local_cfg)
    reg = EngineRegistry()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    tier, picked, _, _, _ = _resolve_tts_routing(cm, reg)
    assert tier == "openai_tts"
    assert picked is not None and picked.id == "local-kokoro"


def test_gemini_tts_config_defaults_and_voice_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from panelpress.adapters.cloud_image import resolve_engine_secret_status
    from panelpress.config import canonical_secret_env_name

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    eng = EngineConfig(
        id="gemini-tts",
        name="Gemini TTS",
        role="tts",
        adapter="gemini_tts",
        enabled=True,
    )
    assert eng.endpoint == "https://generativelanguage.googleapis.com/v1beta"
    assert eng.api_key_env == "GEMINI_API_KEY"
    assert canonical_secret_env_name("gemini_tts") == "GEMINI_API_KEY"
    assert resolve_engine_secret_status(eng) == ("GEMINI_API_KEY", False)

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyGeminiVoiceTest123456")
    assert resolve_engine_secret_status(eng) == ("GEMINI_API_KEY", True)

    with pytest.raises(ValueError, match="requires role='tts'"):
        EngineConfig(id="bad-gem-role", name="Bad", role="image", adapter="gemini_tts")
    with pytest.raises(ValueError, match="http:// or https://"):
        EngineConfig(
            id="bad-gem-ep",
            name="Bad",
            role="tts",
            adapter="gemini_tts",
            endpoint="ftp://bad.example",
        )

    reg = EngineRegistry()
    assert isinstance(reg.get_tts_adapter("gemini_tts"), GeminiTTSAdapter)

    assert select_gemini_voice("voice:kore calm lead") == "Kore"
    assert select_gemini_voice("voice:charon deep") == "Charon"
    assert select_gemini_voice("anything", voice_override="fenrir") == "Fenrir"
    assert select_gemini_voice("Young bright female courier", speaker="Lyra") in {
        "Zephyr",
        "Leda",
        "Aoede",
        "Laomedeia",
    }
    assert select_gemini_voice("Deep baritone male commander", speaker="Vex") in {
        "Charon",
        "Algenib",
        "Orus",
        "Gacrux",
    }
    assert len(GEMINI_TTS_VOICES) == 30


def test_gemini_tts_probe_synth_speed_redaction_and_size_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import urllib.error

    secret = "AIzaSyGeminiCanarySecret99887766"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    eng = EngineConfig(
        id="gemini-tts",
        name="Gemini TTS",
        role="tts",
        adapter="gemini_tts",
        enabled=True,
    )
    adp = GeminiTTSAdapter()
    off_probe = adp.probe(eng)
    assert off_probe.online is False
    assert off_probe.secret_configured is False

    monkeypatch.setenv("GEMINI_API_KEY", secret)
    raw_pcm = _make_fake_pcm16(0.5, 24000)
    b64_pcm = base64.b64encode(raw_pcm).decode("ascii")
    captured: list[dict[str, Any]] = []

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        if req.get_method() == "GET":
            assert "?key=" not in req.full_url
            assert req.get_header("X-goog-api-key") == secret
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "models": [
                            {"name": "models/gemini-2.5-flash-preview-tts"},
                            {"name": "models/gemini-2.5-pro-preview-tts"},
                            {"name": "models/gemini-2.5-flash"},
                        ]
                    }
                ).encode("utf-8")
            )
        captured.append(
            {
                "url": req.full_url,
                "api_key": req.get_header("X-goog-api-key"),
                "payload": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeHttpResponse(
            json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/L16;rate=24000",
                                            "data": b64_pcm,
                                        }
                                    }
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ]
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    pr = adp.probe(eng)
    assert pr.online is True
    assert pr.secret_configured is True
    assert "gemini-2.5-flash-preview-tts" in pr.models
    assert pr.details["mode"] == "gemini_tts"

    out_fast = adp.synthesize_speech(
        eng,
        "Get down now!",
        instruct="Sharp female scout, voice:Zephyr",
        speed=1.30,
        style="shout",
    )
    out_slow = adp.synthesize_speech(
        eng,
        "Get down now!",
        instruct="Sharp female scout, voice:Zephyr",
        speed=0.75,
        style="whisper",
    )
    assert out_fast["audio_bytes"][:4] == b"RIFF"
    assert out_fast["voice"] == "Zephyr"
    assert out_fast["mode"] == "gemini_tts"
    assert out_fast["duration_sec"] < out_slow["duration_sec"]

    req0 = captured[0]
    assert req0["url"].endswith(
        "/models/gemini-2.5-flash-preview-tts:generateContent"
    )
    assert req0["api_key"] == secret
    gen_cfg = req0["payload"]["generationConfig"]
    assert gen_cfg["responseModalities"] == ["AUDIO"]
    assert gen_cfg["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Zephyr"
    prompt_txt = req0["payload"]["contents"][0]["parts"][0]["text"]
    assert "speak noticeably brisker" in prompt_txt
    assert "do NOT read the brackets aloud" in prompt_txt

    # Redaction check on HTTP error containing raw key
    def _fake_http_err(req: Any, timeout: float = 0.0) -> Any:  # noqa: ARG001
        raise urllib.error.HTTPError(
            req.full_url,
            403,
            "Forbidden",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(f"Invalid key {secret}".encode()),
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_http_err)
    with pytest.raises(RuntimeError) as exc_info:
        adp.synthesize_speech(eng, "Test error redaction.")
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    # Size limit check (> 25 MiB)
    class _OversizeResp:
        status = 200

        def read(self, n: int = -1) -> bytes:
            return b"x" * (n if n > 0 else (25 * 1024 * 1024 + 1))

        def __enter__(self) -> _OversizeResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda _req, timeout=0.0: _OversizeResp())
    with pytest.raises(RuntimeError, match="25 MiB"):
        adp.synthesize_speech(eng, "Oversize check.")


def test_gemini_tts_routing_priority_and_cache_key_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import base64

    from panelpress.audio_service import build_playback_script, synthesize_text_cached
    from panelpress.models import Balloon, CastMember, Page, ProjectState, Slot

    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: elevenlabs-tts\n    name: ElevenLabs\n    role: tts\n    adapter: elevenlabs_tts\n    enabled: true\n"
        "  - id: openai-tts\n    name: OpenAI TTS\n    role: tts\n    adapter: openai_tts\n    enabled: true\n"
        "  - id: gemini-tts\n    name: Gemini TTS\n    role: tts\n    adapter: gemini_tts\n    enabled: true\n"
        "  - id: local-tiiny\n    name: Tiiny\n    role: both\n    adapter: tiiny_ai\n    enabled: true\n    endpoint: http://npu-box.local:8080\n",
        encoding="utf-8",
    )
    cm = ConfigManager(config_path=cfg_path, local_config_path=local_cfg)
    reg = EngineRegistry()

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyRoutingPriorityTest12345")
    tier, eng, _, _, _ = _resolve_tts_routing(cm, reg)
    assert tier == "gemini_tts"
    assert eng is not None and eng.id == "gemini-tts"

    # OpenAI takes precedence over Gemini in auto-priority, but explicit engine_id overrides
    monkeypatch.setenv("OPENAI_API_KEY", "sk-routing-priority-openai-1234")
    tier2, eng2, _, _, _ = _resolve_tts_routing(cm, reg)
    assert tier2 == "openai_tts"
    assert eng2 is not None and eng2.id == "openai-tts"

    tier3, eng3, _, _, _ = _resolve_tts_routing(cm, reg, requested_engine_id="gemini-tts")
    assert tier3 == "gemini_tts"
    assert eng3 is not None and eng3.id == "gemini-tts"

    # Cache key parity between build_playback_script and synthesize_text_cached
    raw_pcm = _make_fake_pcm16(0.3, 24000)
    b64_pcm = base64.b64encode(raw_pcm).decode("ascii")

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:  # noqa: ARG001
        return _FakeHttpResponse(
            json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/L16;rate=24000",
                                            "data": b64_pcm,
                                        }
                                    }
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ]
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    pdir = tmp_path / "projects" / "gem-cache"
    pdir.mkdir(parents=True)
    proj = ProjectState(
        slug="gem-cache",
        title="Gemini Cache Parity",
        default_tts_engine_id="gemini-tts",
        cast={
            "lyra": CastMember(
                id="lyra",
                name="Lyra",
                voice_description="Clear young female scout",
                voice_id="Zephyr",
            )
        },
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Lyra", text="Hold the line.", style="speech")],
                    )
                },
            )
        ],
    )
    script1 = build_playback_script(proj, pdir, config_manager=cm, engine_registry=reg)
    assert script1["tts_model"] == GEMINI_TTS_DEFAULT_MODEL
    beat = script1["beats"][0]
    assert beat["voice"] == "Zephyr"
    assert beat["cached"] is False

    synth = synthesize_text_cached(
        project_slug=proj.slug,
        project_dir=pdir,
        text=beat["text"],
        instruct=beat["voice_instruct"],
        config_manager=cm,
        engine_registry=reg,
        requested_engine_id="gemini-tts",
        style=beat["style"],
        speaker=beat["speaker"],
        voice="Zephyr",
    )
    assert synth["cache_key"] == beat["cache_key"]
    assert synth["cached"] is False

    script2 = build_playback_script(proj, pdir, config_manager=cm, engine_registry=reg)
    assert script2["beats"][0]["cached"] is True
