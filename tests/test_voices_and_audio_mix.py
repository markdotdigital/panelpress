"""Tests for distinct voice assignment, Timbre/Chatterbox TTS speed & instructions, DSP, and Audio Drama mix export."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from panelpress.adapters.base import EngineProbeResult
from panelpress.adapters.cloud_tts import OpenAITTSAdapter, select_openai_compat_voice
from panelpress.app import create_app
from panelpress.audio_service import (
    _compute_effective_voice_speed,
    apply_voice_style_dsp,
    assign_distinct_project_voices,
)
from panelpress.models import (
    Balloon,
    CastMember,
    EngineConfig,
    Page,
    ProjectState,
    SfxItem,
    Slot,
)


def _tone_wav(freq_hz: float = 280.0, dur_sec: float = 0.55, sr: int = 24000, amp: float = 0.35) -> bytes:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False)
    sig = amp * np.sin(2.0 * np.pi * freq_hz * t)
    pcm = np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_assign_distinct_project_voices_no_collisions_and_gender_match() -> None:
    proj = ProjectState(
        slug="voice-cast-demo",
        title="Voice Cast Demo",
        cast={
            "claire": CastMember(id="claire", name="Claire", voice_description="Clear young adult woman voice"),
            "elena": CastMember(id="elena", name="Elena", voice_description="Sharp expressive female detective voice"),
            "marcus": CastMember(id="marcus", name="Marcus", voice_description="Deep baritone male commander voice"),
            "liam": CastMember(id="liam", name="Liam", voice_description="Young energetic male courier voice"),
        },
        pages=[Page(page_number=1, template_id="full_bleed_splash_1panel")],
    )
    eng = EngineConfig(
        id="local-kokoro",
        name="Timbre Kokoro",
        role="tts",
        adapter="openai_tts",
        endpoint="http://127.0.0.1:5050/v1",
        default_model="kokoro",
    )
    probed_voices = ["af_heart", "af_bella", "af_aoede", "am_michael", "am_onyx", "bm_george"]
    assigned = assign_distinct_project_voices(proj, eng, available_voices=probed_voices)
    assert len(assigned) == 4
    assert len(set(assigned.values())) == 4, f"Voices collided: {assigned}"
    assert assigned["claire"].startswith(("af_", "bf_"))
    assert assigned["elena"].startswith(("af_", "bf_"))
    assert assigned["marcus"].startswith(("am_", "bm_"))
    assert assigned["liam"].startswith(("am_", "bm_"))


def test_openai_compat_uses_probed_voices_and_calibrated_speed(monkeypatch) -> None:
    eng = EngineConfig(
        id="local-chatterbox",
        name="Timbre Chatterbox",
        role="tts",
        adapter="openai_tts",
        endpoint="http://127.0.0.1:5050/v1",
        default_model="chatterbox",
    )
    picked = select_openai_compat_voice(
        eng,
        "Deep baritone male detective",
        speaker="Deck",
        available_voices=["af_heart", "af_bella", "am_michael", "bm_george"],
    )
    assert picked in {"am_michael", "bm_george"}

    captured_payload: dict = {}

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return _tone_wav()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def _fake_urlopen(req, timeout=90.0):
        import json

        captured_payload.update(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    adp = OpenAITTSAdapter()
    adp.synthesize_speech(
        eng,
        "Watch the corner!",
        model="chatterbox",
        instruct="Urgent sharp male detective shout",
        speaker="Deck",
        voice="bm_george",
        speed=_compute_effective_voice_speed(1.05, "shout"),
    )
    assert captured_payload["voice"] == "bm_george"
    assert captured_payload["speed"] == 1.13
    assert "instructions" not in captured_payload

    eng_inst = eng.model_copy(update={"extra": {"send_instructions": True}})
    captured_payload.clear()
    adp.synthesize_speech(
        eng_inst,
        "Watch the corner!",
        model="chatterbox",
        instruct="Urgent sharp male detective shout",
        speaker="Deck",
        voice="bm_george",
    )
    assert "instructions" in captured_payload


def test_voice_dsp_presence_and_radio_comms_filter() -> None:
    sr = 24000
    t = np.linspace(0.0, 0.45, int(sr * 0.45), endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * 120.0 * t) + 0.25 * np.sin(2.0 * np.pi * 1400.0 * t)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes())
    raw = buf.getvalue()
    normal = apply_voice_style_dsp(raw, "speech", radio_fx=False)
    radio = apply_voice_style_dsp(raw, "speech", radio_fx=True)
    with wave.open(io.BytesIO(normal), "rb") as wn, wave.open(io.BytesIO(radio), "rb") as wr:
        pcm_n = np.frombuffer(wn.readframes(wn.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        pcm_r = np.frombuffer(wr.readframes(wr.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    assert pcm_n.size > 1000
    assert pcm_r.size > 1000
    # Radio filter strongly attenuates 120Hz relative to 1400Hz
    freqs = np.fft.rfftfreq(pcm_n.size, d=1.0 / sr)
    spec_n = np.abs(np.fft.rfft(pcm_n))
    spec_r = np.abs(np.fft.rfft(pcm_r))
    idx_120 = int(np.argmin(np.abs(freqs - 120.0)))
    idx_1400 = int(np.argmin(np.abs(freqs - 1400.0)))
    ratio_n = spec_n[idx_120] / max(1e-6, spec_n[idx_1400])
    ratio_r = spec_r[idx_120] / max(1e-6, spec_r[idx_1400])
    assert ratio_r < ratio_n * 0.35


def test_export_audio_drama_mix_endpoint_creates_mastered_wav(tmp_path: Path, monkeypatch) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    eng = EngineConfig(
        id="fake-kokoro",
        name="Fake Kokoro",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:5050/v1",
        default_model="kokoro",
    )
    app.state.config_manager.upsert_engine(eng)
    registry = app.state.engine_registry
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="fake-kokoro",
            adapter="openai_tts",
            status="online",
            online=True,
            active_model="kokoro",
            details={"voices": ["af_heart", "am_onyx", "bm_george"]},
        ),
    )

    class _FakeTts:
        def synthesize_speech(self, _eng, _text, **_kwargs):
            return {"audio_bytes": _tone_wav(freq_hz=330.0, dur_sec=0.45), "model": "kokoro", "voice": _kwargs.get("voice") or "af_heart"}

    monkeypatch.setattr(registry, "get_tts_adapter", lambda _a: _FakeTts())

    proj = ProjectState(
        slug="drama-mix-test",
        title="Drama Mix Test",
        default_tts_engine_id="fake-kokoro",
        cast={
            "hero": CastMember(id="hero", name="Hero", voice_description="Young bright female courier"),
            "chief": CastMember(id="chief", name="Chief", voice_description="Deep male commander over radio"),
        },
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[
                            Balloon(speaker="Hero", text="Entering the clocktower now."),
                            Balloon(speaker="Chief", text="Copy that, stay sharp.", style="whisper"),
                        ],
                        sfx=[SfxItem(text="CLANG!")],
                    )
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    with TestClient(app) as client:
        ac = client.post("/api/projects/drama-mix-test/playback/auto-cast-voices", json={"overwrite": True})
        assert ac.status_code == 200
        ac_data = ac.json()
        assert len(set(ac_data["cast_voice_ids"].values())) == 2

        mix = client.post(
            "/api/projects/drama-mix-test/playback/export-mix",
            json={"voice_gain": 1.0, "sfx_gain": 0.75, "ambient_gain": 0.2},
        )
        assert mix.status_code == 200
        mdata = mix.json()
        assert mdata["ok"] is True
        assert mdata["spoken_count"] == 2
        assert mdata["sfx_count"] == 1
        assert mdata["duration_sec"] >= 1.5
        out_file = tmp_path / "projects" / "drama-mix-test" / mdata["audio_path"]
        assert out_file.is_file() and out_file.stat().st_size > 20_000

        dl = client.get(mdata["audio_url"])
        assert dl.status_code == 200
        assert dl.content[:4] == b"RIFF"
