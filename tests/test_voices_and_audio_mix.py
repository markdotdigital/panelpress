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
    measure_ffmpeg_ebur128,
)
from panelpress.compositor.video_export import (
    export_episode_reel_video,
    export_motion_comic_video,
    resolve_ffmpeg_binary,
)
from panelpress.models import (
    Balloon,
    CastMember,
    EngineConfig,
    Page,
    PanelRender,
    ProjectState,
    SfxItem,
    Slot,
)
from panelpress.score_synth import (
    SCORE_SYNTH_VERSION,
    SCORE_THEMES,
    synthesize_music_score_wav,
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


def test_score_synth_v3_all_themes_loop_seamless_warmth_and_peak_ceiling() -> None:
    assert SCORE_SYNTH_VERSION == "v3"
    assert len(SCORE_THEMES) == 10
    for theme in SCORE_THEMES:
        wav_bytes = synthesize_music_score_wav(theme, duration_sec=4.0, sample_rate=24000, stereo=True)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getframerate() == 24000
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        stereo = raw.reshape(-1, 2)
        rms = float(np.sqrt(np.mean(stereo * stereo)))
        peak = float(np.max(np.abs(stereo)))
        assert 0.04 <= rms <= 0.16, f"{theme}: RMS {rms:.4f} out of range"
        assert peak <= 0.48, f"{theme}: peak {peak:.4f} exceeded 0.48"

        # Loop seam check: jump across wrap boundary must stay smooth relative to interior steps
        for ch in range(2):
            sig = stereo[:, ch]
            interior_diff = float(np.percentile(np.abs(np.diff(sig)), 99))
            seam_diff = abs(float(sig[0]) - float(sig[-1]))
            assert seam_diff <= max(0.12, interior_diff * 3.5), f"{theme} ch={ch} seam jump {seam_diff:.4f}"

        # Gentle >7.5 kHz HF rolloff check: high-band energy stays well below low/mid warmth
        mono = stereo.mean(axis=1)
        freqs = np.fft.rfftfreq(mono.size, d=1.0 / 24000.0)
        mag2 = np.abs(np.fft.rfft(mono)) ** 2
        low_mid = float(np.sum(mag2[(freqs >= 60.0) & (freqs <= 3500.0)]))
        high_air = float(np.sum(mag2[freqs >= 7500.0]))
        assert high_air < low_mid * 0.05, f"{theme}: excessive >7.5kHz brightness"


def test_measure_ffmpeg_ebur128_parsing_and_video_export_mix_analysis(
    tmp_path: Path, monkeypatch
) -> None:
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_tone_wav(320.0, 0.5))

    # Graceful None when ffmpeg is unavailable
    monkeypatch.setattr("panelpress.compositor.video_export.resolve_ffmpeg_binary", lambda: None)
    assert measure_ffmpeg_ebur128(wav_path) is None
    assert measure_ffmpeg_ebur128(tmp_path / "missing.wav", ffmpeg_bin="ffmpeg") is None

    # Deterministic parsing of ffmpeg ebur128 Summary block
    class _FakeProc:
        returncode = 0
        stderr = (
            b"[Parsed_ebur128_0 @ 0x1] t: 0.4 M: -15.2 S: -15.2 I: -15.2 LUFS\n"
            b"[Parsed_ebur128_0 @ 0x1] Summary:\n\n"
            b"  Integrated loudness:\n"
            b"    I:         -14.3 LUFS\n"
            b"    Threshold: -24.5 LUFS\n\n"
            b"  Loudness range:\n"
            b"    LRA:         4.6 LU\n\n"
            b"  True peak:\n"
            b"    Peak:       -1.7 dBFS\n"
        )

    monkeypatch.setattr("panelpress.audio_service.subprocess.run", lambda *a, **kw: _FakeProc())
    parsed = measure_ffmpeg_ebur128(wav_path, ffmpeg_bin="fake-ffmpeg")
    assert parsed == {
        "ebur128_integrated_lufs": -14.3,
        "ebur128_lra_lu": 4.6,
        "ebur128_true_peak_dbtp": -1.7,
    }

    # Restore real subprocess.run & resolve_ffmpeg_binary for live video export verification when available
    monkeypatch.undo()
    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin:
        return

    real_eb = measure_ffmpeg_ebur128(wav_path, ffmpeg_bin=ffmpeg_bin)
    assert real_eb is not None
    assert real_eb["ebur128_integrated_lufs"] is not None
    assert real_eb["ebur128_true_peak_dbtp"] is not None

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    eng = EngineConfig(
        id="fake-tts",
        name="Fake TTS",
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
            engine_id="fake-tts",
            adapter="openai_tts",
            status="online",
            online=True,
            active_model="kokoro",
            details={"voices": ["af_heart"]},
        ),
    )

    class _FakeTts:
        def synthesize_speech(self, _eng, _text, **_kwargs):
            return {"audio_bytes": _tone_wav(freq_hz=350.0, dur_sec=0.5), "model": "kokoro", "voice": "af_heart"}

    monkeypatch.setattr(registry, "get_tts_adapter", lambda _a: _FakeTts())

    from PIL import Image

    pdir = app.state.project_store.project_dir("ebur-video-test")
    panel_p = pdir / "panels" / "p1_s1.png"
    panel_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (40, 60, 90)).save(panel_p, format="PNG")

    proj = ProjectState(
        slug="ebur-video-test",
        title="EBUR Video Test",
        default_tts_engine_id="fake-tts",
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        active_render_id="r1",
                        renders=[
                            PanelRender(
                                render_id="r1",
                                image_path="panels/p1_s1.png",
                                width=512,
                                height=512,
                                seed=1,
                                engine_id="blueprint-local",
                            )
                        ],
                        balloons=[Balloon(speaker="Hero", text="Audio loudness check.")],
                    )
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    mc_res = export_motion_comic_video(
        slug="ebur-video-test",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=registry,
        fps=12,
        include_music=True,
        music_gain=0.45,
        include_ambient=False,
    )
    ma = mc_res.get("mix_analysis")
    assert isinstance(ma, dict)
    assert ma.get("ebur128_integrated_lufs") is not None
    assert ma.get("ebur128_true_peak_dbtp") is not None
    assert ma["ebur128_true_peak_dbtp"] <= -0.3

    reel_res = export_episode_reel_video(
        primary_slug="ebur-video-test",
        chapter_slugs=["ebur-video-test"],
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=registry,
        fps=12,
        include_chapter_bumpers=False,
        include_music=True,
        music_gain=0.45,
        include_ambient=False,
    )
    rma = reel_res.get("mix_analysis")
    assert isinstance(rma, dict)
    assert rma.get("ebur128_integrated_lufs") is not None
    assert rma.get("ebur128_true_peak_dbtp") is not None
    assert rma["ebur128_true_peak_dbtp"] <= -0.3
