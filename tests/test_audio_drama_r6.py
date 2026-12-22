"""Deterministic tests for R6 Motion-Comic Audio Drama DSP, SFX stingers & ambient beds."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from panelpress.adapters import tiiny
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.audio_service import (
    _STYLE_DELIVERY_HINT,
    apply_voice_style_dsp,
    audio_cache_key,
    build_playback_script,
    synthesize_ambient_bed_wav,
    synthesize_sfx_stinger_wav,
    synthesize_text_cached,
)
from panelpress.config import ConfigManager
from panelpress.models import (
    Balloon,
    Caption,
    CastMember,
    ChapterSceneBeat,
    ContinuityState,
    LocationProfile,
    Page,
    PanelRender,
    ProjectState,
    SfxItem,
    Slot,
)


def _decode_pcm16(wav_bytes: bytes) -> tuple[np.ndarray, int, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return arr, sr, nch


def _make_tone_wav(
    freqs: list[tuple[float, float]],
    *,
    duration_sec: float = 0.6,
    sample_rate: int = 24000,
    dc_offset: float = 0.0,
    nchannels: int = 1,
) -> bytes:
    n = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    sig = np.full(n, dc_offset, dtype=np.float64)
    for freq, amp in freqs:
        sig += amp * np.sin(2.0 * np.pi * freq * t)
    if nchannels > 1:
        sig = np.repeat(sig[:, None], nchannels, axis=1).reshape(-1)
    pcm = np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_voice_style_hints_and_dsp_waveforms() -> None:
    assert _STYLE_DELIVERY_HINT["speech"] == ""
    assert "whisper" in _STYLE_DELIVERY_HINT["whisper"].lower()
    assert "shout" in _STYLE_DELIVERY_HINT["shout"].lower()
    assert "monologue" in _STYLE_DELIVERY_HINT["thought"].lower()

    # Mixed low + mid-high speech-like tone with DC offset
    raw_wav = _make_tone_wav([(110.0, 0.35), (1800.0, 0.35)], duration_sec=0.5, dc_offset=0.12)

    wav_speech = apply_voice_style_dsp(raw_wav, "speech")
    wav_whisper = apply_voice_style_dsp(raw_wav, "whisper")
    wav_shout = apply_voice_style_dsp(raw_wav, "shout")
    wav_thought = apply_voice_style_dsp(raw_wav, "thought")

    # All 4 DSP outputs must differ measurably
    assert len({wav_speech, wav_whisper, wav_shout, wav_thought}) == 4

    s_speech, sr, nch = _decode_pcm16(wav_speech)
    s_whisper, _, _ = _decode_pcm16(wav_whisper)
    s_shout, _, _ = _decode_pcm16(wav_shout)
    s_thought, _, _ = _decode_pcm16(wav_thought)
    assert sr == 24000
    assert nch == 1

    # Speech removes DC, levels RMS consistently, and respects 0.90 peak ceiling
    assert abs(float(np.mean(s_speech))) < 0.01
    assert float(np.max(np.abs(s_speech))) <= 0.91
    speech_rms = float(np.sqrt(np.mean(s_speech**2)))
    assert 0.12 <= speech_rms <= 0.24

    # Loud vs quiet speech clips master to closely matched active RMS
    loud_wav = _make_tone_wav([(220.0, 0.75)], duration_sec=0.5)
    quiet_wav = _make_tone_wav([(220.0, 0.08)], duration_sec=0.5)
    s_loud, _, _ = _decode_pcm16(apply_voice_style_dsp(loud_wav, "speech"))
    s_quiet, _, _ = _decode_pcm16(apply_voice_style_dsp(quiet_wav, "speech"))
    rms_loud = float(np.sqrt(np.mean(s_loud**2)))
    rms_quiet = float(np.sqrt(np.mean(s_quiet**2)))
    assert 0.85 <= (rms_quiet / max(1e-9, rms_loud)) <= 1.18
    assert float(np.max(np.abs(s_loud))) <= 0.91
    assert float(np.max(np.abs(s_quiet))) <= 0.91

    # Long leading/trailing dead air trims safely and fades smoothly at edges
    pad_lead = np.zeros(int(0.5 * sr), dtype=np.float64)
    pad_body = 0.25 * np.sin(2.0 * np.pi * 320.0 * np.linspace(0.0, 0.4, int(0.4 * sr), endpoint=False))
    pad_tail = np.zeros(int(0.8 * sr), dtype=np.float64)
    padded = np.concatenate([pad_lead, pad_body, pad_tail])
    pbuf = io.BytesIO()
    with wave.open(pbuf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(padded * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes())
    trimmed_out, _, _ = _decode_pcm16(apply_voice_style_dsp(pbuf.getvalue(), "speech"))
    assert trimmed_out.size < int(0.75 * sr)
    assert trimmed_out.size >= int(0.45 * sr)
    assert abs(float(trimmed_out[0])) < 0.02
    assert abs(float(trimmed_out[-1])) < 0.02

    # Shout has higher RMS than speech and peak <= 0.96
    shout_rms = float(np.sqrt(np.mean(s_shout**2)))
    assert shout_rms > speech_rms
    assert float(np.max(np.abs(s_shout))) <= 0.96

    # Whisper attenuates low frequency (110Hz) vs 1800Hz, stays quieter than speech, peak <= 0.68
    whisper_rms = float(np.sqrt(np.mean(s_whisper**2)))
    assert whisper_rms < speech_rms
    assert float(np.max(np.abs(s_whisper))) <= 0.68

    freqs = np.fft.rfftfreq(s_whisper.size, d=1.0 / sr)
    spec_wh = np.abs(np.fft.rfft(s_whisper))
    spec_sp = np.abs(np.fft.rfft(s_speech))
    spec_th = np.abs(np.fft.rfft(s_thought))
    low_idx = int(np.argmin(np.abs(freqs - 110.0)))
    high_idx = int(np.argmin(np.abs(freqs - 1800.0)))
    low_ratio_wh = spec_wh[low_idx] / max(1e-9, spec_wh[high_idx])
    low_ratio_sp = spec_sp[low_idx] / max(1e-9, spec_sp[high_idx])
    assert low_ratio_wh < low_ratio_sp * 0.5
    # Thought preserves mid-high vocal clarity (not crushed by low-pass)
    assert spec_th[high_idx] > spec_sp[high_idx] * 0.6

    # Thought creates subtle diffused reflection tail at 48ms and 96ms on a short pulse
    n_pulse = int(0.4 * sr)
    pulse = np.zeros(n_pulse, dtype=np.float64)
    pulse[: int(0.01 * sr)] = 0.6 * np.sin(2.0 * np.pi * 600.0 * np.linspace(0.0, 0.01, int(0.01 * sr), endpoint=False))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(pulse * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes())
    thought_pulse, _, _ = _decode_pcm16(apply_voice_style_dsp(buf.getvalue(), "thought"))
    tap1 = int(0.048 * sr)
    tap2 = int(0.096 * sr)
    assert float(np.max(np.abs(thought_pulse[tap1 : tap1 + 200]))) > 0.05
    assert float(np.max(np.abs(thought_pulse[tap2 : tap2 + 200]))) > 0.03

    # Edge cases: stereo silence-padded, silence, and malformed bytes never crash
    stereo_padded = np.stack([padded, padded * 0.5], axis=1).reshape(-1)
    sbuf = io.BytesIO()
    with wave.open(sbuf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(stereo_padded * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes())
    stereo_out, _, out_ch = _decode_pcm16(apply_voice_style_dsp(sbuf.getvalue(), "whisper"))
    assert out_ch == 2
    assert stereo_out.size % 2 == 0
    assert (stereo_out.size // 2) < int(0.75 * sr)

    silent_wav = _make_tone_wav([], duration_sec=0.1)
    silent_out, _, _ = _decode_pcm16(apply_voice_style_dsp(silent_wav, "shout"))
    assert float(np.max(np.abs(silent_out))) == 0.0
    assert apply_voice_style_dsp(b"not-a-wav", "whisper") == b"not-a-wav"


def test_audio_cache_key_style_and_synthesize_text_cached(monkeypatch, tmp_path: Path) -> None:
    k_default = audio_cache_key("m1", "Calm narrator", "Hello docks")
    k_speech = audio_cache_key("m1", "Calm narrator", "Hello docks", style="speech")
    k_whisper = audio_cache_key("m1", "Calm narrator", "Hello docks", style="whisper")
    k_shout = audio_cache_key("m1", "Calm narrator", "Hello docks", style="shout")
    k_thought = audio_cache_key("m1", "Calm narrator", "Hello docks", style="thought")
    assert k_default == k_speech
    assert len({k_speech, k_whisper, k_shout, k_thought}) == 4

    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: tiiny-tts\n    name: Tiiny NPU\n    role: both\n    adapter: tiiny_ai\n"
        "    enabled: true\n    endpoint: http://npu-box.local:8080\n",
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(cfg_path, local_cfg)
    reg = EngineRegistry()
    proj_dir = tmp_path / "projects" / "demo"
    proj_dir.mkdir(parents=True)

    raw_wav = _make_tone_wav([(220.0, 0.5), (1600.0, 0.5)], duration_sec=0.4)
    seen_instructs: list[str] = []

    def fake_synth(self, engine, text, **kwargs):
        del self, engine, text
        seen_instructs.append(str(kwargs.get("instruct") or ""))
        return {
            "audio_bytes": raw_wav,
            "mime_type": "audio/wav",
            "duration_sec": 0.4,
            "model": tiiny.TIINY_TTS_VOICEDESIGN_MODEL,
        }

    monkeypatch.setattr(tiiny.TiinyAdapter, "synthesize_speech", fake_synth)

    res_wh = synthesize_text_cached(
        project_slug="demo",
        project_dir=proj_dir,
        text="Listen closely.",
        instruct="Gruff detective",
        config_manager=cfg_mgr,
        engine_registry=reg,
        style="whisper",
    )
    assert res_wh["cached"] is False
    assert res_wh["style"] == "whisper"
    assert _STYLE_DELIVERY_HINT["whisper"] in seen_instructs[0]

    cached_path = proj_dir / "audio" / f"{res_wh['cache_key']}.wav"
    assert cached_path.is_file()
    disk_bytes = cached_path.read_bytes()
    assert disk_bytes != raw_wav
    pcm_disk, _, _ = _decode_pcm16(disk_bytes)
    assert float(np.max(np.abs(pcm_disk))) <= 0.69

    # Calling again with identical style + already-hinted instruct hits cache immediately
    res_hit = synthesize_text_cached(
        project_slug="demo",
        project_dir=proj_dir,
        text="Listen closely.",
        instruct=seen_instructs[0],
        config_manager=cfg_mgr,
        engine_registry=reg,
        style="whisper",
    )
    assert res_hit["cached"] is True
    assert res_hit["cache_key"] == res_wh["cache_key"]
    assert len(seen_instructs) == 1


def test_procedural_sfx_and_ambient_bed_generators() -> None:
    sfx_samples = {
        "impact": synthesize_sfx_stinger_wav("THUD"),
        "whoosh": synthesize_sfx_stinger_wav("WHOOSH"),
        "crack_zap": synthesize_sfx_stinger_wav("ZAP"),
        "creak_ambience": synthesize_sfx_stinger_wav("CREAK"),
        "chime": synthesize_sfx_stinger_wav("CHIME"),
    }
    # Deterministic
    assert synthesize_sfx_stinger_wav("THUD") == sfx_samples["impact"]
    # Distinct across categories
    assert len(set(sfx_samples.values())) == 5
    for _cat, wav_bytes in sfx_samples.items():
        assert wav_bytes[:4] == b"RIFF"
        pcm, sr, nch = _decode_pcm16(wav_bytes)
        assert sr == 24000
        assert nch == 1
        assert 0.02 < float(np.sqrt(np.mean(pcm**2))) <= 0.16
        assert float(np.max(np.abs(pcm))) <= 0.70

    moods = ["rain", "neon_city", "forest_wind", "water_canal", "ember_fire", "noir_interior", "action_drone"]
    amb_samples = {m: synthesize_ambient_bed_wav(m, duration_sec=2.0) for m in moods}
    assert synthesize_ambient_bed_wav("rain", duration_sec=2.0) == amb_samples["rain"]
    assert len(set(amb_samples.values())) == 7
    assert synthesize_ambient_bed_wav("misty lantern river canal", duration_sec=2.0) == amb_samples["water_canal"]
    assert synthesize_ambient_bed_wav("crackling ember shrine", duration_sec=2.0) == amb_samples["ember_fire"]
    for _mood, wav_bytes in amb_samples.items():
        assert wav_bytes[:4] == b"RIFF"
        pcm, sr, _ = _decode_pcm16(wav_bytes)
        assert pcm.size == int(2.0 * sr)
        # Low atmospheric bed amplitude
        assert 0.05 <= float(np.max(np.abs(pcm))) <= 0.22
        # Loop boundary smoothness: periodic synthesis keeps wrap jump small
        assert abs(float(pcm[-1] - pcm[0])) < 0.08


def test_build_playback_script_sfx_speaker_empty_and_location_ambient_beds(tmp_path: Path) -> None:
    proj = ProjectState(
        slug="drama-test",
        title="Neon Rain",
        locations={
            "dock": LocationProfile(
                id="dock",
                name="Harbor Dock",
                ambient_mood="rainy neon dock",
            ),
            "forest": LocationProfile(
                id="forest",
                name="Whispering Woods",
                lighting_mood="cool misty forest wind",
            ),
            "cafe": LocationProfile(
                id="cafe",
                name="Midnight Diner",
                visual_description="quiet noir interior cafe at 2am",
            ),
        },
        continuity=ContinuityState(active_location_id="cafe"),
        chapter_outline=[
            ChapterSceneBeat(
                title="Woods Pursuit",
                page_start=1,
                page_end=1,
                location_id="forest",
            )
        ],
        cast={
            "rue": CastMember(id="rue", name="Rue", voice_description="Gravelly noir detective"),
        },
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        location_id="dock",
                        captions=[Caption(text="The storm broke over Pier 9.")],
                        balloons=[Balloon(speaker="Rue", text="Keep quiet.", style="whisper")],
                        sfx=[SfxItem(text="CRASH")],
                    ),
                    "s2": Slot(
                        slot_id="s2",
                        panel_id="p1_s2",
                        # Inherits chapter_outline page 1 location_id='forest'
                        renders=[
                            PanelRender(
                                render_id="r1",
                                image_path="panels/p1_s2_r1.png",
                                width=512,
                                height=512,
                                seed=1,
                                engine_id="blueprint-local",
                            )
                        ],
                        active_render_id="r1",
                    ),
                    "s3": Slot(
                        slot_id="s3",
                        panel_id="p1_s3",
                        sfx=[SfxItem(text="WHOOSH")],
                    ),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )

    script = build_playback_script(proj, tmp_path, include_sfx=True)
    assert "ambient_beds" in script
    assert "dock" in script["ambient_beds"]
    assert "forest" in script["ambient_beds"]

    beats = script["beats"]
    kinds = [b["kind"] for b in beats]
    assert "caption" in kinds
    assert "balloon" in kinds
    assert "sfx" in kinds
    assert "silent_panel" in kinds

    # Every beat carries location_id, ambient_mood, and a materialized ambient_bed_url
    for b in beats:
        assert b["ambient_mood"]
        assert b["ambient_bed_url"].startswith("/api/projects/drama-test/files/audio/amb_")
        fname = b["ambient_bed_url"].rsplit("/", 1)[-1]
        assert (tmp_path / "audio" / fname).is_file()

    # s1 beats use dock ambient mood
    s1_beats = [b for b in beats if b["slot_id"] == "s1"]
    assert all(b["location_id"] == "dock" for b in s1_beats)
    assert all(b["ambient_mood"] == "rainy neon dock" for b in s1_beats)

    # s2 silent_panel inherits chapter_outline 'forest'
    silent_beats = [b for b in beats if b["kind"] == "silent_panel"]
    assert len(silent_beats) == 1
    assert silent_beats[0]["location_id"] == "forest"
    assert silent_beats[0]["ambient_mood"] == "cool misty forest wind"

    # Uncached balloon beat must report cached=False (preserving test_audio_playback contract)
    balloon = next(b for b in beats if b["kind"] == "balloon")
    assert balloon["cached"] is False
    assert balloon["style"] == "whisper"

    # SFX beats emit speaker="" and sfx_<hash> cache_key
    sfx_beats = [b for b in beats if b["kind"] == "sfx"]
    assert len(sfx_beats) == 2
    for sb in sfx_beats:
        assert sb["speaker"] == ""
        assert sb["style"] == "speech"
        assert sb["cache_key"].startswith("sfx_")
        assert sb["sfx_text"] in {"CRASH", "WHOOSH"}
        assert sb["cached"] is False


def test_audio_api_synthesizes_sfx_without_tiiny_and_applies_style_dsp(monkeypatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n"
        "  - id: tiiny-tts\n    name: Tiiny NPU\n    role: both\n    adapter: tiiny_ai\n"
        "    enabled: true\n    endpoint: http://npu-box.local:8080\n",
        encoding="utf-8",
    )
    app = create_app(config_path=cfg_path, local_config_path=local_cfg, projects_dir=projects_dir)
    client = TestClient(app)

    create_res = client.post(
        "/api/projects",
        json={
            "slug": "drama-api",
            "title": "Audio Drama",
            "page_count": 1,
            "initial_template": "turning_point_4panel",
        },
    )
    assert create_res.status_code == 201

    pjson = json.loads((projects_dir / "drama-api" / "project.json").read_text(encoding="utf-8"))
    pjson["locations"] = {
        "alley": {
            "id": "alley",
            "name": "Neon Alley",
            "ambient_mood": "neon_city",
        }
    }
    pjson["continuity"]["active_location_id"] = "alley"
    pjson["cast"] = {
        "rue": {"id": "rue", "name": "Rue", "voice_description": "Sharp detective voice"}
    }
    pjson["pages"][0]["slots"]["s1"]["balloons"] = [
        {"speaker": "Rue", "text": "Stay down!", "style": "shout"},
        {"speaker": "Rue", "text": "Someone is behind us...", "style": "whisper"},
    ]
    pjson["pages"][0]["slots"]["s1"]["sfx"] = [{"text": "ZAP"}]
    pjson["pages"][0]["slots"]["s2"]["renders"] = [
        {
            "render_id": "r1",
            "image_path": "panels/p1_s2_r1.png",
            "width": 512,
            "height": 512,
            "seed": 11,
            "engine_id": "blueprint-local",
        }
    ]
    pjson["pages"][0]["slots"]["s2"]["active_render_id"] = "r1"
    (projects_dir / "drama-api" / "project.json").write_text(json.dumps(pjson), encoding="utf-8")

    script_res = client.get("/api/projects/drama-api/playback/script")
    assert script_res.status_code == 200
    script_data = script_res.json()
    beats = script_data["beats"]
    shout_beat = next(b for b in beats if b["kind"] == "balloon" and b["style"] == "shout")
    whisper_beat = next(b for b in beats if b["kind"] == "balloon" and b["style"] == "whisper")
    sfx_beat = next(b for b in beats if b["kind"] == "sfx")
    silent_beat = next(b for b in beats if b["kind"] == "silent_panel")

    assert shout_beat["cached"] is False
    assert sfx_beat["speaker"] == ""
    assert sfx_beat["ambient_bed_url"].startswith("/api/projects/drama-api/files/audio/amb_")

    # Verify ambient bed WAV is immediately servable
    amb_resp = client.get(sfx_beat["ambient_bed_url"])
    assert amb_resp.status_code == 200
    assert amb_resp.content[:4] == b"RIFF"

    # Synthesize SFX + silent_panel while Tiiny raises if touched!
    def fail_if_tiiny_called(*args, **kwargs):
        raise AssertionError("Tiiny TTS must not be called for procedural SFX or silent panels")

    monkeypatch.setattr(tiiny.TiinyAdapter, "synthesize_speech", fail_if_tiiny_called)
    sfx_res = client.post(
        "/api/projects/drama-api/playback/synthesize",
        json={"beat_ids": [sfx_beat["beat_id"], silent_beat["beat_id"]]},
    )
    assert sfx_res.status_code == 200
    sfx_body = sfx_res.json()
    assert sfx_body["audio_url"].startswith("/api/projects/drama-api/files/audio/sfx_")
    assert sfx_body["results"][1]["ambient_bed_url"] == silent_beat["ambient_bed_url"]

    sfx_wav = client.get(sfx_body["audio_url"])
    assert sfx_wav.status_code == 200
    assert sfx_wav.content[:4] == b"RIFF"

    # Now synthesize shout + whisper balloon beats via fake Tiiny TTS and confirm style DSP differentiation
    raw_wav = _make_tone_wav([(120.0, 0.4), (1500.0, 0.4)], duration_sec=0.45)
    tts_calls: list[dict[str, str]] = []

    def fake_tiiny_tts(self, engine, text, **kwargs):
        del self, engine
        tts_calls.append({"text": text, "instruct": str(kwargs.get("instruct") or "")})
        return {
            "audio_bytes": raw_wav,
            "mime_type": "audio/wav",
            "duration_sec": 0.45,
            "model": tiiny.TIINY_TTS_VOICEDESIGN_MODEL,
        }

    monkeypatch.setattr(tiiny.TiinyAdapter, "synthesize_speech", fake_tiiny_tts)
    bal_res = client.post(
        "/api/projects/drama-api/playback/synthesize",
        json={"beat_ids": [shout_beat["beat_id"], whisper_beat["beat_id"]]},
    )
    assert bal_res.status_code == 200
    bal_results = bal_res.json()["results"]
    assert len(tts_calls) == 2
    assert _STYLE_DELIVERY_HINT["shout"] in tts_calls[0]["instruct"]
    assert _STYLE_DELIVERY_HINT["whisper"] in tts_calls[1]["instruct"]

    shout_wav = client.get(bal_results[0]["audio_url"]).content
    whisper_wav = client.get(bal_results[1]["audio_url"]).content
    assert shout_wav != whisper_wav
    pcm_sh, _, _ = _decode_pcm16(shout_wav)
    pcm_wh, _, _ = _decode_pcm16(whisper_wav)
    assert float(np.max(np.abs(pcm_sh))) > float(np.max(np.abs(pcm_wh)))

    # Subsequent GET /playback/script reports both SFX and balloons as cached
    script_after = client.get("/api/projects/drama-api/playback/script").json()["beats"]
    assert next(b for b in script_after if b["kind"] == "sfx")["cached"] is True
    assert all(b["cached"] is True for b in script_after if b["kind"] == "balloon")
