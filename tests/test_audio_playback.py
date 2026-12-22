"""Tests for Tiiny VoiceDesign TTS, voice casting, and comic playback script/cache API."""

from __future__ import annotations

import io
import json
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from panelpress.adapters import tiiny
from panelpress.app import create_app
from panelpress.audio_service import build_playback_script
from panelpress.models import Balloon, Caption, CastMember, Page, ProjectState, SfxItem, Slot


def _make_wav_bytes(duration_sec: float = 0.6, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([900] * n_frames)))
    return buf.getvalue()


def test_synthesize_tiiny_speech_voicedesign_never_sends_alloy(monkeypatch) -> None:
    captured_reqs: list[tuple[str, dict]] = []
    sample_wav = _make_wav_bytes(0.75)

    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda *_a, **_kw: {
            "up": True,
            "url": "http://npu-box.local:8080",
            "npu_used": 48,
            "npu_cap": 88,
            "running_models": ["orcarouter/Qwen4-35B-A3B-Uncensored", tiiny.TIINY_TTS_VOICEDESIGN_MODEL],
            "running_chat_models": ["orcarouter/Qwen4-35B-A3B-Uncensored"],
            "running_tts_models": [tiiny.TIINY_TTS_VOICEDESIGN_MODEL],
            "chat_models": ["orcarouter/Qwen4-35B-A3B-Uncensored"],
            "tts_models": [tiiny.TIINY_TTS_VOICEDESIGN_MODEL],
            "model_npu_map": {tiiny.TIINY_TTS_VOICEDESIGN_MODEL: 8},
        },
    )

    def fake_bytes(method, url, payload=None, headers=None, timeout=120.0):
        del method, headers, timeout
        captured_reqs.append((url, payload))
        return sample_wav

    monkeypatch.setattr(tiiny, "_http_bytes", fake_bytes)

    res = tiiny.synthesize_tiiny_speech(
        "http://npu-box.local:8080",
        "Don't touch the espresso machine.",
        instruct="Smoky gruff raccoon detective, measured cynical baritone.",
        voice="alloy",  # Must be stripped/ignored for VoiceDesign
    )
    assert res["mime_type"] == "audio/wav"
    assert abs(res["duration_sec"] - 0.75) < 0.05
    req_url, req_payload = captured_reqs[0]
    assert req_url.endswith("/v1/audio/speech")
    assert "voice" not in req_payload
    assert req_payload["model"] == tiiny.TIINY_TTS_VOICEDESIGN_MODEL
    assert "gruff raccoon" in req_payload["instruct"]


def test_build_playback_script_ltr_rtl_and_single_voice(tmp_path: Path) -> None:
    slots = {
        "s1": Slot(
            slot_id="s1",
            panel_id="p1_s1",
            character_profile_ids=["rue"],
            captions=[Caption(text="Rain hammers the docks.")],
            balloons=[
                Balloon(
                    speaker="Rue",
                    text="Left bubble!",
                    style="whisper",
                    coords=(0.1, 0.1, 0.45, 0.3),
                ),
                Balloon(
                    speaker="Owl",
                    text="Right bubble!",
                    style="shout",
                    coords=(0.55, 0.1, 0.9, 0.3),
                ),
            ],
            sfx=[SfxItem(text="THUD")],
        ),
        "s2": Slot(slot_id="s2", panel_id="p1_s2", chunks=["wide shot", "", "", ""]),
        "s3": Slot(slot_id="s3", panel_id="p1_s3", chunks=["close up", "", "", ""]),
        "s4": Slot(slot_id="s4", panel_id="p1_s4", chunks=["insert", "", "", ""]),
    }
    proj = ProjectState(
        slug="noir-rtl",
        title="Espresso Noir",
        render_mode="bw_manga",
        reading_direction="rtl",
        cast={
            "rue": CastMember(
                id="rue",
                name="Rue",
                voice_description="Gruff street-smart noir private eye, raspy mid-low voice",
            ),
            "owl": CastMember(
                id="owl",
                name="Owl",
                voice_description="Deep aristocratic mob boss baritone, cold slow cadence",
            ),
        },
        pages=[Page(page_number=1, template_id="turning_point_4panel", slots=slots)],
    )
    script_rtl = build_playback_script(proj, tmp_path, voice_mode="cast", include_sfx=True)
    # RTL flips top row (s2 before s1) and within s1 puts right bubble ("Right bubble!") before left bubble!
    spoken_texts = [b["text"] for b in script_rtl["beats"] if b["kind"] == "balloon"]
    assert spoken_texts == ["Right bubble!", "Left bubble!"]
    assert script_rtl["beats"][0]["kind"] == "caption"
    assert script_rtl["beats"][1]["style"] == "shout"
    assert "baritone" in script_rtl["beats"][1]["voice_instruct"]
    assert script_rtl["beats"][2]["style"] == "whisper"
    assert "hushed" in script_rtl["beats"][2]["voice_instruct"]
    assert script_rtl["beats"][-1]["kind"] == "sfx"

    # Single voice mode uses identical base narrator voice across speakers
    script_single = build_playback_script(
        proj,
        tmp_path,
        voice_mode="single",
        single_voice_instruct="Deep warm audiobook narrator",
        include_sfx=False,
    )
    balloons_single = [b for b in script_single["beats"] if b["kind"] == "balloon"]
    assert all("Deep warm audiobook narrator" in b["voice_instruct"] for b in balloons_single)
    assert not any(b["kind"] == "sfx" for b in script_single["beats"])


def test_playback_api_synthesizes_caches_and_falls_back_gracefully(monkeypatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n"
        "  - id: tiiny-tts\n    name: Tiiny NPU\n    role: both\n    adapter: tiiny_ai\n    enabled: true\n    endpoint: http://npu-box.local:8080\n",
        encoding="utf-8",
    )
    app = create_app(config_path=cfg_path, local_config_path=local_cfg, projects_dir=projects_dir)
    client = TestClient(app)

    create_res = client.post(
        "/api/projects",
        json={
            "slug": "voice-comic",
            "title": "Voice Test",
            "reading_direction": "rtl",
            "narrator_voice_description": "Velvet late-night noir narrator",
            "page_count": 1,
            "initial_template": "turning_point_4panel",
        },
    )
    assert create_res.status_code == 201
    assert create_res.json()["project"]["reading_direction"] == "rtl"
    assert create_res.json()["project"]["narrator_voice_description"] == "Velvet late-night noir narrator"

    patch_res = client.patch(
        "/api/projects/voice-comic",
        json={
            "cast": {
                "rue": {
                    "id": "rue",
                    "name": "Rue",
                    "voice_description": "Gravelly private-eye raccoon voice",
                }
            }
        },
    )
    assert patch_res.status_code == 200

    pjson = json.loads((projects_dir / "voice-comic" / "project.json").read_text(encoding="utf-8"))
    pjson["pages"][0]["slots"]["s1"]["balloons"] = [
        {"speaker": "Rue", "text": "Who took my espresso portafilter?", "style": "speech"}
    ]
    (projects_dir / "voice-comic" / "project.json").write_text(json.dumps(pjson), encoding="utf-8")

    script_res = client.get("/api/projects/voice-comic/playback/script")
    assert script_res.status_code == 200
    beats = script_res.json()["beats"]
    assert len(beats) == 1
    assert beats[0]["voice_instruct"] == "Gravelly private-eye raccoon voice"
    assert beats[0]["cached"] is False

    # Synthesize with fake Tiiny TTS returning WAV
    synth_calls = 0
    wav_bytes = _make_wav_bytes(0.8)

    def fake_synth(self, engine, text, **kwargs):
        nonlocal synth_calls
        del self, engine, text, kwargs
        synth_calls += 1
        return {
            "audio_bytes": wav_bytes,
            "mime_type": "audio/wav",
            "duration_sec": 0.8,
            "model": tiiny.TIINY_TTS_VOICEDESIGN_MODEL,
        }

    monkeypatch.setattr(tiiny.TiinyAdapter, "synthesize_speech", fake_synth)

    s1 = client.post(
        "/api/projects/voice-comic/playback/synthesize",
        json={"beat_id": beats[0]["beat_id"]},
    )
    assert s1.status_code == 200
    body1 = s1.json()
    assert body1["cached"] is False
    assert body1["audio_url"].startswith("/api/projects/voice-comic/files/audio/")
    assert synth_calls == 1

    # Second call serves directly from content-addressed disk cache without hitting NPU again
    s2 = client.post(
        "/api/projects/voice-comic/playback/synthesize",
        json={"beat_id": beats[0]["beat_id"]},
    )
    assert s2.status_code == 200
    assert s2.json()["cached"] is True
    assert synth_calls == 1

    # Verify served WAV is downloadable via /files/audio/...
    wav_resp = client.get(body1["audio_url"])
    assert wav_resp.status_code == 200
    assert wav_resp.content[:4] == b"RIFF"

    # Voice audition preview falls back cleanly to browser_speech if Tiiny errors
    def boom_synth(self, engine, text, **kwargs):
        raise RuntimeError("Tiiny sleeping")

    monkeypatch.setattr(tiiny.TiinyAdapter, "synthesize_speech", boom_synth)
    prev_res = client.post(
        "/api/projects/voice-comic/playback/voice-preview",
        json={"text": "Testing fallback voice", "instruct": "Calm narrator"},
    )
    assert prev_res.status_code == 200
    assert prev_res.json()["fallback_mode"] == "browser_speech"
    assert prev_res.json()["audio_url"] is None


def test_rtl_floating_insets_follow_parent_panel_order() -> None:
    from panelpress.audio_service import _ordered_template_slots

    climax_rtl = [s["slot_id"] for s in _ordered_template_slots("climax_resolution_spread", "rtl")]
    assert climax_rtl == ["s1", "s2", "s4", "s3"]

    tp_rtl = [s["slot_id"] for s in _ordered_template_slots("turning_point_4panel", "rtl")]
    assert tp_rtl == ["s2", "s1", "s3", "s4"]
