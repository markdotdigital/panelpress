"""Tests for per-line audio clip regeneration (force=True) via service and API."""

from __future__ import annotations

import io
import struct
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.audio_service import synthesize_text_cached
from panelpress.config import ConfigManager
from panelpress.models import Balloon, EngineConfig, Page, ProjectState, SfxItem, Slot


def _make_wav_bytes(amplitude: int = 900, duration_sec: float = 0.25, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([amplitude] * n_frames)))
    return buf.getvalue()


class _FakeTtsAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def synthesize_speech(self, _engine, _text, **_kwargs):
        self.calls += 1
        dur = 0.25 + (self.calls - 1) * 0.15
        return {
            "audio_bytes": _make_wav_bytes(amplitude=900, duration_sec=dur),
            "mime_type": "audio/wav",
            "duration_sec": dur,
            "model": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        }


def test_synthesize_text_cached_force_regenerates_single_clip(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_mgr = ConfigManager(cfg_path)
    cfg_mgr.upsert_engine(
        EngineConfig(
            id="tiiny-tts",
            name="Tiiny Test",
            role="both",
            adapter="tiiny_ai",
            endpoint="http://npu-box.local:8080",
            enabled=True,
        )
    )

    registry = EngineRegistry()
    fake_adapter = _FakeTtsAdapter()
    monkeypatch.setattr(registry, "get_writer_adapter", lambda name: fake_adapter if name == "tiiny_ai" else None)

    pdir = tmp_path / "proj"
    pdir.mkdir(parents=True, exist_ok=True)

    # First call synthesizes and stores clip
    res1 = synthesize_text_cached(
        project_slug="demo-clips",
        project_dir=pdir,
        text="Hold the clockwork gate.",
        instruct="Warm composed narrator",
        config_manager=cfg_mgr,
        engine_registry=registry,
        force=False,
    )
    assert res1["ok"] is True
    assert res1["cached"] is False
    assert fake_adapter.calls == 1
    wav_path = pdir / "audio" / f"{res1['cache_key']}.wav"
    assert wav_path.is_file()
    first_bytes = wav_path.read_bytes()

    # Second call with force=False hits cache without calling adapter
    res2 = synthesize_text_cached(
        project_slug="demo-clips",
        project_dir=pdir,
        text="Hold the clockwork gate.",
        instruct="Warm composed narrator",
        config_manager=cfg_mgr,
        engine_registry=registry,
        force=False,
    )
    assert res2["cached"] is True
    assert res2["cache_key"] == res1["cache_key"]
    assert fake_adapter.calls == 1
    assert wav_path.read_bytes() == first_bytes

    # Third call with force=True re-synthesizes and overwrites ONLY that clip
    res3 = synthesize_text_cached(
        project_slug="demo-clips",
        project_dir=pdir,
        text="Hold the clockwork gate.",
        instruct="Warm composed narrator",
        config_manager=cfg_mgr,
        engine_registry=registry,
        force=True,
    )
    assert res3["cached"] is False
    assert res3["cache_key"] == res1["cache_key"]
    assert fake_adapter.calls == 2
    assert wav_path.read_bytes() != first_bytes


def test_playback_synthesize_api_forwards_force_flag(tmp_path: Path, monkeypatch) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
    )
    cfg_mgr = app.state.config_manager
    cfg_mgr.upsert_engine(
        EngineConfig(
            id="tiiny-tts",
            name="Tiiny Test",
            role="both",
            adapter="tiiny_ai",
            endpoint="http://npu-box.local:8080",
            enabled=True,
        )
    )

    fake_adapter = _FakeTtsAdapter()
    monkeypatch.setattr(
        app.state.engine_registry,
        "get_writer_adapter",
        lambda name: fake_adapter if name == "tiiny_ai" else None,
    )

    proj = ProjectState(
        slug="clip-api-demo",
        title="Clip API Demo",
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Elena", text="Time is ticking.")],
                    ),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                    "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    with TestClient(app) as client:
        script_res = client.get("/api/projects/clip-api-demo/playback/script")
        assert script_res.status_code == 200
        spoken = [b for b in script_res.json()["beats"] if b["kind"] == "balloon"]
        beat_id = spoken[0]["beat_id"]

        r1 = client.post(
            "/api/projects/clip-api-demo/playback/synthesize",
            json={"beat_id": beat_id, "force": False},
        )
        assert r1.status_code == 200
        assert r1.json()["cached"] is False
        assert fake_adapter.calls == 1

        r2 = client.post(
            "/api/projects/clip-api-demo/playback/synthesize",
            json={"beat_id": beat_id, "force": False},
        )
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert fake_adapter.calls == 1

        r3 = client.post(
            "/api/projects/clip-api-demo/playback/synthesize",
            json={"beat_id": beat_id, "force": True},
        )
        assert r3.status_code == 200
        assert r3.json()["cached"] is False
        assert fake_adapter.calls == 2


def test_playback_synthesize_sfx_force_overwrites_stale_loud_wav(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
    )
    proj = ProjectState(
        slug="sfx-force-demo",
        title="SFX Force Demo",
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        sfx=[SfxItem(text="TICK TOCK")],
                    ),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                    "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    with TestClient(app) as client:
        script_res = client.get("/api/projects/sfx-force-demo/playback/script")
        assert script_res.status_code == 200
        sfx_beat = next(b for b in script_res.json()["beats"] if b["kind"] == "sfx")
        sfx_path = tmp_path / "projects" / "sfx-force-demo" / "audio" / f"{sfx_beat['cache_key']}.wav"
        sfx_path.parent.mkdir(parents=True, exist_ok=True)
        # Seed a stale overly loud pre-mastered WAV
        sfx_path.write_bytes(_make_wav_bytes(amplitude=28000, duration_sec=0.5))

        cached_res = client.post(
            "/api/projects/sfx-force-demo/playback/synthesize",
            json={"beat_id": sfx_beat["beat_id"], "include_sfx": True, "force": False},
        )
        assert cached_res.status_code == 200
        assert cached_res.json()["cached"] is True

        force_res = client.post(
            "/api/projects/sfx-force-demo/playback/synthesize",
            json={"beat_id": sfx_beat["beat_id"], "include_sfx": True, "force": True},
        )
        assert force_res.status_code == 200
        assert force_res.json()["cached"] is False

        with wave.open(io.BytesIO(sfx_path.read_bytes()), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        assert float(np.max(np.abs(pcm))) <= 0.70
        assert float(np.sqrt(np.mean(pcm * pcm))) <= 0.16
