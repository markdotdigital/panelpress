"""Unit & integration tests for Google Lyria generative film scores and mixer calibration."""

from __future__ import annotations

import base64
import io
import json
import math
import urllib.error
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from panelpress.adapters.cloud_tts import GEMINI_TTS_CATALOG_MODELS
from panelpress.app import create_app
from panelpress.audio_service import build_playback_script, export_audio_drama_mix
from panelpress.models import Balloon
from panelpress.music_gen import (
    LYRIA_CATALOG_MODELS,
    LYRIA_PEAK_CEILING,
    LYRIA_SAMPLE_RATE,
    LYRIA_TARGET_RMS,
    LyriaGenerationError,
    LyriaUnavailableError,
    build_lyria_prompt,
    find_cached_lyria_score,
    generate_lyria_score_bytes,
    generate_project_lyria_score,
    master_loopable_score_wav,
    validate_lyria_model,
)
from panelpress.score_synth import SCORE_SYNTH_VERSION, SCORE_THEMES


def _make_stereo_sine_wav(
    duration_sec: float = 6.0,
    freq_l: float = 220.0,
    freq_r: float = 330.0,
    sr: int = 24000,
    amp: float = 0.25,
) -> bytes:
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    left = amp * np.sin(2.0 * math.pi * freq_l * t)
    right = amp * np.sin(2.0 * math.pi * freq_r * t)
    stereo = np.column_stack([left, right])
    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_lyria_prompts_cover_all_themes_and_ban_vocals() -> None:
    assert SCORE_SYNTH_VERSION == "v4"
    assert "gemini-3.8-flash-tts" in GEMINI_TTS_CATALOG_MODELS
    assert "gemini-3.1-flash-tts-preview" in GEMINI_TTS_CATALOG_MODELS
    assert "lyria-3-clip-preview" in LYRIA_CATALOG_MODELS
    assert "lyria-4" in LYRIA_CATALOG_MODELS

    for theme in SCORE_THEMES:
        prompt = build_lyria_prompt(theme, title="Test Noir", scene_header="ACT I", style_preset="bw_noir_manga")
        low = prompt.lower()
        assert "no vocals" in low
        assert "instrumental" in low

    custom = build_lyria_prompt("noir_detective", custom_prompt="Solo rainy saxophone and rain")
    assert "no vocals" in custom.lower()
    assert "Solo rainy saxophone" in custom
    assert validate_lyria_model("models/lyria-4") == "lyria-4"
    with pytest.raises(ValueError, match="Unsupported Lyria model"):
        validate_lyria_model("bogus-model")


def test_master_loopable_score_wav_seamless_rms_and_peak_cap() -> None:
    sr = LYRIA_SAMPLE_RATE
    n = sr * 6
    t = np.linspace(0.0, 6.0, n, endpoint=False)
    stereo = np.column_stack(
        [
            0.05 * np.sin(2.0 * math.pi * 110.0 * t),
            0.05 * np.sin(2.0 * math.pi * 165.0 * t),
        ]
    )
    wav_bytes, metrics = master_loopable_score_wav(stereo, sample_rate=sr, crossfade_sec=1.2)
    assert abs(metrics["rms"] - LYRIA_TARGET_RMS) < 0.02
    assert metrics["peak"] <= LYRIA_PEAK_CEILING + 1e-4
    # 6.0s minus 1.2s folded tail == 4.8s seamless loop
    assert 4.75 <= metrics["duration_sec"] <= 4.85
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == sr
        assert wf.getsampwidth() == 2


def test_generate_lyria_score_bytes_request_shape_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    fake_wav = _make_stereo_sine_wav(duration_sec=5.0)
    secret = "AIzaFAKE_SECRET_DO_NOT_LEAK_98765"

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/wav",
                                            "data": base64.b64encode(fake_wav).decode("ascii"),
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    class _FakeOpener:
        def open(self, req: Any, timeout: float = 0.0) -> _FakeResp:
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeResp()

    monkeypatch.setattr("panelpress.music_gen.urllib.request.build_opener", lambda *a, **kw: _FakeOpener())

    audio_bytes, mime, meta = generate_lyria_score_bytes(
        "Noir piano score, no vocals",
        model="lyria-3-clip-preview",
        api_key=secret,
    )
    assert audio_bytes == fake_wav
    assert mime == "audio/wav"
    assert meta["model"] == "lyria-3-clip-preview"
    assert "/v1beta/models/lyria-3-clip-preview:generateContent" in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == secret
    assert captured["body"]["generationConfig"]["responseModalities"] == ["AUDIO"]

    # Error path must redact API key
    class _FailingOpener:
        def open(self, req: Any, timeout: float = 0.0) -> Any:
            err_body = io.BytesIO(f"quota error for key {secret}".encode())
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, err_body)  # type: ignore[arg-type]

    monkeypatch.setattr("panelpress.music_gen.urllib.request.build_opener", lambda *a, **kw: _FailingOpener())
    with pytest.raises(LyriaGenerationError) as exc_info:
        generate_lyria_score_bytes("Noir piano score", api_key=secret)
    assert secret not in str(exc_info.value)
    assert "429" in str(exc_info.value)


def test_lyria_api_endpoint_caching_playback_preference_and_409_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)

    store = app.state.project_store
    project = store.create_project(
        slug="lyria-noir-test",
        title="Lyria Noir Test",
    )
    project.style_preset = "graphic_noir_chiaroscuro"
    store.save_project(project)
    # Add two interior pages (page 1 default cover or interior)
    _, project = store.add_page(
        project.slug,
        template_id="turning_point_4panel",
        scene_header="ACT I",
    )
    _, project = store.add_page(
        project.slug,
        template_id="climax_resolution_spread",
        scene_header="ACT II CLIMAX",
    )
    for pg in project.pages:
        if "s1" in pg.slots:
            pg.slots["s1"].balloons = [Balloon(speaker="Mara", text="Foghorn is dead.", style="speech")]
    store.save_project(project)

    # Missing GEMINI_API_KEY returns HTTP 409 cleanly
    cat = client.get("/api/audio/catalog")
    assert cat.status_code == 200
    assert "lyria_models" in cat.json()
    res_409 = client.post("/api/projects/lyria-noir-test/audio/generate-score", json={})
    assert res_409.status_code == 409

    with pytest.raises(LyriaUnavailableError):
        generate_project_lyria_score(
            project.slug,
            store.project_dir(project.slug),
            "noir_detective",
            page_number=2,
        )

    # With GEMINI_API_KEY set, generate-score writes cached WAVs that playback & mix prefer
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFAKE_TEST_KEY_123456")
    calls: list[str] = []

    def _fake_gen(prompt: str, *, model: str = "lyria-3-clip-preview", api_key: str, timeout_sec: float = 120.0):
        calls.append(prompt)
        freq = 220.0 + len(calls) * 55.0
        return _make_stereo_sine_wav(duration_sec=5.0, freq_l=freq, freq_r=freq * 1.25), "audio/wav", {
            "model": model,
            "mime_type": "audio/wav",
            "raw_bytes": 1000,
            "prompt_sha1": "abc",
        }

    monkeypatch.setattr("panelpress.music_gen.generate_lyria_score_bytes", _fake_gen)

    gen1 = client.post(
        "/api/projects/lyria-noir-test/audio/generate-score",
        json={"model": "lyria-3-clip-preview", "dynamic_page_scores": True},
    )
    assert gen1.status_code == 200, gen1.text
    g1 = gen1.json()
    assert g1["ok"] is True
    assert g1["generated_count"] >= 2
    assert g1["skipped_cached_count"] == 0
    assert all("/audio/scores/lyria_p" in t["audio_url"] for t in g1["tracks"])

    # Second call reuses cache with zero extra API calls
    gen2 = client.post("/api/projects/lyria-noir-test/audio/generate-score", json={"dynamic_page_scores": True})
    assert gen2.status_code == 200
    g2 = gen2.json()
    assert g2["generated_count"] == 0
    assert g2["skipped_cached_count"] == g1["generated_count"]

    # build_playback_script & export_audio_drama_mix automatically prefer cached Lyria WAVs
    pdir = store.project_dir(project.slug)
    cached_hit = find_cached_lyria_score(project.slug, pdir, g1["tracks"][0]["theme"], page_number=g1["tracks"][0]["page_number"])
    assert cached_hit is not None
    assert cached_hit["source"] == "lyria"

    script = build_playback_script(project, pdir, readonly=True, dynamic_page_scores=True)
    lyria_urls = [b["music_bed_url"] for b in script["beats"] if b.get("music_bed_url") and "/audio/scores/lyria_p" in b["music_bed_url"]]
    assert len(lyria_urls) >= 2

    mix = export_audio_drama_mix(
        slug=project.slug,
        project_store=store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        synthesize_missing=False,
        include_music=True,
        music_gain=0.55,
        dynamic_page_scores=True,
        stereo=True,
    )
    assert mix["ok"] is True
    assert mix["score_transitions"] >= 1
    assert mix["mix_analysis"]["clipping_samples"] == 0
