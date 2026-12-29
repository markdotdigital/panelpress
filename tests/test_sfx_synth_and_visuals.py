"""Tests for 18-category physical-modeling foley SFX, 12 ambient beds, and dynamic visual SFX."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from panelpress.audio_service import (
    _categorize_ambient_mood,
    ensure_sfx_stinger_wav,
    sfx_cache_key,
    synthesize_ambient_bed_wav,
)
from panelpress.compositor.lettering import draw_sfx, render_panel_lettering
from panelpress.models import SfxItem
from panelpress.sfx_lexicon import is_canonical_sfx
from panelpress.sfx_synth import (
    SFX_CATEGORIES,
    build_sfx_comparison_report,
    categorize_sfx_detailed,
    synthesize_sfx_stinger_wav,
)


def _decode_pcm(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    return pcm, sr


def test_all_18_sfx_categories_produce_distinct_mastered_wavs() -> None:
    assert len(SFX_CATEGORIES) == 20
    samples = {
        "explosion": "KABOOM",
        "glass_shatter": "SHATTER",
        "blade_metal": "SHING",
        "electric_zap": "ZZZT",
        "thunder": "THUNDER",
        "engine_roar": "VROOM",
        "whoosh_speed": "WHOOSH",
        "comic_hit": "POW",
        "heavy_impact": "CRASH",
        "water_liquid": "SPLASH",
        "fire_sizzle": "SIZZLE",
        "tear_cloth": "RIP",
        "mech_click": "CLICK",
        "creak_scrape": "CREAK",
        "chime_bell": "CHIME",
        "tech_ping": "PING",
        "footstep_patter": "PATTER",
        "breath_vocal": "GASP",
        "magic_shimmer": "SHIMMER",
        "crowd_applause": "APPLAUSE",
    }
    assert set(samples.keys()) == set(SFX_CATEGORIES)
    wavs: dict[str, bytes] = {}
    for expected_cat, word in samples.items():
        assert categorize_sfx_detailed(word) == expected_cat
        wav_bytes = synthesize_sfx_stinger_wav(word)
        assert wav_bytes[:4] == b"RIFF"
        pcm, sr = _decode_pcm(wav_bytes)
        assert sr == 24000
        assert pcm.size >= sr * 0.18
        rms = float(np.sqrt(np.mean(pcm * pcm)))
        peak = float(np.max(np.abs(pcm)))
        assert rms > 0.02, f"{word} too quiet (rms={rms})"
        assert peak <= 0.90, f"{word} clipped (peak={peak})"
        wavs[word] = wav_bytes

    # Distinct words in the same category produce distinct seeded audio
    assert synthesize_sfx_stinger_wav("DING") != synthesize_sfx_stinger_wav("GONG")
    assert synthesize_sfx_stinger_wav("POW") != synthesize_sfx_stinger_wav("BAM")
    assert sfx_cache_key("CRASH") != sfx_cache_key("SHING")
    # Deterministic across repeated calls
    assert synthesize_sfx_stinger_wav("SHING") == wavs["SHING"]

    report = build_sfx_comparison_report(["KABOOM", "SHING", "SHATTER"])
    assert len(report) == 3
    assert all(item["rms"] > 0.02 for item in report)


def test_12_ambient_beds_seamless_loop_and_mood_mapping() -> None:
    expected = {
        "cyber rain alley": "cyber_rain_alley",
        "late subway train platform": "subway_train",
        "orbital space station cockpit": "space_station",
        "bustling tavern market crowd": "tavern_crowd",
        "coastal ocean waves pier": "ocean_waves",
        "storm rain": "rain",
        "neon city street": "neon_city",
        "forest wind breeze": "forest_wind",
        "urgent battle boss": "action_drone",
        "river canal boat": "water_canal",
        "crackling hearth fire": "ember_fire",
        "quiet noir cafe": "noir_interior",
    }
    seen_cats = set()
    for desc, expected_cat in expected.items():
        cat = _categorize_ambient_mood(desc)
        assert cat == expected_cat
        seen_cats.add(cat)
        wav = synthesize_ambient_bed_wav(cat, duration_sec=2.0)
        pcm, sr = _decode_pcm(wav)
        assert sr == 24000
        assert pcm.size == 48000
        assert float(np.max(np.abs(pcm))) > 0.05
        # Verify loop seam continuity (no large click jump between tail and head)
        assert abs(float(pcm[-1] - pcm[0])) < 0.12
    assert len(seen_cats) == 12


def test_ensure_sfx_stinger_falls_back_gracefully_when_external_fails(tmp_path: Path) -> None:
    res = ensure_sfx_stinger_wav("demo", tmp_path, "SHING")
    assert res["ok"] is True
    assert res["model"] == "procedural_sfx_v2"
    assert res["category"] == "blade_metal"
    assert (tmp_path / "audio" / f"{res['cache_key']}.wav").is_file()


def test_sfx_lexicon_expansion_and_dynamic_visual_sfx_styles() -> None:
    for word in ("FWOOSH", "PARRY", "SLASH", "GONG", "SONAR", "BUBBLE", "SCORCH", "STOMP"):
        assert is_canonical_sfx(word)

    item = SfxItem(text="BOOM!", angle=-14.0, sfx_style="impact_burst", scale=1.25)
    assert item.angle == -14.0
    assert item.sfx_style == "impact_burst"
    assert item.scale == 1.25

    base = Image.new("RGB", (640, 480), (24, 30, 42))
    variants: dict[str, np.ndarray] = {}
    for style in ("impact_burst", "kinetic_slant", "whisper_float", "neon_glow", "noir_ink"):
        im = base.copy()
        draw = ImageDraw.Draw(im)
        bbox = draw_sfx(
            draw,
            "CRASH!",
            (320, 240),
            color="#00F5D4",
            outline_color="#10131A",
            sfx_style=style,
            angle=-12.0 if style == "kinetic_slant" else None,
            scale=1.15 if style == "impact_burst" else 1.0,
            render_mode="bw_manga" if style == "noir_ink" else "color",
        )
        assert bbox is not None
        arr = np.asarray(im)
        assert not np.array_equal(arr, np.asarray(base)), f"{style} drew nothing"
        variants[style] = arr
        im.close()
    assert not np.array_equal(variants["impact_burst"], variants["neon_glow"])
    assert not np.array_equal(variants["kinetic_slant"], variants["whisper_float"])

    # Full render_panel_lettering integration with new SfxItem fields
    canvas = Image.new("RGB", (800, 600), (30, 40, 60))
    panel_data = {
        "sfx": [
            {
                "text": "KABOOM!",
                "position": "top_right",
                "color": "#FF6B4A",
                "outline_color": "#10131A",
                "sfx_style": "impact_burst",
                "angle": -9.0,
                "scale": 1.2,
            }
        ],
        "balloons": [],
        "captions": [],
    }
    slot_meta = {"slot_id": "s1", "bbox": (0, 0, 800, 600), "polygon": [(0, 0), (800, 0), (800, 600), (0, 600)]}
    summary = render_panel_lettering(canvas, slot_meta, panel_data)
    assert len(summary["resolved_sfx"]) == 1
    assert summary["resolved_sfx"][0]["text"] == "KABOOM!"
    assert not np.array_equal(np.asarray(canvas), np.full((600, 800, 3), [30, 40, 60], dtype=np.uint8))
    canvas.close()
    base.close()
