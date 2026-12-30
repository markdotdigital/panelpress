"""Pure-NumPy 10-theme adaptive procedural musical underscore synthesizer (loop-seamless stereo v3)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

SCORE_SYNTH_VERSION = "v3"

SCORE_THEMES: tuple[str, ...] = (
    "noir_detective",
    "art_deco_jazz",
    "shonen_heroic",
    "cyber_synthwave",
    "edo_shamisen",
    "whimsical_storybook",
    "gothic_cathedral",
    "chiptune_16bit",
    "quiet_melancholy",
    "tense_thriller",
)

SCORE_THEME_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "noir_detective",
        "label": "Noir Detective",
        "description": "Warm minor-9th electric piano chords over a smoky walking upright bass and subtle ride shimmer.",
        "bpm": 75,
        "key": "D minor",
        "recommended_styles": ["bw_noir_manga", "graphic_noir_chiaroscuro", "woodcut_linocut_noir"],
    },
    {
        "id": "art_deco_jazz",
        "label": "Art Deco Jazz Lounge",
        "description": "Syncopated 1920s gilded-era Dorian jazz chords, brassy swells, and swung bass promenade.",
        "bpm": 90,
        "key": "C Dorian",
        "recommended_styles": ["art_deco_gilded_noir", "vice_sunset_gta", "vintage_pulp_halftone"],
    },
    {
        "id": "shonen_heroic",
        "label": "Shonen Heroic Drive",
        "description": "Energetic power-fifth bass pulse, anthemic brass-lead motif, and driving rhythmic cadence.",
        "bpm": 120,
        "key": "E minor",
        "recommended_styles": ["color_shonen", "kinetic_ink_action", "modern_anime", "retro_ova_anime"],
    },
    {
        "id": "cyber_synthwave",
        "label": "Cyber Synthwave",
        "description": "Lush detuned analog saw pads with pulsing 16th-note neon bass arpeggios and shimmering fifths.",
        "bpm": 105,
        "key": "A minor",
        "recommended_styles": [
            "cyberpunk_hyperreal",
            "cyberpunk_2d_comic",
            "vaporwave_dreamscape",
            "risograph_zine",
            "indie_widescreen_scifi",
        ],
    },
    {
        "id": "edo_shamisen",
        "label": "Edo Shamisen & Flute",
        "description": "Plucked Japanese In-scale pentatonic shamisen phrases over an airy shakuhachi fifth drone.",
        "bpm": 90,
        "key": "D In-scale",
        "recommended_styles": ["ukiyoe_woodblock", "sumie_brush_scroll"],
    },
    {
        "id": "whimsical_storybook",
        "label": "Whimsical Storybook Waltz",
        "description": "Delicate celesta chimes and warm pizzicato strings lilting in gentle 3/4 fable cadence.",
        "bpm": 90,
        "key": "F major",
        "recommended_styles": [
            "whimsical_fantasy",
            "claymation_stopmotion",
            "papercut_diorama",
            "watercolor_fable",
            "botanical_illuminated_codex",
            "art_nouveau_mucha",
        ],
    },
    {
        "id": "gothic_cathedral",
        "label": "Gothic Cathedral Chorale",
        "description": "Solemn pipe-organ minor chorale harmonies grounded by deep sub-octave cathedral pedal tones.",
        "bpm": 60,
        "key": "D minor",
        "recommended_styles": ["stained_glass_gothic", "horror_occult"],
    },
    {
        "id": "chiptune_16bit",
        "label": "16-Bit RPG Adventure",
        "description": "Crisp pulse-wave hero arpeggios and bouncy triangle-wave bassline evoking classic cartridge quests.",
        "bpm": 120,
        "key": "C major",
        "recommended_styles": ["pixel_art_16bit"],
    },
    {
        "id": "quiet_melancholy",
        "label": "Quiet Felt Piano",
        "description": "Intimate felt-piano broken chords resting over velvety low strings for reflective beats.",
        "bpm": 75,
        "key": "G major / E minor",
        "recommended_styles": ["chiaroscuro_charcoal_sketch", "slice_of_life_indie", "ligne_claire_euro", "gouache_impasto_epic"],
    },
    {
        "id": "tense_thriller",
        "label": "Tense Thriller Ostinato",
        "description": "Pulsing low cello ostinato with suspended minor-second tension harmonics and crisp ticks.",
        "bpm": 105,
        "key": "F# Phrygian",
        "recommended_styles": ["blueprint_cyber_manual"],
    },
)

_STYLE_TO_THEME: dict[str, str] = {}
for _entry in SCORE_THEME_CATALOG:
    for _st in _entry["recommended_styles"]:
        _STYLE_TO_THEME[_st] = _entry["id"]

_AMBIENT_TO_THEME: dict[str, str] = {
    "noir_interior": "noir_detective",
    "noir_jazz_lounge": "art_deco_jazz",
    "rain": "noir_detective",
    "neon_city": "cyber_synthwave",
    "cyber_rain_alley": "cyber_synthwave",
    "space_station": "cyber_synthwave",
    "action_drone": "shonen_heroic",
    "cathedral_organ": "gothic_cathedral",
    "whimsical_musicbox": "whimsical_storybook",
    "blueprint_telemetry": "tense_thriller",
    "forest_wind": "quiet_melancholy",
    "water_canal": "quiet_melancholy",
    "ocean_waves": "quiet_melancholy",
    "ember_fire": "whimsical_storybook",
    "tavern_crowd": "whimsical_storybook",
    "subway_train": "tense_thriller",
}

_THEME_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("art_deco_jazz", ("art_deco", "deco", "jazz", "gatsby", "lounge", "swing", "1920", "speakeasy", "brass")),
    ("chiptune_16bit", ("pixel", "16bit", "8bit", "chiptune", "arcade", "dungeon", "retro_game", "rpg")),
    ("edo_shamisen", ("ukiyoe", "sumie", "edo", "samurai", "shogun", "shamisen", "koto", "katana", "kyoto")),
    ("gothic_cathedral", ("stained_glass", "cathedral", "gothic", "horror", "occult", "vampire", "chapel", "crypt", "organ")),
    ("cyber_synthwave", ("cyber", "synth", "vaporwave", "neon", "orbital", "mech", "sci_fi", "scifi", "android", "hacker")),
    ("shonen_heroic", ("shonen", "hero", "battle", "action", "fight", "clash", "tournament", "superhero")),
    ("whimsical_storybook", ("whimsical", "storybook", "fairy", "claymation", "papercut", "botanical", "codex", "fable", "magic")),
    ("tense_thriller", ("thriller", "blueprint", "heist", "countdown", "spy", "infiltrat", "interrogat", "trap")),
    ("quiet_melancholy", ("charcoal", "vellum", "melancholy", "quiet", "slice_of_life", "cozy", "memory", "autumn", "ligne_claire")),
    ("noir_detective", ("noir", "detective", "midnight", "rain", "alley", "woodcut", "linocut", "shadow")),
)


def list_music_themes() -> list[dict[str, Any]]:
    """Return catalog metadata for all 10 procedural musical score themes."""
    return [dict(item) for item in SCORE_THEME_CATALOG]


def normalize_music_theme(raw: str | None) -> str | None:
    """Resolve an explicit music theme string or alias; return None if empty or 'auto'."""
    clean = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not clean or clean == "auto":
        return None
    if clean in SCORE_THEMES:
        return clean
    if clean in _STYLE_TO_THEME:
        return _STYLE_TO_THEME[clean]
    for theme_id, tokens in _THEME_KEYWORDS:
        if any(tok in clean for tok in tokens):
            return theme_id
    return None


def validate_page_music_theme(raw: str | None) -> str | None:
    """Validate and normalize a per-page `music_theme` override; raise ValueError if unrecognized."""
    if raw is None:
        return None
    clean = str(raw).strip()
    if not clean or clean.lower() == "auto":
        return None
    resolved = normalize_music_theme(clean)
    if resolved is None:
        raise ValueError(
            f"Unknown music_theme {raw!r}; pass 'auto' to clear or one of: {', '.join(SCORE_THEMES)}"
        )
    return resolved


def infer_music_theme(
    *,
    style_preset: str | None = None,
    ambient_mood: str | None = None,
    render_mode: str = "color",
    text_hint: str = "",
    explicit_theme: str | None = None,
) -> str:
    """Deterministically infer the most fitting musical underscore theme."""
    explicit = normalize_music_theme(explicit_theme)
    if explicit is not None:
        return explicit

    style_key = str(style_preset or "").strip().lower().replace("-", "_")
    if style_key in _STYLE_TO_THEME:
        return _STYLE_TO_THEME[style_key]

    hint_blob = f"{style_key} {text_hint or ''}".lower()
    for theme_id, tokens in _THEME_KEYWORDS:
        if any(tok in hint_blob for tok in tokens):
            return theme_id

    amb_key = str(ambient_mood or "").strip().lower()
    if amb_key in _AMBIENT_TO_THEME:
        return _AMBIENT_TO_THEME[amb_key]

    return "noir_detective" if str(render_mode or "").strip().lower() == "bw_manga" else "quiet_melancholy"


# Dramatic-arc 4-act score progression per base theme:
# (act1_setup, act2_tension, act3_climax, act4_resolution)
_DYNAMIC_ARC_PROGRESSION: dict[str, tuple[str, str, str, str]] = {
    "noir_detective": ("noir_detective", "tense_thriller", "shonen_heroic", "quiet_melancholy"),
    "art_deco_jazz": ("art_deco_jazz", "tense_thriller", "noir_detective", "quiet_melancholy"),
    "shonen_heroic": ("quiet_melancholy", "tense_thriller", "shonen_heroic", "whimsical_storybook"),
    "cyber_synthwave": ("cyber_synthwave", "tense_thriller", "shonen_heroic", "quiet_melancholy"),
    "edo_shamisen": ("edo_shamisen", "tense_thriller", "shonen_heroic", "quiet_melancholy"),
    "whimsical_storybook": ("whimsical_storybook", "tense_thriller", "shonen_heroic", "quiet_melancholy"),
    "gothic_cathedral": ("gothic_cathedral", "tense_thriller", "shonen_heroic", "quiet_melancholy"),
    "chiptune_16bit": ("chiptune_16bit", "tense_thriller", "shonen_heroic", "whimsical_storybook"),
    "quiet_melancholy": ("quiet_melancholy", "noir_detective", "tense_thriller", "quiet_melancholy"),
    "tense_thriller": ("noir_detective", "tense_thriller", "shonen_heroic", "quiet_melancholy"),
}


def resolve_page_music_theme(
    *,
    base_theme: str,
    page_music_theme: str | None = None,
    explicit_theme: str | None = None,
    dynamic_page_scores: bool = True,
    is_cover: bool = False,
    cover_role: str | None = None,
    interior_index: int = 0,
    total_interior_pages: int = 1,
    high_action: bool = False,
) -> str:
    """Resolve the musical score motif for a specific comic page.

    Precedence:
    1. Explicit per-page `page.music_theme` always wins.
    2. Explicit request-level `explicit_theme` locks non-overridden pages.
    3. When `dynamic_page_scores=True` and the issue has >= 2 interior pages,
       progresses smoothly along a dramatic 4-act arc anchored to `base_theme`
       (atmospheric setup -> percussive tension -> dramatic climax -> warm resolution).
    4. Otherwise returns `base_theme`.
    """
    norm_page = normalize_music_theme(page_music_theme)
    if norm_page is not None:
        return norm_page

    norm_explicit = normalize_music_theme(explicit_theme)
    if norm_explicit is not None:
        return norm_explicit

    base_norm = normalize_music_theme(base_theme) or "noir_detective"
    if not dynamic_page_scores or int(total_interior_pages) <= 1:
        return base_norm

    setup, tension, climax, resolution = _DYNAMIC_ARC_PROGRESSION.get(
        base_norm,
        (base_norm, "tense_thriller", "shonen_heroic", "quiet_melancholy"),
    )
    if is_cover:
        return resolution if str(cover_role or "").strip().lower() == "back" else setup

    n = max(1, int(total_interior_pages))
    idx = max(0, min(n - 1, int(interior_index)))
    if n == 2:
        if idx == 0:
            return setup
        return climax if high_action else tension
    if n == 3:
        if idx == 0:
            return setup
        if idx == 1:
            return climax if high_action else tension
        return resolution
    if n == 4:
        return (setup, tension, climax, resolution)[idx]

    pos = idx / float(n - 1)
    if pos < 0.25:
        return setup
    if pos < 0.60:
        return climax if (high_action and pos >= 0.45) else tension
    if pos < 0.90:
        return climax
    return resolution


def music_cache_key(
    theme: str,
    *,
    stereo: bool = True,
    duration_sec: float = 8.0,
    music_endpoint: str | None = None,
) -> str:
    norm = normalize_music_theme(theme) or "noir_detective"
    ch_tag = "st" if stereo else "mo"
    dur_val = round(max(2.0, min(16.0, float(duration_sec))), 2)
    ep = str(music_endpoint or "").strip().rstrip("/")
    parts = [SCORE_SYNTH_VERSION, norm, ch_tag]
    if abs(dur_val - 8.0) > 1e-4:
        parts.append(f"d{dur_val:.2f}")
    if ep:
        parts.append(f"ep:{ep}")
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
    return f"score_{digest}"


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def _lock_freq(hz: float, dur: float) -> float:
    return max(1.0, round(float(hz) * float(dur))) / float(dur)


def _add_cyclic(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    onset: int,
    mono_note: np.ndarray,
    *,
    pan: float = 0.0,
) -> None:
    """Mix `mono_note` cyclically into stereo buffers so decaying tails wrap seamlessly across loop boundaries."""
    n = buf_l.size
    if n <= 0 or mono_note.size <= 0:
        return
    theta = (max(-1.0, min(1.0, float(pan))) + 1.0) * (math.pi * 0.25)
    gl = math.cos(theta)
    gr = math.sin(theta)
    idx = (int(onset) + np.arange(mono_note.size, dtype=np.int64)) % n
    np.add.at(buf_l, idx, mono_note * gl)
    np.add.at(buf_r, idx, mono_note * gr)


def _synth_rhodes_note(freq: float, dur_s: float, sr: int, amp: float = 0.22) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.014)
    env = att * np.exp(-t * 2.1)
    tine = np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t * 14.0) * 0.16
    body = (
        np.sin(2.0 * np.pi * freq * t)
        + 0.28 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * 3.4)
        + 0.08 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t * 5.0)
    )
    return (body + tine) * env * amp


def _synth_pluck_note(freq: float, dur_s: float, sr: int, amp: float = 0.24, brightness: float = 1.0) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.004)
    sig = np.zeros(n, dtype=np.float64)
    for h_idx in range(1, 7):
        h_freq = freq * h_idx
        if h_freq >= sr * 0.45:
            break
        decay = (2.6 + h_idx * 2.2) / max(0.4, brightness)
        sig += (1.0 / (h_idx ** 1.15)) * np.sin(2.0 * np.pi * h_freq * t) * np.exp(-t * decay)
    return sig * att * amp


def _synth_felt_piano_note(freq: float, dur_s: float, sr: int, amp: float = 0.22) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.022)
    env = att * np.exp(-t * 1.45)
    body = (
        np.sin(2.0 * np.pi * freq * t)
        + 0.24 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * 2.6)
        + 0.06 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t * 4.2)
    )
    return body * env * amp


def _synth_bass_note(freq: float, dur_s: float, sr: int, amp: float = 0.30, punch: float = 1.0) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.012)
    env = att * np.exp(-t * (2.6 * punch))
    sig = (
        np.sin(2.0 * np.pi * freq * t)
        + 0.32 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * 5.0)
        + 0.12 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t * 8.0)
    )
    return np.tanh(sig * 1.15) * env * amp


def _synth_brass_note(freq: float, dur_s: float, sr: int, amp: float = 0.18) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.065)
    rel = np.minimum(1.0, (dur_s - t) / 0.08)
    env = np.clip(att * rel, 0.0, 1.0)
    vib = 1.0 + 0.0035 * np.sin(2.0 * np.pi * 5.2 * t)
    phase = 2.0 * np.pi * np.cumsum(freq * vib) / float(sr)
    sig = (
        np.sin(phase)
        + 0.55 * np.sin(2.0 * phase) * np.minimum(1.0, t / 0.10)
        + 0.28 * np.sin(3.0 * phase) * np.minimum(1.0, t / 0.14)
        + 0.12 * np.sin(4.0 * phase)
    )
    return sig * env * amp


def _synth_celesta_note(freq: float, dur_s: float, sr: int, amp: float = 0.20) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.005)
    sig = (
        np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 2.8)
        + 0.25 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * 5.2)
        + 0.10 * np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t * 9.0)
    )
    return sig * att * amp


def _synth_pulse_note(freq: float, dur_s: float, sr: int, duty: float = 0.25, amp: float = 0.15) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.005)
    rel = np.minimum(1.0, (dur_s - t) / 0.015)
    env = np.clip(att * rel, 0.0, 1.0) * np.exp(-t * 2.2)
    # Band-limited 5-harmonic pulse approximation avoids harsh aliasing
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 7):
        if freq * k >= sr * 0.42:
            break
        coeff = math.sin(math.pi * k * duty) / (math.pi * k)
        sig += coeff * np.cos(2.0 * np.pi * freq * k * t)
    return sig * env * (amp * 2.4)


def _synth_soft_perc(rng: np.random.Generator, dur_s: float, sr: int, *, kind: str = "brush", amp: float = 0.08) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    if kind == "kick":
        f = 42.0 + 95.0 * np.exp(-t * 28.0)
        return np.sin(2.0 * np.pi * np.cumsum(f) / float(sr)) * np.exp(-t * 14.0) * amp
    noise = rng.normal(0.0, 1.0, size=n)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    if kind == "tick":
        w = np.exp(-0.5 * ((freqs - 2600.0) / 700.0) ** 2)
        env = np.exp(-t * 48.0)
    else:  # brush / ride
        w = np.where((freqs >= 2400.0) & (freqs <= 7400.0), 1.0, 0.0)
        env = np.exp(-t * 14.0)
    w[0] = 0.0
    filt = np.fft.irfft(np.fft.rfft(noise) * w, n=n)
    return filt * env * amp


def _synth_upright_bass_note(
    freq: float,
    dur_s: float,
    sr: int,
    *,
    amp: float = 0.28,
    punch: float = 1.0,
) -> np.ndarray:
    """Warm acoustic/woody upright bass with finger-pluck transient and rich low-mid body."""
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / 0.015)
    rel = np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.04))
    env = att * rel * np.exp(-t * (2.1 * punch))
    finger_thump = np.sin(2.0 * np.pi * min(240.0, freq * 2.5) * t) * np.exp(-t * 36.0) * 0.22
    sig = (
        np.sin(2.0 * np.pi * freq * t)
        + 0.40 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * 3.8)
        + 0.16 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t * 6.5)
        + 0.06 * np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t * 10.0)
    )
    return np.tanh((sig * 1.18) + finger_thump) * env * amp


def _synth_warm_strings_pad(
    chord_midis: tuple[int, ...],
    dur_s: float,
    sr: int,
    *,
    amp: float = 0.075,
) -> np.ndarray:
    """Lush ensemble string pad with subtle detuned voices and gentle bowed envelope."""
    n = max(24, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    att = np.minimum(1.0, t / min(0.24, dur_s * 0.30))
    rel = np.minimum(1.0, np.maximum(0.0, (dur_s - t) / min(0.28, dur_s * 0.35)))
    env = 0.5 * (1.0 - np.cos(np.pi * np.clip(att, 0.0, 1.0))) * rel
    sig = np.zeros(n, dtype=np.float64)
    voice_count = max(1, len(chord_midis))
    for idx, midi in enumerate(chord_midis):
        f0 = _midi_to_hz(midi)
        det = 1.0 + (0.0022 if idx % 2 == 0 else -0.0020)
        vib = 1.0 + 0.0018 * np.sin(2.0 * np.pi * (4.6 + 0.25 * idx) * t)
        ph1 = 2.0 * np.pi * np.cumsum(f0 * vib) / float(sr)
        ph2 = 2.0 * np.pi * np.cumsum(f0 * det * vib) / float(sr)
        voice = (
            0.62 * (np.sin(ph1) + np.sin(ph2)) * 0.5
            + 0.26 * np.sin(2.0 * ph1)
            + 0.10 * np.sin(3.0 * ph2)
        )
        sig += voice
    return (sig / float(voice_count)) * env * amp


def _apply_stereo_chorus_warmth(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    sr: int,
    dur: float,
    *,
    mix: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Loop-seamless circular stereo tape/room chorus widening."""
    n = buf_l.size
    if n < 64 or mix <= 0.001:
        return buf_l, buf_r
    idx_f = np.arange(n, dtype=np.float64)
    t = idx_f / float(sr)
    lfo_f1 = max(1.0, round(0.5 * dur)) / float(dur)
    lfo_f2 = max(1.0, round(0.75 * dur)) / float(dur)
    base_d1 = 0.009 * float(sr)
    base_d2 = 0.013 * float(sr)
    mod_amp = 0.0025 * float(sr)

    d_l = base_d1 + mod_amp * np.sin(2.0 * np.pi * lfo_f1 * t)
    d_r = base_d2 + mod_amp * np.cos(2.0 * np.pi * lfo_f2 * t)

    def _frac_tap(src: np.ndarray, delay: np.ndarray) -> np.ndarray:
        pos = (idx_f - delay) % float(n)
        i0 = np.floor(pos).astype(np.int64) % n
        i1 = (i0 + 1) % n
        frac = pos - np.floor(pos)
        return src[i0] * (1.0 - frac) + src[i1] * frac

    wet_l = _frac_tap(buf_r, d_l)
    wet_r = _frac_tap(buf_l, d_r)
    dry = 1.0 - (0.35 * mix)
    return buf_l * dry + wet_l * mix, buf_r * dry + wet_r * mix


def _apply_gentle_hf_rolloff(sig: np.ndarray, sr: int, *, cutoff_hz: float = 7500.0) -> np.ndarray:
    """Smooth periodic frequency-domain high-frequency rolloff (>7.5 kHz) for vocal warmth."""
    n = sig.size
    if n < 32 or sr <= cutoff_hz * 2:
        return sig
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    resp = 1.0 / np.sqrt(1.0 + np.power(freqs / float(cutoff_hz), 4.0))
    return np.fft.irfft(np.fft.rfft(sig) * resp, n=n)


def _encode_wav_pcm16(samples: np.ndarray, sample_rate: int, nchannels: int) -> bytes:
    arr = np.ascontiguousarray(samples)
    clipped = np.clip(np.rint(arr * 32767.0), -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(nchannels))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(clipped.tobytes())
    return buf.getvalue()


def synthesize_music_score_wav(
    theme: str,
    *,
    duration_sec: float = 8.0,
    sample_rate: int = 24000,
    stereo: bool = True,
) -> bytes:
    """Synthesize a deterministic, seamlessly loopable procedural musical underscore WAV."""
    sr = max(16000, int(sample_rate))
    dur = max(2.0, min(16.0, float(duration_sec)))
    n = int(round(sr * dur))
    norm = normalize_music_theme(theme) or "noir_detective"
    seed_bytes = hashlib.sha256(f"{SCORE_SYNTH_VERSION}|{norm}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    t = np.linspace(0.0, dur, n, endpoint=False)

    buf_l = np.zeros(n, dtype=np.float64)
    buf_r = np.zeros(n, dtype=np.float64)

    bar_dyn = (0.86, 0.96, 1.06, 0.94)

    if norm == "noir_detective":
        # Dm9 -> Bbmaj7 -> Gm9 -> A7alt over 4 bars with warm string pad & A/B turnaround
        chords = [(50, 53, 57, 60, 64), (46, 50, 53, 57, 60), (43, 46, 50, 53, 57), (45, 49, 52, 55, 60)]
        walk = [38, 41, 43, 45, 46, 43, 41, 40, 43, 46, 48, 46, 45, 43, 41, 40]
        bar_len = dur / 4.0
        for b_i, chord in enumerate(chords):
            dyn = bar_dyn[b_i]
            onset = int(round(b_i * bar_len * sr))
            _add_cyclic(buf_l, buf_r, onset, _synth_warm_strings_pad(chord[:4], bar_len * 1.04, sr, amp=0.070 * dyn), pan=0.0)
            for k, m in enumerate(chord):
                pan = -0.35 + 0.18 * k
                _add_cyclic(buf_l, buf_r, onset + k * 280, _synth_rhodes_note(_midi_to_hz(m), bar_len * 0.95, sr, amp=0.13 * dyn), pan=pan)
            if b_i in (1, 3):  # A/B turnaround grace fill
                fill_m = 64 if b_i == 1 else 61
                _add_cyclic(buf_l, buf_r, onset + int(round(bar_len * 0.68 * sr)), _synth_rhodes_note(_midi_to_hz(fill_m), bar_len * 0.25, sr, amp=0.09), pan=0.22)
                _add_cyclic(buf_l, buf_r, onset + int(round(bar_len * 0.82 * sr)), _synth_rhodes_note(_midi_to_hz(fill_m - 2), bar_len * 0.28, sr, amp=0.10), pan=-0.18)
        step = dur / len(walk)
        for i, bm in enumerate(walk):
            onset = int(round(i * step * sr))
            dyn = bar_dyn[(i * 4) // len(walk)]
            _add_cyclic(buf_l, buf_r, onset, _synth_upright_bass_note(_midi_to_hz(bm), step * 0.94, sr, amp=0.26 * dyn), pan=0.0)
            if i % 2 == 1:
                _add_cyclic(buf_l, buf_r, onset, _synth_soft_perc(rng, 0.22, sr, kind="brush", amp=0.052), pan=0.25)

    elif norm == "art_deco_jazz":
        # 1920s C Dorian gilded noir promenade: Cm9 -> F13 -> Abmaj7 -> G7alt
        chords = [(48, 51, 55, 58, 62), (41, 45, 48, 51, 57), (44, 48, 51, 55, 58), (43, 47, 50, 53, 56)]
        bass_seq = [36, 43, 39, 43, 41, 48, 45, 43, 44, 48, 51, 48, 43, 47, 50, 43]
        melody = [(0.5, 67), (1.25, 70), (2.5, 69), (3.5, 67), (4.5, 63), (5.5, 67), (6.5, 65), (7.15, 64), (7.55, 62)]
        bar_len = dur / 4.0
        for b_i, chord in enumerate(chords):
            dyn = bar_dyn[b_i]
            _add_cyclic(buf_l, buf_r, int(round(b_i * bar_len * sr)), _synth_warm_strings_pad(chord[:4], bar_len * 1.02, sr, amp=0.065 * dyn), pan=0.0)
            for hit_off in (0.0, 0.625):
                onset = int(round((b_i + hit_off) * bar_len * sr))
                for k, m in enumerate(chord):
                    _add_cyclic(
                        buf_l,
                        buf_r,
                        onset + k * 180,
                        _synth_rhodes_note(_midi_to_hz(m), bar_len * 0.55, sr, amp=0.11 * dyn),
                        pan=-0.3 + 0.16 * k,
                    )
        step = dur / len(bass_seq)
        for i, bm in enumerate(bass_seq):
            onset = int(round(i * step * sr))
            _add_cyclic(buf_l, buf_r, onset, _synth_upright_bass_note(_midi_to_hz(bm), step * 0.88, sr, amp=0.26), pan=0.0)
            swing_off = int(round((i + (0.66 if i % 2 == 0 else 0.0)) * step * sr))
            _add_cyclic(buf_l, buf_r, swing_off, _synth_soft_perc(rng, 0.18, sr, kind="brush", amp=0.055), pan=0.30)
        for idx_m, (beat_pos, mm) in enumerate(melody):
            onset = int(round((beat_pos / 8.0) * dur * sr))
            _add_cyclic(buf_l, buf_r, onset, _synth_brass_note(_midi_to_hz(mm), 0.70 if idx_m < 7 else 0.45, sr, amp=0.12), pan=-0.22 if idx_m % 2 == 0 else 0.18)

    elif norm == "shonen_heroic":
        # Em -> C -> D -> Bm power-fifth pulse + warm ensemble strings + heroic brass A/B motif
        roots = [40, 36, 38, 35]
        chords = [(52, 55, 59, 64), (48, 52, 55, 60), (50, 54, 57, 62), (47, 50, 54, 59)]
        motif = [(0.0, 64), (0.5, 67), (1.0, 71), (2.0, 72), (3.0, 71), (4.0, 69), (5.0, 71), (6.0, 67), (6.75, 69), (7.35, 66)]
        bar_len = dur / 4.0
        for b_i, (root, chord) in enumerate(zip(roots, chords, strict=True)):
            dyn = bar_dyn[b_i]
            _add_cyclic(buf_l, buf_r, int(round(b_i * bar_len * sr)), _synth_warm_strings_pad(chord, bar_len * 1.04, sr, amp=0.075 * dyn), pan=0.0)
            for sub in range(4):
                onset = int(round((b_i + sub * 0.25) * bar_len * sr))
                _add_cyclic(buf_l, buf_r, onset, _synth_bass_note(_midi_to_hz(root), bar_len * 0.24, sr, amp=0.25 * dyn, punch=1.3), pan=0.0)
                if sub in (0, 2):
                    _add_cyclic(buf_l, buf_r, onset, _synth_soft_perc(rng, 0.16, sr, kind="kick", amp=0.20 * dyn), pan=0.0)
                _add_cyclic(buf_l, buf_r, onset, _synth_pluck_note(_midi_to_hz(root + 12), 0.35, sr, amp=0.10 * dyn), pan=-0.35)
                _add_cyclic(buf_l, buf_r, onset, _synth_pluck_note(_midi_to_hz(root + 19), 0.35, sr, amp=0.09 * dyn), pan=0.35)
        for idx_m, (beat_pos, mm) in enumerate(motif):
            onset = int(round((beat_pos / 8.0) * dur * sr))
            _add_cyclic(buf_l, buf_r, onset, _synth_brass_note(_midi_to_hz(mm), 0.62 if idx_m < 8 else 0.45, sr, amp=0.15), pan=0.15)

    elif norm == "cyber_synthwave":
        # Am -> F -> C -> G lush analog pad + warm string chords + 16th pulsing arpeggio bass
        roots = [45, 41, 48, 43]
        chords = [(57, 60, 64), (53, 57, 60), (60, 64, 67), (55, 59, 62)]
        bar_len = dur / 4.0
        f_a = _lock_freq(110.0, dur)
        f_e = _lock_freq(164.81, dur)
        f_e_det = _lock_freq(f_e * 1.003, dur)
        if abs(f_e_det - f_e) < 1e-6:
            f_e_det = f_e + (1.0 / dur)
        f_a_det = _lock_freq(f_a * 0.997, dur)
        if abs(f_a_det - f_a) < 1e-6:
            f_a_det = max(1.0 / dur, f_a - (1.0 / dur))
        lfo = 0.7 + 0.3 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        pad_l = (0.12 * np.sin(2.0 * np.pi * f_a * t) + 0.08 * np.sin(2.0 * np.pi * f_e_det * t)) * lfo
        pad_r = (0.12 * np.sin(2.0 * np.pi * f_a_det * t) + 0.08 * np.sin(2.0 * np.pi * f_e * t)) * lfo
        buf_l += pad_l
        buf_r += pad_r
        for b_i, (root, chord) in enumerate(zip(roots, chords, strict=True)):
            dyn = bar_dyn[b_i]
            _add_cyclic(buf_l, buf_r, int(round(b_i * bar_len * sr)), _synth_warm_strings_pad(chord, bar_len * 1.04, sr, amp=0.072 * dyn), pan=0.0)
            for step_i in range(8):
                onset = int(round((b_i + step_i / 8.0) * bar_len * sr))
                b_m = root if step_i % 2 == 0 else root + 12
                _add_cyclic(buf_l, buf_r, onset, _synth_bass_note(_midi_to_hz(b_m), bar_len / 8.0, sr, amp=0.20 * dyn, punch=1.5), pan=0.0)
                arp_m = chord[step_i % len(chord)] + (12 if step_i >= 4 else 0)
                if b_i == 3 and step_i >= 6:
                    arp_m += 2
                _add_cyclic(buf_l, buf_r, onset, _synth_pulse_note(_midi_to_hz(arp_m), 0.22, sr, duty=0.35, amp=0.08 * dyn), pan=-0.4 + 0.8 * ((step_i % 4) / 3.0))
                if step_i % 4 == 0:
                    _add_cyclic(buf_l, buf_r, onset, _synth_soft_perc(rng, 0.16, sr, kind="kick", amp=0.17 * dyn), pan=0.0)

    elif norm == "edo_shamisen":
        # D In-scale pentatonic (D, Eb, G, A, Bb, D) shamisen + warm low string bed + shakuhachi drone
        f_d = _lock_freq(146.83, dur)
        f_a = _lock_freq(220.0, dur)
        breath = 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        w_air = np.fft.rfftfreq(n, d=1.0 / float(sr))
        air_spec = np.fft.rfft(rng.normal(0.0, 1.0, size=n)) * np.exp(-0.5 * ((w_air - 780.0) / 320.0) ** 2)
        air_spec[0] = 0.0
        air = np.fft.irfft(air_spec, n=n) * 0.045 * breath
        drone = (0.11 * np.sin(2.0 * np.pi * f_d * t) + 0.07 * np.sin(2.0 * np.pi * f_a * t)) * breath
        buf_l += drone * 0.9 + air
        buf_r += drone * 0.9 - air * 0.6
        bar_len = dur / 4.0
        pad_chords = [(50, 55, 57), (50, 51, 57), (50, 55, 58), (50, 55, 57)]
        for b_i, chord in enumerate(pad_chords):
            onset_b = int(round(b_i * bar_len * sr))
            _add_cyclic(buf_l, buf_r, onset_b, _synth_warm_strings_pad(chord, bar_len * 1.05, sr, amp=0.055 * bar_dyn[b_i]), pan=0.0)
            _add_cyclic(buf_l, buf_r, onset_b, _synth_upright_bass_note(_midi_to_hz(38), bar_len * 0.85, sr, amp=0.17 * bar_dyn[b_i]), pan=0.0)
        phrase = [
            (0.0, 50), (0.5, 57), (1.0, 62), (1.5, 63), (2.25, 62), (2.75, 57), (3.15, 58),
            (3.5, 55), (4.0, 50), (4.5, 58), (5.0, 57), (5.75, 55), (6.5, 51), (7.0, 55), (7.45, 50),
        ]
        for beat_pos, mm in phrase:
            onset = int(round((beat_pos / 8.0) * dur * sr))
            pan = -0.25 if mm < 58 else 0.25
            _add_cyclic(buf_l, buf_r, onset, _synth_pluck_note(_midi_to_hz(mm), 0.75, sr, amp=0.24, brightness=1.30), pan=pan)

    elif norm == "whimsical_storybook":
        # Fmaj -> Dm -> Bb -> C7 gentle storybook celesta, warm ensemble strings & pizzicato waltz
        chords = [(53, 57, 60), (50, 53, 57), (46, 50, 53), (48, 52, 55)]
        melody = [65, 69, 72, 69, 62, 65, 69, 65, 70, 69, 65, 62, 67, 64, 60, 64]
        bar_len = dur / 4.0
        for b_i, chord in enumerate(chords):
            dyn = bar_dyn[b_i]
            b_on = int(round(b_i * bar_len * sr))
            _add_cyclic(buf_l, buf_r, b_on, _synth_warm_strings_pad(chord, bar_len * 1.04, sr, amp=0.068 * dyn), pan=0.0)
            _add_cyclic(buf_l, buf_r, b_on, _synth_upright_bass_note(_midi_to_hz(chord[0] - 12), bar_len * 0.75, sr, amp=0.21 * dyn), pan=0.0)
            for k, m in enumerate(chord):
                off = int(round((b_i + (k + 1) * 0.25) * bar_len * sr))
                _add_cyclic(buf_l, buf_r, off, _synth_pluck_note(_midi_to_hz(m), 0.55, sr, amp=0.13 * dyn, brightness=0.8), pan=-0.3 + 0.3 * k)
        step = dur / len(melody)
        for i, mm in enumerate(melody):
            onset = int(round(i * step * sr))
            _add_cyclic(buf_l, buf_r, onset, _synth_celesta_note(_midi_to_hz(mm), step * 1.4, sr, amp=0.17), pan=0.28 * math.sin(i * 0.7))
        # Bar-4 turnaround celesta grace sparkle
        _add_cyclic(buf_l, buf_r, int(round(0.92 * dur * sr)), _synth_celesta_note(_midi_to_hz(72), 0.45, sr, amp=0.12), pan=-0.22)

    elif norm == "gothic_cathedral":
        # Solemn pipe organ Dm -> Bb -> Gm -> A5 chorale with continuous pedal D2 & warm choir pad
        f_pedal = _lock_freq(73.42, dur)
        f_oct = _lock_freq(146.83, dur)
        swell = 0.75 + 0.25 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        pedal = (0.16 * np.sin(2.0 * np.pi * f_pedal * t) + 0.10 * np.sin(2.0 * np.pi * f_oct * t)) * swell
        buf_l += pedal
        buf_r += pedal
        chords = [(50, 57, 62, 65), (46, 53, 58, 62), (43, 50, 55, 58), (45, 52, 57, 61)]
        bar_len = dur / 4.0
        for b_i, chord in enumerate(chords):
            dyn = bar_dyn[b_i]
            onset = int(round(b_i * bar_len * sr))
            _add_cyclic(buf_l, buf_r, onset, _synth_warm_strings_pad(chord[:3], bar_len * 1.08, sr, amp=0.075 * dyn), pan=0.0)
            for k, m in enumerate(chord):
                _add_cyclic(buf_l, buf_r, onset, _synth_brass_note(_midi_to_hz(m), bar_len * 1.05, sr, amp=0.095 * dyn), pan=-0.4 + 0.26 * k)
            if b_i == 3:
                _add_cyclic(buf_l, buf_r, onset + int(round(bar_len * 0.55 * sr)), _synth_felt_piano_note(_midi_to_hz(69), bar_len * 0.65, sr, amp=0.11), pan=0.18)

    elif norm == "chiptune_16bit":
        # Classic 16-bit RPG C -> G -> Am -> F upbeat arpeggio adventure with warm pad foundation
        prog = [(60, 64, 67, 72), (55, 59, 62, 67), (57, 60, 64, 69), (53, 57, 60, 65)]
        bass_roots = [48, 43, 45, 41]
        bar_len = dur / 4.0
        for b_i, (arp, root) in enumerate(zip(prog, bass_roots, strict=True)):
            dyn = bar_dyn[b_i]
            _add_cyclic(buf_l, buf_r, int(round(b_i * bar_len * sr)), _synth_warm_strings_pad(arp[:3], bar_len * 1.02, sr, amp=0.055 * dyn), pan=0.0)
            for sub in range(8):
                onset = int(round((b_i + sub / 8.0) * bar_len * sr))
                note_m = arp[sub % len(arp)] + (12 if (b_i == 3 and sub >= 6) else 0)
                _add_cyclic(buf_l, buf_r, onset, _synth_pulse_note(_midi_to_hz(note_m), bar_len / 7.5, sr, duty=0.25, amp=0.12 * dyn), pan=-0.25 if sub % 2 == 0 else 0.25)
                if sub % 2 == 0:
                    bm = root if sub % 4 == 0 else root + 7
                    _add_cyclic(buf_l, buf_r, onset, _synth_bass_note(_midi_to_hz(bm), bar_len / 4.2, sr, amp=0.20 * dyn, punch=1.4), pan=0.0)

    elif norm == "tense_thriller":
        # F# Phrygian low ostinato + suspended minor-second tension string pads + precision clock ticks
        ostinato = [42, 42, 43, 42, 42, 45, 43, 42] * 2
        step = dur / len(ostinato)
        f_pad1 = _lock_freq(185.0, dur)
        f_pad2 = _lock_freq(196.0, dur)
        swell = 0.55 + 0.45 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        buf_l += 0.075 * np.sin(2.0 * np.pi * f_pad1 * t) * swell
        buf_r += 0.075 * np.sin(2.0 * np.pi * f_pad2 * t) * swell
        bar_len = dur / 4.0
        for b_i, chord in enumerate(((54, 61, 66), (55, 61, 67), (54, 61, 66), (54, 60, 67))):
            _add_cyclic(buf_l, buf_r, int(round(b_i * bar_len * sr)), _synth_warm_strings_pad(chord, bar_len * 1.04, sr, amp=0.062 * bar_dyn[b_i]), pan=0.0)
        for i, bm in enumerate(ostinato):
            onset = int(round(i * step * sr))
            _add_cyclic(buf_l, buf_r, onset, _synth_upright_bass_note(_midi_to_hz(bm), step * 0.78, sr, amp=0.24, punch=1.5), pan=0.0)
            _add_cyclic(buf_l, buf_r, onset, _synth_soft_perc(rng, 0.09, sr, kind="tick", amp=0.068), pan=0.35 if i % 2 == 0 else -0.35)
            if i in (4, 12, 14):
                note_m = 66 if i == 4 else (67 if i == 12 else 69)
                _add_cyclic(buf_l, buf_r, onset, _synth_felt_piano_note(_midi_to_hz(note_m), 1.1, sr, amp=0.14), pan=-0.2)

    else:  # quiet_melancholy
        # Em9 -> Cmaj7 -> G -> D/F# felt piano broken chords + warm ensemble strings & woody root bass
        f_e = _lock_freq(164.81, dur)
        f_b = _lock_freq(246.94, dur)
        swell = 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.0 / dur) * t)
        str_l = 0.075 * np.sin(2.0 * np.pi * f_e * t) * swell
        str_r = 0.075 * np.sin(2.0 * np.pi * f_b * t) * swell
        buf_l += str_l
        buf_r += str_r
        arps = [
            (52, 59, 64, 66),
            (48, 55, 60, 64),
            (55, 59, 62, 67),
            (54, 57, 62, 66),
        ]
        bass_notes = (40, 36, 43, 42)
        bar_len = dur / 4.0
        for b_i, (arp, bm) in enumerate(zip(arps, bass_notes, strict=True)):
            dyn = bar_dyn[b_i]
            b_on = int(round(b_i * bar_len * sr))
            _add_cyclic(buf_l, buf_r, b_on, _synth_warm_strings_pad(arp[:3], bar_len * 1.04, sr, amp=0.072 * dyn), pan=0.0)
            _add_cyclic(buf_l, buf_r, b_on, _synth_upright_bass_note(_midi_to_hz(bm), bar_len * 0.85, sr, amp=0.18 * dyn), pan=0.0)
            for k, m in enumerate(arp):
                onset = int(round((b_i + k * 0.25) * bar_len * sr))
                _add_cyclic(buf_l, buf_r, onset, _synth_felt_piano_note(_midi_to_hz(m), bar_len * 0.85, sr, amp=0.18 * dyn), pan=-0.28 + 0.18 * k)
            if b_i == 3:
                _add_cyclic(buf_l, buf_r, b_on + int(round(bar_len * 0.78 * sr)), _synth_felt_piano_note(_midi_to_hz(67), bar_len * 0.35, sr, amp=0.12), pan=0.22)

    # Analog stereo chorus warmth + gentle >7.5 kHz HF rolloff so underscore sits softly behind speech
    buf_l, buf_r = _apply_stereo_chorus_warmth(buf_l, buf_r, sr, dur, mix=0.18)
    buf_l = _apply_gentle_hf_rolloff(buf_l, sr, cutoff_hz=7500.0)
    buf_r = _apply_gentle_hf_rolloff(buf_r, sr, cutoff_hz=7500.0)

    # DC remove + joint stereo RMS mastering tuned for full, present cinematic underscore
    buf_l = buf_l - float(np.mean(buf_l))
    buf_r = buf_r - float(np.mean(buf_r))
    rms = float(np.sqrt(0.5 * (np.mean(buf_l * buf_l) + np.mean(buf_r * buf_r))))
    if rms > 1e-7:
        gain = min(6.0, 0.135 / rms)
        buf_l *= gain
        buf_r *= gain

    peak = float(max(np.max(np.abs(buf_l)), np.max(np.abs(buf_r))))
    if peak > 0.48:
        scale = 0.48 / peak
        buf_l *= scale
        buf_r *= scale

    if stereo:
        return _encode_wav_pcm16(np.stack([buf_l, buf_r], axis=1), sr, 2)
    mono = 0.5 * (buf_l + buf_r)
    return _encode_wav_pcm16(mono, sr, 1)


def _is_safe_external_audio_url(raw_url: str) -> bool:
    import ipaddress
    import urllib.parse

    parsed = urllib.parse.urlparse(str(raw_url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower().strip(".")
    if host in {"metadata.google.internal", "metadata.goog", "instance-data"}:
        return False
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            return False
    except ValueError:
        pass
    return True


def _try_synthesize_external_music(
    theme: str,
    *,
    duration_sec: float = 8.0,
    music_engine: Any = None,
) -> tuple[bytes, str] | None:
    """Optionally call an opted-in external neural music score endpoint (`extra.music_endpoint`)."""
    if music_engine is None or not getattr(music_engine, "enabled", False):
        return None
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
            raise ValueError(f"Redirects are not allowed for external music endpoint (HTTP {code})")

    extra = getattr(music_engine, "extra", None) or {}
    custom_ep = str(extra.get("music_endpoint") or "").strip().rstrip("/")
    if not _is_safe_external_audio_url(custom_ep):
        return None
    meta = next((item for item in SCORE_THEME_CATALOG if item["id"] == theme), None)
    desc = meta["description"] if meta else theme.replace("_", " ")
    prompt = f"seamless instrumental comic book underscore, {theme.replace('_', ' ')}: {desc}"
    max_music_bytes = 20 * 1024 * 1024
    try:
        payload = json.dumps({"prompt": prompt, "theme": theme, "duration_sec": float(duration_sec)}).encode("utf-8")
        req = urllib.request.Request(
            custom_ep,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "audio/wav"},
            method="POST",
        )
        opener = urllib.request.build_opener(_NoRedirect())
        with opener.open(req, timeout=25.0) as resp:
            raw = resp.read(max_music_bytes + 1)
        if len(raw) > max_music_bytes:
            return None
        if len(raw) >= 44 and raw[:4] == b"RIFF":
            with wave.open(io.BytesIO(raw), "rb") as wf:
                sr = wf.getframerate()
                nch = wf.getnchannels()
                nf = wf.getnframes()
                if (
                    wf.getsampwidth() == 2
                    and nch in (1, 2)
                    and 8000 <= sr <= 96000
                    and 0 < nf <= sr * 60
                ):
                    return raw, str(extra.get("music_model") or "external_neural_music")
    except Exception:
        return None
    return None


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".score_", suffix=".wav", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def ensure_music_score_wav(
    project_slug: str,
    project_dir: Path,
    theme: str,
    *,
    duration_sec: float = 8.0,
    stereo: bool = True,
    force: bool = False,
    music_engine: Any = None,
) -> dict[str, Any]:
    """Ensure a deterministic loopable musical score WAV exists in `project_dir/audio/`."""
    norm = normalize_music_theme(theme) or "noir_detective"
    ext_ep = ""
    if music_engine is not None and getattr(music_engine, "enabled", False):
        cand_ep = str((getattr(music_engine, "extra", None) or {}).get("music_endpoint") or "").strip().rstrip("/")
        if cand_ep.startswith(("http://", "https://")):
            ext_ep = cand_ep
    key = music_cache_key(norm, stereo=stereo, duration_sec=duration_sec, music_endpoint=ext_ep or None)
    target_path = project_dir / "audio" / f"{key}.wav"
    existed = target_path.is_file() and target_path.stat().st_size >= 44
    used_model = f"procedural_score_{SCORE_SYNTH_VERSION}"
    if force or not existed:
        ext = _try_synthesize_external_music(norm, duration_sec=duration_sec, music_engine=music_engine)
        if ext is not None:
            wav_bytes, used_model = ext
        else:
            wav_bytes = synthesize_music_score_wav(norm, duration_sec=duration_sec, stereo=stereo)
        _atomic_write(target_path, wav_bytes)
    elif ext_ep:
        used_model = str((getattr(music_engine, "extra", None) or {}).get("music_model") or "external_neural_music")
    dur = float(duration_sec)
    try:
        with wave.open(str(target_path), "rb") as wf:
            if wf.getframerate() > 0:
                dur = round(wf.getnframes() / float(wf.getframerate()), 3)
    except Exception:
        pass
    return {
        "ok": True,
        "cache_key": key,
        "theme": norm,
        "audio_url": f"/api/projects/{project_slug}/files/audio/{key}.wav",
        "duration_sec": dur,
        "cached": (existed and not force),
        "model": used_model,
    }
