"""Pure-NumPy 18-category acoustic/physical-modeling comic foley SFX synthesizer."""

from __future__ import annotations

import hashlib
import io
import wave
from typing import Any

import numpy as np

from panelpress.sfx_lexicon import normalize_sfx_text

SFX_SYNTH_VERSION = "v2"

SFX_CATEGORIES: tuple[str, ...] = (
    "explosion",
    "glass_shatter",
    "blade_metal",
    "electric_zap",
    "thunder",
    "engine_roar",
    "whoosh_speed",
    "comic_hit",
    "heavy_impact",
    "water_liquid",
    "fire_sizzle",
    "tear_cloth",
    "mech_click",
    "creak_scrape",
    "chime_bell",
    "tech_ping",
    "footstep_patter",
    "breath_vocal",
    "magic_shimmer",
    "crowd_applause",
)

_DETAILED_SFX_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("explosion", ("KABOOM", "KA-BOOM", "KRA-KOOM", "KRAKOOM", "BOOM", "BLAST", "DETONAT")),
    ("glass_shatter", ("SHATTER", "SPLINTER", "BREAK", "TINKLE", "GLASS")),
    ("blade_metal", ("SHING", "CLANG", "CLASH", "SLASH", "SLICE", "SWING", "PARRY", "SWORD", "RAPIER")),
    (
        "magic_shimmer",
        ("SHIMMER", "ARCANE", "SPELL", "PORTAL", "WARP", "TELEPORT", "AURA", "CONJURE", "MYSTIC", "SPARKLE"),
    ),
    ("footstep_patter", ("PATTER", "STEP", "SHUFFLE", "TRUDGE", "MARCH", "CLOP")),
    ("electric_zap", ("KZZZT", "ZZZT", "BZZT", "ZAP", "SPARK", "TZZT", "ELECTR", "ARC", "SURGE")),
    ("thunder", ("THUNDER", "RUMBLE")),
    ("engine_roar", ("VWOOOM", "VROOM", "ROAR", "MOTOR", "TURBO", "ENGINE", "REV")),
    (
        "crowd_applause",
        ("APPLAUSE", "CHEER", "CLAP", "OVATION", "CHANT", "BRAVO", "CROWD"),
    ),
    (
        "whoosh_speed",
        ("WHOOSH", "FWOOSH", "SWOOSH", "SWISH", "WHISH", "WHIZZ", "WHIZ", "DASH", "ZIP", "ZOOM", "GUST", "FSHH", "FLAP", "WHIR"),
    ),
    ("comic_hit", ("POW", "BAM", "WHAM", "SMACK", "SLAP", "WHACK", "THWACK", "BONK", "BASH", "CLONK", "BIFF", "ZOK")),
    ("heavy_impact", ("THUD", "CRASH", "SLAM", "SMASH", "BANG", "BLAM", "THUMP", "CRUNCH", "STOMP", "PUNCH", "KICK", "THOCK")),
    ("water_liquid", ("SPLASH", "SPLISH", "SPLOSH", "DRIP", "DROP", "PLOP", "POUR", "GUSH", "SQUELCH", "SQUISH", "SPLAT", "BUBBLE")),
    ("fire_sizzle", ("SIZZLE", "CRACKLE", "FIZZLE", "FIZZ", "HISS", "BURN", "SCORCH")),
    ("tear_cloth", ("RIP", "TEAR", "SHRED", "CRUMPLE", "SPLIT", "SNAP", "CRACK")),
    ("mech_click", ("CLICK", "CLACK", "CLANK", "CLUNK", "LOCK", "CLINK", "TICK", "TOCK", "RATTLE", "CLATTER", "JANGLE", "JINGLE", "KNOCK")),
    ("creak_scrape", ("CREAK", "GROAN", "SCRAPE", "SCRATCH", "SCREECH", "SQUEAK", "SQUEAL", "SHRIEK", "GRIND")),
    ("chime_bell", ("CHIME", "DING", "DONG", "RING", "BELL", "TWINKLE", "GLINT", "TINK", "GONG")),
    ("tech_ping", ("PING", "BLIP", "BEEP", "BUZZ", "HUM", "PULSE", "ZING", "SONAR", "RADAR")),
    (
        "breath_vocal",
        ("GASP", "SIGH", "PANT", "HUFF", "GRUNT", "GROWL", "SNARL", "COUGH", "YELP", "SOB", "SHHH", "SHH", "TCH", "TSK", "HMPH", "HEH", "CHOMP", "MUNCH", "GULP", "WHOA", "YAWN", "BARK", "SNORT", "SNICKER", "SNIFF", "ACK", "AGH", "AARGH", "AHH", "UGH"),
    ),
)


def list_sfx_categories() -> list[str]:
    """Return all 18 supported physical-modeling foley SFX categories."""
    return list(SFX_CATEGORIES)


def categorize_sfx_detailed(sfx_text: str) -> str:
    """Map normalized comic SFX text to one of the 18 acoustic foley categories."""
    upper = normalize_sfx_text(sfx_text)
    for category, tokens in _DETAILED_SFX_RULES:
        if any(tok in upper for tok in tokens):
            return category
    return "heavy_impact"


def _bandpass_fft(sig: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    n = sig.size
    if n < 8:
        return sig
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    lo = max(10.0, float(lo_hz))
    hi = max(lo + 20.0, float(hi_hz))
    center = 0.5 * (lo + hi)
    bw = max(40.0, 0.5 * (hi - lo))
    # Smooth Gaussian-skirt bandpass avoids ringing artifacts
    mask = np.where((freqs >= lo) & (freqs <= hi), 1.0, 0.0)
    skirt = np.exp(-0.5 * ((freqs - center) / (bw * 1.15)) ** 2)
    weights = np.maximum(mask * 0.85, skirt * 0.65)
    weights[0] = 0.0
    return np.fft.irfft(np.fft.rfft(sig) * weights, n=n)


def _lowpass_fft(sig: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    n = sig.size
    if n < 8:
        return sig
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    c = max(20.0, float(cutoff_hz))
    weights = 1.0 / np.sqrt(1.0 + np.power(freqs / c, 4.0))
    weights[0] = 0.0
    return np.fft.irfft(np.fft.rfft(sig) * weights, n=n)


def _highpass_fft(sig: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    n = sig.size
    if n < 8:
        return sig
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    c = max(20.0, float(cutoff_hz))
    weights = np.power(np.maximum(freqs, 1.0) / c, 2.0) / (
        1.0 + np.power(np.maximum(freqs, 1.0) / c, 2.0)
    )
    weights[0] = 0.0
    return np.fft.irfft(np.fft.rfft(sig) * weights, n=n)


def _master_and_encode_wav(
    sig: np.ndarray,
    sr: int,
    *,
    target_rms: float = 0.125,
    peak_ceiling: float = 0.68,
    fade_in_ms: float = 4.0,
    fade_out_ms: float = 14.0,
) -> bytes:
    arr = np.asarray(sig, dtype=np.float64)
    if arr.size == 0:
        arr = np.zeros(int(sr * 0.2), dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = arr - float(np.mean(arr))

    # Click-free raised-cosine edge fades
    fi = min(arr.size // 6, max(1, int(round(fade_in_ms * 0.001 * sr))))
    fo = min(arr.size // 4, max(1, int(round(fade_out_ms * 0.001 * sr))))
    if fi > 1:
        t_in = np.linspace(0.0, 1.0, fi, endpoint=False)
        arr[:fi] *= 0.5 * (1.0 - np.cos(np.pi * t_in))
    if fo > 1:
        t_out = np.linspace(1.0, 0.0, fo, endpoint=False)
        arr[-fo:] *= 0.5 * (1.0 - np.cos(np.pi * t_out))

    active = arr[np.abs(arr) > 0.008]
    rms = float(np.sqrt(np.mean(active * active))) if active.size >= 48 else float(np.sqrt(np.mean(arr * arr)))
    if rms > 1e-7:
        gain = min(8.0, float(target_rms) / rms)
        arr = arr * gain

    knee = float(peak_ceiling) * 0.82
    mag = np.abs(arr)
    above = mag > knee
    if np.any(above):
        headroom = max(1e-6, float(peak_ceiling) - knee)
        arr = arr.copy()
        arr[above] = np.sign(arr[above]) * (knee + headroom * np.tanh((mag[above] - knee) / headroom))

    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def synthesize_sfx_stinger_wav(
    sfx_text: str,
    sample_rate: int = 24000,
    *,
    category_override: str | None = None,
) -> bytes:
    """Synthesize a deterministic 24kHz 16-bit PCM WAV comic foley stinger."""
    sr = max(8000, int(sample_rate))
    clean = normalize_sfx_text(sfx_text) or "THUD"
    category = (
        category_override
        if category_override in SFX_CATEGORIES
        else categorize_sfx_detailed(clean)
    )
    seed_bytes = hashlib.sha256(f"{SFX_SYNTH_VERSION}|{clean}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    # Per-word deterministic timbre variation so distinct words in the same category sound unique
    pitch_m = 0.88 + 0.26 * (seed_bytes[8] / 255.0)
    dur_m = 0.90 + 0.25 * (seed_bytes[9] / 255.0)

    def _time(base_dur: float) -> tuple[float, int, np.ndarray]:
        dur = max(0.18, min(1.8, base_dur * dur_m))
        n = int(round(sr * dur))
        return dur, n, np.linspace(0.0, dur, n, endpoint=False)

    if category == "explosion":
        dur, n, t = _time(0.95)
        f_sub = (26.0 + 96.0 * np.exp(-t * 10.5)) * pitch_m
        sub = np.sin(2.0 * np.pi * np.cumsum(f_sub) / sr) * np.exp(-t * 3.4)
        noise = rng.normal(0.0, 1.0, size=n)
        punch = _bandpass_fft(noise, sr, 90.0, 420.0) * np.exp(-t * 14.0) * 2.2
        debris = _lowpass_fft(noise, sr, 1800.0) * np.exp(-t * 2.6) * 0.9
        crackles = np.where(rng.random(n) > 0.992, rng.normal(0.0, 1.0, size=n), 0.0)
        crackles = _highpass_fft(crackles, sr, 900.0) * np.exp(-t * 2.9) * 1.4
        sig = np.tanh((sub * 1.1 + punch + debris + crackles) * 1.35)

    elif category == "glass_shatter":
        dur, n, t = _time(0.76)
        noise = rng.normal(0.0, 1.0, size=n)
        crack = _highpass_fft(noise, sr, 2400.0) * np.exp(-t * 42.0) * 1.8
        shards = np.zeros(n, dtype=np.float64)
        for _ in range(18):
            onset = int(rng.uniform(0.0, 0.36) * sr)
            if onset >= n - 16:
                continue
            rem = n - onset
            tt = np.arange(rem, dtype=np.float64) / sr
            freq = float(rng.uniform(1750.0, 7600.0)) * pitch_m
            decay = float(rng.uniform(14.0, 34.0))
            amp = float(rng.uniform(0.08, 0.24))
            shards[onset:] += amp * np.sin(2.0 * np.pi * freq * tt) * np.exp(-tt * decay)
        sig = crack + shards

    elif category == "blade_metal":
        dur, n, t = _time(0.72)
        swish_env = np.exp(-0.5 * ((t - 0.11) / 0.055) ** 2)
        swish = _bandpass_fft(rng.normal(0.0, 1.0, size=n), sr, 1100.0, 4600.0) * swish_env * 0.95
        partials = (1420.0, 2190.0, 2980.0, 3810.0, 4760.0)
        ring = np.zeros(n, dtype=np.float64)
        for idx, pf in enumerate(partials):
            f = pf * pitch_m
            fm = 0.008 * np.sin(2.0 * np.pi * (6.0 + idx * 1.7) * t)
            ring += (0.36 / (idx + 1.0)) * np.sin(2.0 * np.pi * f * (1.0 + fm) * t) * np.exp(-t * (4.2 + idx * 1.6))
        onset = np.clip((t - 0.03) / 0.015, 0.0, 1.0)
        sig = swish + ring * onset

    elif category == "electric_zap":
        dur, n, t = _time(0.46)
        mod = 1.0 + 0.45 * np.sign(np.sin(2.0 * np.pi * (38.0 + 18.0 * pitch_m) * t))
        f_base = (240.0 + 1750.0 * np.exp(-t * 9.5)) * pitch_m * mod
        phase = 2.0 * np.pi * np.cumsum(f_base) / sr
        arc = np.tanh(2.8 * np.sin(phase)) * np.exp(-t * 7.2) * 0.55
        sparks = np.where(rng.random(n) > 0.955, rng.normal(0.0, 1.0, size=n), 0.0)
        sparks = _highpass_fft(sparks, sr, 1600.0) * np.exp(-t * 6.5) * 1.3
        sig = arc + sparks

    elif category == "thunder":
        dur, n, t = _time(1.25)
        noise = rng.normal(0.0, 1.0, size=n)
        rumble = _lowpass_fft(noise, sr, 240.0 * pitch_m)
        env = (
            np.exp(-t * 2.1) * (0.55 + 0.45 * np.sin(2.0 * np.pi * 2.4 * t) ** 2)
            + 0.45 * np.exp(-0.5 * ((t - 0.52) / 0.16) ** 2)
        )
        crack = _bandpass_fft(noise, sr, 500.0, 2600.0) * np.exp(-t * 16.0) * 0.55
        sig = rumble * env * 2.4 + crack

    elif category == "engine_roar":
        dur, n, t = _time(0.84)
        rpm = (68.0 + 95.0 * np.sin(np.pi * np.power(t / dur, 0.72))) * pitch_m
        rpm *= 1.0 + 0.04 * np.sin(2.0 * np.pi * 22.0 * t)
        ph = 2.0 * np.pi * np.cumsum(rpm) / sr
        saw = (2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0)
        body = _lowpass_fft(saw, sr, 720.0) * 0.55
        exhaust = _bandpass_fft(rng.normal(0.0, 1.0, size=n), sr, 180.0, 1400.0) * 0.55
        env = np.power(np.sin(np.pi * t / dur), 0.55)
        sig = np.tanh((body + exhaust) * env * 1.5)

    elif category == "whoosh_speed":
        dur, n, t = _time(0.54)
        noise = rng.normal(0.0, 1.0, size=n)
        # Dual-band Doppler morph crossfade from high incoming -> low receding
        hi_band = _bandpass_fft(noise, sr, 1000.0 * pitch_m, 3400.0 * pitch_m)
        lo_band = _bandpass_fft(noise, sr, 240.0 * pitch_m, 1100.0 * pitch_m)
        morph = np.clip(t / dur, 0.0, 1.0)
        env = np.sin(np.pi * morph) ** 1.45
        doppler_f = (260.0 + 620.0 * np.sin(np.pi * morph)) * pitch_m
        air_tone = np.sin(2.0 * np.pi * np.cumsum(doppler_f) / sr) * 0.14
        sig = (hi_band * (1.0 - morph) * 1.5 + lo_band * morph * 1.7 + air_tone) * env

    elif category == "comic_hit":
        dur, n, t = _time(0.36)
        f = (68.0 + 280.0 * np.exp(-t * 28.0)) * pitch_m
        punch = np.sin(2.0 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 15.0)
        whip = _bandpass_fft(rng.normal(0.0, 1.0, size=n), sr, 800.0, 4800.0) * np.exp(-t * 36.0) * 1.65
        snap = np.sin(2.0 * np.pi * 640.0 * pitch_m * t) * np.exp(-t * 42.0) * 0.35
        sig = np.tanh((punch * 0.95 + whip + snap) * 1.4)

    elif category == "heavy_impact":
        dur, n, t = _time(0.56)
        f = (38.0 + 150.0 * np.exp(-t * 18.0)) * pitch_m
        body = np.sin(2.0 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 7.8)
        crunch = _bandpass_fft(rng.normal(0.0, 1.0, size=n), sr, 280.0, 2400.0) * np.exp(-t * 21.0) * 0.9
        # Subtle short room bounce
        tap = int(0.068 * sr)
        raw = body * 0.95 + crunch
        if tap < n:
            raw[tap:] += raw[:-tap] * 0.18
        sig = raw

    elif category == "water_liquid":
        dur, n, t = _time(0.58)
        splash = _bandpass_fft(rng.normal(0.0, 1.0, size=n), sr, 500.0, 3600.0) * np.exp(-t * 7.5) * 0.75
        bubbles = np.zeros(n, dtype=np.float64)
        for _ in range(7):
            onset = int(rng.uniform(0.01, 0.34) * sr)
            b_len = min(n - onset, int(rng.uniform(0.035, 0.085) * sr))
            if b_len <= 12:
                continue
            f0 = float(rng.uniform(340.0, 920.0)) * pitch_m
            f1 = f0 * float(rng.uniform(1.6, 2.5))
            fb = np.linspace(f0, f1, b_len)
            env_b = np.sin(np.pi * np.arange(b_len) / b_len) ** 1.3
            bubbles[onset : onset + b_len] += 0.34 * np.sin(2.0 * np.pi * np.cumsum(fb) / sr) * env_b
        sig = splash + bubbles

    elif category == "fire_sizzle":
        dur, n, t = _time(0.72)
        noise = rng.normal(0.0, 1.0, size=n)
        hiss = _highpass_fft(noise, sr, 2000.0 * pitch_m) * np.sin(np.pi * t / dur) ** 0.7 * 0.6
        pops = np.where(rng.random(n) > 0.991, rng.normal(0.0, 1.0, size=n), 0.0)
        pops = _bandpass_fft(pops, sr, 1200.0, 6200.0) * 1.9
        sig = hiss + pops

    elif category == "tear_cloth":
        dur, n, t = _time(0.46)
        noise = rng.normal(0.0, 1.0, size=n)
        pulses = 0.55 + 0.45 * np.sign(np.sin(2.0 * np.pi * 24.0 * pitch_m * t + 1.5 * np.sin(2.0 * np.pi * 5.0 * t)))
        rip = _bandpass_fft(noise, sr, 750.0 * pitch_m, 4200.0 * pitch_m) * pulses
        env = np.sin(np.pi * t / dur) ** 0.65 * (0.4 + 0.6 * np.clip(t / dur, 0.0, 1.0))
        sig = rip * env * 1.25

    elif category == "mech_click":
        dur, n, t = _time(0.32)
        noise = rng.normal(0.0, 1.0, size=n)
        hit1 = _bandpass_fft(noise, sr, 900.0, 5200.0) * np.exp(-t * 80.0) * 1.3
        hit1 += 0.45 * np.sin(2.0 * np.pi * 1120.0 * pitch_m * t) * np.exp(-t * 48.0)
        t2 = np.maximum(0.0, t - 0.062)
        mask2 = (t >= 0.062).astype(np.float64)
        hit2 = (
            _bandpass_fft(noise, sr, 600.0, 3400.0) * np.exp(-t2 * 70.0) * 0.9
            + 0.35 * np.sin(2.0 * np.pi * 760.0 * pitch_m * t2) * np.exp(-t2 * 36.0)
        ) * mask2
        sig = hit1 + hit2

    elif category == "creak_scrape":
        dur, n, t = _time(0.74)
        # Stick-slip resonant friction pulses
        pulse_rate = (145.0 + 90.0 * np.sin(2.0 * np.pi * 3.1 * t) + 35.0 * np.sin(2.0 * np.pi * 9.3 * t)) * pitch_m
        ph = 2.0 * np.pi * np.cumsum(pulse_rate) / sr
        train = np.power(np.maximum(0.0, np.sin(ph)), 5.0)
        formant = _bandpass_fft(train, sr, 420.0 * pitch_m, 1650.0 * pitch_m)
        env = np.sin(np.pi * t / dur) ** 0.75 * (0.6 + 0.4 * np.sin(2.0 * np.pi * 6.5 * t))
        sig = formant * env * 2.2

    elif "HUM" in clean or "DRONE" in clean:
        dur, n, t = _time(0.95)
        f0 = 110.0 * pitch_m
        vib = 1.0 + 0.012 * np.sin(2.0 * np.pi * 3.5 * t)
        drone = (
            0.55 * np.sin(2.0 * np.pi * f0 * vib * t)
            + 0.28 * np.sin(2.0 * np.pi * (f0 * 1.5) * t)
            + 0.14 * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
        )
        env = np.minimum(1.0, t / 0.09) * np.exp(-np.maximum(0.0, t - 0.18) * 1.6)
        sig = _lowpass_fft(drone + rng.normal(0.0, 0.03, size=n), sr, 620.0) * env

    elif category == "chime_bell":
        dur, n, t = _time(0.95)
        f0 = (680.0 if "DONG" not in clean and "GONG" not in clean else 260.0) * pitch_m
        modes = (
            (1.0, 0.58, 3.0),
            (2.0, 0.30, 4.2),
            (2.76, 0.22, 5.4),
            (4.07, 0.14, 7.2),
            (5.40, 0.09, 9.0),
        )
        sig = np.zeros(n, dtype=np.float64)
        for mult, amp, dec in modes:
            sig += amp * np.sin(2.0 * np.pi * (f0 * mult) * t) * np.exp(-t * dec)
        if "GONG" in clean:
            sig += _lowpass_fft(rng.normal(0.0, 1.0, size=n), sr, 600.0) * np.exp(-t * 2.2) * 0.35

    elif category == "tech_ping":
        dur, n, t = _time(0.48)
        f0 = 1040.0 * pitch_m
        fm = 0.08 * np.sin(2.0 * np.pi * 18.0 * t) * np.exp(-t * 8.0)
        ping = np.sin(2.0 * np.pi * f0 * (1.0 + fm) * t) * np.exp(-t * 5.8)
        harm = 0.32 * np.sin(2.0 * np.pi * (f0 * 1.5) * t) * np.exp(-t * 9.5)
        click = 0.18 * np.sin(2.0 * np.pi * (f0 * 3.0) * t) * np.exp(-t * 60.0)
        sig = ping + harm + click

    elif category == "footstep_patter":
        dur, n, t = _time(0.76)
        noise = rng.normal(0.0, 1.0, size=n)
        sig = np.zeros(n, dtype=np.float64)
        for idx, offset in enumerate((0.02, 0.24, 0.45)):
            if offset >= dur - 0.05:
                continue
            dt = np.maximum(0.0, t - offset)
            m = (t >= offset).astype(np.float64)
            step_gain = 1.0 if idx % 2 == 0 else 0.84
            thud = np.sin(2.0 * np.pi * (78.0 * pitch_m) * dt) * np.exp(-dt * 28.0) * 0.7
            scuff = _bandpass_fft(noise, sr, 420.0, 2100.0) * np.exp(-dt * 38.0) * 0.55
            sig += step_gain * (thud + scuff) * m

    elif category == "magic_shimmer":
        dur, n, t = _time(0.92)
        notes = (523.25, 659.25, 783.99, 1046.50, 1318.51, 1567.98)
        chimes = np.zeros(n, dtype=np.float64)
        for idx, base_f in enumerate(notes):
            onset = int((0.02 + idx * 0.065) * sr)
            if onset >= n - 16:
                continue
            rem = n - onset
            tt = np.arange(rem, dtype=np.float64) / sr
            f = base_f * pitch_m * (1.0 + 0.012 * np.sin(2.0 * np.pi * 7.5 * tt))
            chimes[onset:] += (0.28 / (1.0 + idx * 0.14)) * np.sin(2.0 * np.pi * f * tt) * np.exp(-tt * (4.2 + idx * 0.45))
        airy = _bandpass_fft(rng.normal(0.0, 1.0, size=n), sr, 1800.0 * pitch_m, 6400.0 * pitch_m)
        airy *= np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.3 * 0.35
        sig = chimes + airy

    elif category == "crowd_applause":
        dur, n, t = _time(1.10)
        noise = rng.normal(0.0, 1.0, size=n)
        claps = np.zeros(n, dtype=np.float64)
        for _ in range(28):
            onset = int(rng.uniform(0.01, max(0.05, dur - 0.14)) * sr)
            clen = min(n - onset, int(rng.uniform(0.018, 0.045) * sr))
            if clen <= 12:
                continue
            tt = np.arange(clen, dtype=np.float64) / sr
            burst = _bandpass_fft(
                rng.normal(0.0, 1.0, size=clen),
                sr,
                float(rng.uniform(850.0, 1450.0)) * pitch_m,
                float(rng.uniform(2800.0, 5200.0)) * pitch_m,
            )
            claps[onset : onset + clen] += burst * np.exp(-tt * 75.0) * float(rng.uniform(0.4, 0.9))
        chorus = _bandpass_fft(noise, sr, 340.0 * pitch_m, 1400.0 * pitch_m)
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.7
        sig = (claps * 0.95 + chorus * 0.55) * env

    else:  # breath_vocal
        dur, n, t = _time(0.56)
        noise = rng.normal(0.0, 1.0, size=n)
        if any(tok in clean for tok in ("GASP", "WHOA", "YELP")):
            env = np.exp(-0.5 * ((t - 0.12) / 0.08) ** 2)
            breath = _bandpass_fft(noise, sr, 600.0 * pitch_m, 3000.0 * pitch_m)
        elif any(tok in clean for tok in ("GROWL", "SNARL", "GRUNT")):
            f_growl = 95.0 * pitch_m * (1.0 + 0.12 * np.sin(2.0 * np.pi * 21.0 * t))
            growl = np.tanh(2.4 * np.sin(2.0 * np.pi * np.cumsum(f_growl) / sr))
            env = np.sin(np.pi * t / dur) ** 0.8
            breath = growl * 0.55 + _bandpass_fft(noise, sr, 240.0, 1100.0) * 0.55
        else:
            env = np.sin(np.pi * t / dur) ** 1.15
            breath = _bandpass_fft(noise, sr, 480.0 * pitch_m, 2300.0 * pitch_m)
        sig = breath * env

    return _master_and_encode_wav(sig, sr)


def build_sfx_comparison_report(sfx_words: list[str], sample_rate: int = 24000) -> list[dict[str, Any]]:
    """Utility summarizing duration, RMS, peak, and category for a list of SFX words."""
    report: list[dict[str, Any]] = []
    for word in sfx_words:
        cat = categorize_sfx_detailed(word)
        wav_bytes = synthesize_sfx_stinger_wav(word, sample_rate=sample_rate)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(frames), dtype="<i2").astype(np.float64) / 32768.0
        report.append(
            {
                "sfx": word,
                "category": cat,
                "duration_sec": round(frames / float(sr), 3) if sr else 0.0,
                "rms": round(float(np.sqrt(np.mean(pcm * pcm))), 4) if pcm.size else 0.0,
                "peak": round(float(np.max(np.abs(pcm))), 4) if pcm.size else 0.0,
                "bytes": len(wav_bytes),
            }
        )
    return report
