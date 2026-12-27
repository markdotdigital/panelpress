"""Non-destructive scene tone matching (Reinhard-style statistics transfer).

Given a panel image, the tone statistics of its character patch (the same face/upper-torso
patch the Page Critic measures) and the statistics of a target patch, :func:`tone_match_image`
returns a graded copy whose character patch lands near the target while the whole panel is
graded coherently. Everything here is a pure function of its inputs: no I/O, no project state.

Colour space: CIELAB (D65), implemented with a small numpy sRGB<->Lab pair. Reinhard et al.
("Color Transfer between Images", 2001) matched per-channel mean/std in a decorrelated space so
that a brightness fix does not leak into hue; Lab is perceptually decorrelated (L* vs a*/b*),
which is exactly the failure here (one panel is *brighter*, not differently tinted). The
conversion is ~25 lines of closed-form maths, is verified by a round-trip test, and runs on a
1.5 MP panel in tens of milliseconds. Per-channel scale is clamped to ``[0.7, 1.4]`` so a flat or
noisy patch can never crush or blow out the rest of the panel.

B&W manga panels use a *luma-only* transfer in sRGB luma (the quantity the critic measures for
B&W), applied as one additive offset to every channel, so grayscale stays exactly grayscale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from panelpress.page_critic import patch_pixel_box

DEFAULT_STRENGTH = 0.85
SCALE_MIN = 0.7
SCALE_MAX = 1.4
_STD_EPS = 1e-3

# "Already matched" thresholds: skip regrading a panel whose patch is indistinguishable.
CLOSE_DELTA_E = 2.0
CLOSE_STD_RATIO = 0.07

_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_EPS = 216.0 / 24389.0
_KAPPA = 24389.0 / 27.0


@dataclass(frozen=True)
class ToneStats:
    """Per-channel mean/std of a character patch in Lab, plus sRGB luma mean/std (B&W path)."""

    lab_mean: tuple[float, float, float]
    lab_std: tuple[float, float, float]
    luma_mean: float
    luma_std: float

    def to_dict(self) -> dict[str, object]:
        return {
            "lab_mean": [round(v, 3) for v in self.lab_mean],
            "lab_std": [round(v, 3) for v in self.lab_std],
            "luma_mean": round(self.luma_mean, 3),
            "luma_std": round(self.luma_std, 3),
        }


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0..255, shape ``(..., 3)``) -> CIELAB D65 float32 array of the same leading shape."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (lin @ _RGB_TO_XYZ.T) / _WHITE_D65
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16.0) / 116.0)
    lab = np.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )
    return lab.astype(np.float32)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB D65 ``(..., 3)`` -> sRGB float32 in 0..255 (clipped to gamut)."""
    lab64 = np.asarray(lab, dtype=np.float64)
    fy = (lab64[..., 0] + 16.0) / 116.0
    fx = fy + lab64[..., 1] / 500.0
    fz = fy - lab64[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    f3 = f**3
    xyz = np.where(f3 > _EPS, f3, (116.0 * f - 16.0) / _KAPPA) * _WHITE_D65
    lin = np.clip(xyz @ _XYZ_TO_RGB.T, 0.0, 1.0)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return (np.clip(c, 0.0, 1.0) * 255.0).astype(np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def compute_tone_stats(
    img: Image.Image,
    patch_norm: tuple[float, float, float, float],
) -> ToneStats:
    """Tone stats of ``img``'s patch; the box is the critic's (``patch_pixel_box``)."""
    rgb = img.convert("RGB")
    try:
        box = patch_pixel_box(rgb.size, patch_norm)
        crop = rgb.crop(box)
        try:
            arr = np.asarray(crop, dtype=np.float32)
        finally:
            crop.close()
    finally:
        rgb.close()
    lab = srgb_to_lab(arr).reshape(-1, 3).astype(np.float64)
    y = _luma(arr.astype(np.float64)).reshape(-1)
    return ToneStats(
        lab_mean=tuple(float(v) for v in lab.mean(axis=0)),  # type: ignore[arg-type]
        lab_std=tuple(float(v) for v in lab.std(axis=0)),  # type: ignore[arg-type]
        luma_mean=float(y.mean()),
        luma_std=float(y.std()),
    )


def median_tone_stats(stats: list[ToneStats]) -> ToneStats:
    """Per-component median of several patches (robust target for a scene group)."""
    if not stats:
        raise ValueError("median_tone_stats requires at least one ToneStats")
    mean = np.median(np.array([s.lab_mean for s in stats], dtype=np.float64), axis=0)
    std = np.median(np.array([s.lab_std for s in stats], dtype=np.float64), axis=0)
    return ToneStats(
        lab_mean=tuple(float(v) for v in mean),  # type: ignore[arg-type]
        lab_std=tuple(float(v) for v in std),  # type: ignore[arg-type]
        luma_mean=float(np.median([s.luma_mean for s in stats])),
        luma_std=float(np.median([s.luma_std for s in stats])),
    )


def is_tone_close(a: ToneStats, b: ToneStats) -> bool:
    """True when patch means (Lab distance) and spreads are already within tolerance."""
    de = float(np.linalg.norm(np.array(a.lab_mean) - np.array(b.lab_mean)))
    if de >= CLOSE_DELTA_E:
        return False
    for sa, sb in zip(a.lab_std, b.lab_std, strict=True):
        if abs(sa - sb) > CLOSE_STD_RATIO * max(sb, 1.0):
            return False
    return True


def _scale(src_std: float, tgt_std: float) -> float:
    return float(np.clip(tgt_std / max(src_std, _STD_EPS), SCALE_MIN, SCALE_MAX))


def tone_match_image(
    img: Image.Image,
    src: ToneStats,
    tgt: ToneStats,
    *,
    strength: float = DEFAULT_STRENGTH,
    bw_manga: bool = False,
) -> Image.Image:
    """Return a graded copy of ``img`` (same size and mode) moving ``src`` patch tones toward ``tgt``.

    ``strength`` (0..1) blends graded and original pixels; 0 returns an identical copy. The
    transfer is estimated on the character patch (``src``/``tgt``) but applied to every pixel.
    ``bw_manga`` (or an ``L``/``LA`` image) performs a luma-only transfer that keeps grayscale.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return img.copy()

    mode = img.mode
    alpha: Image.Image | None = None
    if mode == "RGBA":
        alpha = img.getchannel("A")
        base = img.convert("RGB")
        out_mode = "RGBA"
    elif mode == "LA":
        alpha = img.getchannel("A")
        base = img.convert("L")
        out_mode = "LA"
    elif mode in ("RGB", "L"):
        base = img
        out_mode = mode
    else:
        base = img.convert("RGB")
        out_mode = "RGB"

    arr = np.asarray(base, dtype=np.float32)
    gray_only = bw_manga or base.mode == "L"

    if gray_only:
        y = arr if arr.ndim == 2 else _luma(arr)
        scale = _scale(src.luma_std, tgt.luma_std)
        y2 = (y - src.luma_mean) * scale + tgt.luma_mean
        delta = strength * (y2 - y)
        out = arr + (delta if arr.ndim == 2 else delta[..., None])
    else:
        lab = srgb_to_lab(arr)
        mu_s = np.array(src.lab_mean, dtype=np.float32)
        mu_t = np.array(tgt.lab_mean, dtype=np.float32)
        scale = np.array(
            [_scale(s, t) for s, t in zip(src.lab_std, tgt.lab_std, strict=True)], dtype=np.float32
        )
        graded = (lab - mu_s) * scale + mu_t
        graded[..., 0] = np.clip(graded[..., 0], 0.0, 100.0)
        out = arr + strength * (lab_to_srgb(graded) - arr)

    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    result = Image.fromarray(out_u8)
    if alpha is not None:
        result = result.convert(out_mode)
        result.putalpha(alpha)
    elif result.mode != out_mode:
        result = result.convert(out_mode)
    return result
