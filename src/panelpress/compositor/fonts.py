"""Bundled OSS-clean font loading with macOS/Linux system TrueType fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import ImageFont

_PACKAGE_FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
_REPO_FONTS_DIR = Path(__file__).resolve().parents[3] / "fonts"
FONTS_DIR = _PACKAGE_FONTS_DIR if _PACKAGE_FONTS_DIR.is_dir() else _REPO_FONTS_DIR

SYSTEM_FONT_CANDIDATES_BOLD: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

SYSTEM_FONT_CANDIDATES_REGULAR: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _font_candidates(filenames: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for base in (_PACKAGE_FONTS_DIR, _REPO_FONTS_DIR):
        for fname in filenames:
            cand = base / fname
            if cand not in paths:
                paths.append(cand)
    return paths


def _load_first_truetype(
    candidates: Sequence[Path | str],
    size: int,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont | None:
    clamped_size = max(6, int(size))
    for cand in candidates:
        p = Path(cand)
        if not p.is_file():
            continue
        try:
            return ImageFont.truetype(str(p), clamped_size)
        except Exception:
            continue
    return None


def get_comic_font(
    size: int, bold: bool = True
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load Comic Neue (SIL OFL 1.1) dialogue font with OS TrueType fallbacks."""
    primary_names = (
        ("ComicNeue-Bold.ttf", "ComicNeue-Regular.ttf")
        if bold
        else ("ComicNeue-Regular.ttf", "ComicNeue-Bold.ttf")
    )
    sys_cands = (
        SYSTEM_FONT_CANDIDATES_BOLD if bold else SYSTEM_FONT_CANDIDATES_REGULAR
    )
    font = _load_first_truetype(
        [*_font_candidates(primary_names), *sys_cands],
        size,
    )
    return font if font is not None else ImageFont.load_default()


def get_sfx_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load bold comic SFX font (Luckiest Guy Apache-2.0, Bangers SIL OFL fallback)."""
    font = _load_first_truetype(
        _font_candidates(("LuckiestGuy-Regular.ttf", "Bangers-Regular.ttf")),
        size,
    )
    return font if font is not None else get_comic_font(size, bold=True)


def get_title_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load comic display/title font (Bangers SIL OFL, Luckiest Guy fallback)."""
    font = _load_first_truetype(
        _font_candidates(("Bangers-Regular.ttf", "LuckiestGuy-Regular.ttf")),
        size,
    )
    return font if font is not None else get_comic_font(size, bold=True)


def measure_text_width(
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont, text: str
) -> float:
    """Measure rendered single-line width in pixels across Pillow font types."""
    if hasattr(font, "getlength"):
        return float(font.getlength(text))
    if hasattr(font, "getbbox"):
        bbox = font.getbbox(text)
        return float(max(0, bbox[2] - bbox[0]))
    return float(font.getsize(text)[0])  # type: ignore[attr-defined]
