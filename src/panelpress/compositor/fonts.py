"""Bundled OSS-clean font loading with macOS/Linux system TrueType fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import ImageFont

_PACKAGE_FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
_REPO_FONTS_DIR = Path(__file__).resolve().parents[3] / "fonts"
FONTS_DIR = _PACKAGE_FONTS_DIR if _PACKAGE_FONTS_DIR.is_dir() else _REPO_FONTS_DIR

DEFAULT_DIALOGUE_FONT = "comic_neue"
DEFAULT_SFX_FONT = "luckiest_guy"
DEFAULT_TITLE_FONT = "bangers"

FONT_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "comic_neue",
        "name": "Comic Neue",
        "category": "Comic Dialogue",
        "license": "SIL OFL 1.1",
        "regular_file": "ComicNeue-Regular.ttf",
        "bold_file": "ComicNeue-Bold.ttf",
        "recommended_roles": ["dialogue", "caption"],
    },
    {
        "id": "comic_relief",
        "name": "Comic Relief",
        "category": "Comic Book",
        "license": "SIL OFL 1.1",
        "regular_file": "ComicRelief-Regular.ttf",
        "bold_file": "ComicRelief-Bold.ttf",
        "recommended_roles": ["dialogue", "caption"],
    },
    {
        "id": "bangers",
        "name": "Bangers",
        "category": "Comic Display",
        "license": "SIL OFL 1.1",
        "regular_file": "Bangers-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["title", "sfx"],
    },
    {
        "id": "luckiest_guy",
        "name": "Luckiest Guy",
        "category": "Comic SFX",
        "license": "Apache-2.0",
        "regular_file": "LuckiestGuy-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["sfx", "title"],
    },
    {
        "id": "mouse_memoirs",
        "name": "Mouse Memoirs",
        "category": "Comic Book",
        "license": "SIL OFL 1.1",
        "regular_file": "MouseMemoirs-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["title", "sfx", "dialogue"],
    },
    {
        "id": "acme",
        "name": "Acme",
        "category": "Comic Book",
        "license": "SIL OFL 1.1",
        "regular_file": "Acme-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["title", "sfx", "dialogue"],
    },
    {
        "id": "creepster",
        "name": "Creepster",
        "category": "Horror / SFX",
        "license": "SIL OFL 1.1",
        "regular_file": "Creepster-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["sfx", "title"],
    },
    {
        "id": "bubblegum_sans",
        "name": "Bubblegum Sans",
        "category": "1930s / Comic Book",
        "license": "SIL OFL 1.1",
        "regular_file": "BubblegumSans-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["dialogue", "title", "sfx"],
    },
    {
        "id": "mystery_quest",
        "name": "Mystery Quest",
        "category": "1960s / Whimsical",
        "license": "SIL OFL 1.1",
        "regular_file": "MysteryQuest-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["title", "sfx", "dialogue"],
    },
    {
        "id": "walter_turncoat",
        "name": "Walter Turncoat",
        "category": "Hand-Lettered / Noir",
        "license": "Apache-2.0",
        "regular_file": "WalterTurncoat-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["dialogue", "title", "sfx"],
    },
    {
        "id": "mclaren",
        "name": "McLaren",
        "category": "Playful Comic",
        "license": "SIL OFL 1.1",
        "regular_file": "McLaren-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["dialogue", "title"],
    },
    {
        "id": "patrick_hand_sc",
        "name": "Patrick Hand SC",
        "category": "Handwriting Small Caps",
        "license": "SIL OFL 1.1",
        "regular_file": "PatrickHandSC-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["dialogue", "caption", "title"],
    },
    {
        "id": "patrick_hand",
        "name": "Patrick Hand",
        "category": "Handwriting Comic",
        "license": "SIL OFL 1.1",
        "regular_file": "PatrickHand-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["dialogue", "caption"],
    },
    {
        "id": "dekko",
        "name": "Dekko",
        "category": "Comic Handwriting",
        "license": "SIL OFL 1.1",
        "regular_file": "Dekko-Regular.ttf",
        "bold_file": None,
        "recommended_roles": ["dialogue", "caption"],
    },
)

FONT_CATALOG_BY_ID: dict[str, dict[str, Any]] = {
    entry["id"]: entry for entry in FONT_CATALOG
}

_ALLOWED_FONT_FILES: set[str] = {
    fname
    for entry in FONT_CATALOG
    for fname in (entry.get("regular_file"), entry.get("bold_file"))
    if isinstance(fname, str) and fname
}


def normalize_font_id(
    font_id: str | None,
    *,
    default: str = DEFAULT_DIALOGUE_FONT,
    strict: bool = True,
) -> str:
    """Validate or normalize a bundled font catalog ID."""
    if font_id is None:
        return default
    cleaned = str(font_id).strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return default
    if cleaned in FONT_CATALOG_BY_ID:
        return cleaned
    if strict:
        valid = ", ".join(FONT_CATALOG_BY_ID.keys())
        raise ValueError(f"Unknown font_id {font_id!r}. Valid options: {valid}")
    return default


def list_bundled_fonts() -> list[dict[str, Any]]:
    """Return UI/API metadata for all bundled OSS fonts."""
    out: list[dict[str, Any]] = []
    for entry in FONT_CATALOG:
        reg = entry["regular_file"]
        bold = entry.get("bold_file")
        out.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "category": entry["category"],
                "license": entry["license"],
                "recommended_roles": list(entry["recommended_roles"]),
                "regular_file": reg,
                "bold_file": bold,
                "regular_url": f"/api/fonts/{reg}",
                "bold_url": f"/api/fonts/{bold}" if bold else None,
            }
        )
    return out


def resolve_catalog_font_file(filename: str) -> Path | None:
    """Strictly resolve a catalog-whitelisted `.ttf` file from bundled font dirs."""
    clean = Path(filename).name
    if clean != filename or clean not in _ALLOWED_FONT_FILES:
        return None
    for base in (_PACKAGE_FONTS_DIR, _REPO_FONTS_DIR):
        cand = base / clean
        if cand.is_file():
            return cand
    return None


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


def _filenames_for_font_id(
    font_id: str | None,
    *,
    bold: bool,
    fallback: tuple[str, ...],
) -> list[str]:
    if not font_id:
        return list(fallback)
    norm_id = normalize_font_id(font_id, default="", strict=False)
    entry = FONT_CATALOG_BY_ID.get(norm_id)
    if entry is None:
        return list(fallback)
    names: list[str] = []
    reg = entry.get("regular_file")
    bold_f = entry.get("bold_file")
    if bold and bold_f:
        names.append(bold_f)
    if reg:
        names.append(reg)
    if not bold and bold_f:
        names.append(bold_f)
    for fb in fallback:
        if fb not in names:
            names.append(fb)
    return names


def get_comic_font(
    size: int, bold: bool = True, font_id: str | None = None
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load dialogue/caption comic font (defaults to Comic Neue SIL OFL 1.1) with OS fallbacks."""
    default_names = (
        ("ComicNeue-Bold.ttf", "ComicNeue-Regular.ttf")
        if bold
        else ("ComicNeue-Regular.ttf", "ComicNeue-Bold.ttf")
    )
    primary_names = _filenames_for_font_id(font_id, bold=bold, fallback=default_names)
    sys_cands = (
        SYSTEM_FONT_CANDIDATES_BOLD if bold else SYSTEM_FONT_CANDIDATES_REGULAR
    )
    font = _load_first_truetype(
        [*_font_candidates(primary_names), *sys_cands],
        size,
    )
    return font if font is not None else ImageFont.load_default()


def get_sfx_font(
    size: int, font_id: str | None = None
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load bold comic SFX font (defaults to Luckiest Guy Apache-2.0, Bangers SIL OFL fallback)."""
    primary_names = _filenames_for_font_id(
        font_id,
        bold=True,
        fallback=("LuckiestGuy-Regular.ttf", "Bangers-Regular.ttf"),
    )
    font = _load_first_truetype(
        _font_candidates(primary_names),
        size,
    )
    return font if font is not None else get_comic_font(size, bold=True, font_id=font_id)


def get_title_font(
    size: int, font_id: str | None = None
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load comic display/title font (defaults to Bangers SIL OFL, Luckiest Guy fallback)."""
    primary_names = _filenames_for_font_id(
        font_id,
        bold=True,
        fallback=("Bangers-Regular.ttf", "LuckiestGuy-Regular.ttf"),
    )
    font = _load_first_truetype(
        _font_candidates(primary_names),
        size,
    )
    return font if font is not None else get_comic_font(size, bold=True, font_id=font_id)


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
