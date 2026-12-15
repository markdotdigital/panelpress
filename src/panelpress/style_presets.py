"""Genre-matched typography, page chrome, and visual DNA presets."""

from __future__ import annotations

import copy
import re
from typing import Any

from panelpress.compositor.fonts import FONT_CATALOG_BY_ID
from panelpress.templates_meta import GUTTER_COLOR

_DEFAULT_GUTTER = GUTTER_COLOR.upper()  # "#F4F5F8"

GENRE_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "color_shonen": {
        "id": "color_shonen",
        "label": "Color Shonen Action",
        "description": "High-energy bold comic dialogue, punchy display headers, and crisp ink borders.",
        "keywords": [
            "shonen",
            "action",
            "battle",
            "adventure",
            "hero",
            "tournament",
            "superhero",
            "mecha",
            "shounen",
        ],
        "dialogue_font": "comic_neue",
        "sfx_font": "luckiest_guy",
        "title_font": "bangers",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#E5484D",
            "header_bg_color": "#10131A",
            "border_color": "#10131A",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 4,
            "border_style": "clean_ink",
        },
        "cover_accent_color": "#E5484D",
        "visual_dna": "vibrant modern anime-inspired graphic novel, crisp ink linework, dynamic cel shading",
    },
    "bw_noir_manga": {
        "id": "bw_noir_manga",
        "label": "B&W Noir Manga",
        "description": "Monochrome screentone ink aesthetic with heavy noir framing and RTL reading flow.",
        "keywords": [
            "noir",
            "manga",
            "monochrome",
            "bw_manga",
            "detective",
            "seinen",
            "screentone",
            "black and white",
            "shadow",
        ],
        "dialogue_font": "walter_turncoat",
        "sfx_font": "acme",
        "title_font": "patrick_hand_sc",
        "render_mode": "bw_manga",
        "reading_direction": "rtl",
        "page_chrome": {
            "header_accent_color": "#B8B8B8",
            "header_bg_color": "#141414",
            "border_color": "#141414",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 5,
            "border_style": "noir_heavy",
        },
        "cover_accent_color": "#B8B8B8",
        "visual_dna": "monochrome black and white manga ink, high-contrast noir shadows, halftone screentone",
    },
    "cyberpunk_hyperreal": {
        "id": "cyberpunk_hyperreal",
        "label": "Cyberpunk Hyperreal",
        "description": "Neon-cyan tech accents, sleek angular chrome, and high-contrast sci-fi lettering.",
        "keywords": [
            "cyberpunk",
            "neon",
            "sci-fi",
            "scifi",
            "futuristic",
            "android",
            "hacker",
            "dystopian",
            "hyperreal",
            "orbital",
        ],
        "dialogue_font": "comic_relief",
        "sfx_font": "bangers",
        "title_font": "acme",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#00D2D3",
            "header_bg_color": "#0D111A",
            "border_color": "#192A3E",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 3,
            "border_style": "neon_tech",
        },
        "cover_accent_color": "#00D2D3",
        "visual_dna": "hyperreal neo-noir cyberpunk lighting, wet asphalt reflections, electric cyan and magenta",
    },
    "vice_sunset_gta": {
        "id": "vice_sunset_gta",
        "label": "Vice Sunset Pulp",
        "description": "Sun-drenched retro-crime editorial chrome with warm coral-pink headers and sleek borders.",
        "keywords": [
            "vice",
            "sunset",
            "gta",
            "miami",
            "crime",
            "heist",
            "retro",
            "80s",
            "synthwave",
            "pulp",
        ],
        "dialogue_font": "mclaren",
        "sfx_font": "luckiest_guy",
        "title_font": "bangers",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#FF6B81",
            "header_bg_color": "#1B1228",
            "border_color": "#2C163B",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 4,
            "border_style": "sleek_editorial",
        },
        "cover_accent_color": "#FF6B81",
        "visual_dna": "stylized retro coastal crime illustration, golden hour palm shadows, bold sunset palette",
    },
    "horror_occult": {
        "id": "horror_occult",
        "label": "Horror & Occult",
        "description": "Jagged Creepster display type, blood-crimson headers, and heavy rough-ink panel borders.",
        "keywords": [
            "horror",
            "occult",
            "ghost",
            "haunted",
            "demon",
            "vampire",
            "curse",
            "eldritch",
            "thriller",
            "gothic",
        ],
        "dialogue_font": "patrick_hand",
        "sfx_font": "creepster",
        "title_font": "creepster",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#C0392B",
            "header_bg_color": "#140D10",
            "border_color": "#221015",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 6,
            "border_style": "rough_heavy",
        },
        "cover_accent_color": "#C0392B",
        "visual_dna": "moody gothic horror graphic novel, chiaroscuro candlelight, eerie fog and deep crimson",
    },
    "whimsical_fantasy": {
        "id": "whimsical_fantasy",
        "label": "Whimsical Fantasy",
        "description": "Storybook Mystery Quest titles, golden amber accents, and ornate double-line frames.",
        "keywords": [
            "fantasy",
            "whimsical",
            "fairy",
            "magic",
            "wizard",
            "storybook",
            "enchanted",
            "dragon",
            "fable",
            "quest",
        ],
        "dialogue_font": "bubblegum_sans",
        "sfx_font": "mouse_memoirs",
        "title_font": "mystery_quest",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#F59E0B",
            "header_bg_color": "#1C1A2E",
            "border_color": "#2B2645",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 4,
            "border_style": "storybook_frame",
        },
        "cover_accent_color": "#F59E0B",
        "visual_dna": "lush painterly storybook fantasy illustration, warm golden lantern glow, whimsical detail",
    },
    "slice_of_life_indie": {
        "id": "slice_of_life_indie",
        "label": "Slice of Life Indie",
        "description": "Warm hand-lettered Dekko dialogue, slate-blue accents, and delicate thin-line panel frames.",
        "keywords": [
            "slice of life",
            "slice_of_life",
            "indie",
            "romance",
            "cafe",
            "school",
            "cozy",
            "drama",
            "coming of age",
            "everyday",
        ],
        "dialogue_font": "dekko",
        "sfx_font": "patrick_hand_sc",
        "title_font": "patrick_hand_sc",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#3B82F6",
            "header_bg_color": "#1E293B",
            "border_color": "#334155",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 2,
            "border_style": "rounded_thin",
        },
        "cover_accent_color": "#3B82F6",
        "visual_dna": "warm sunlit indie graphic novel watercolor and ink, expressive gentle palette",
    },
}

_PRESET_ALIASES: dict[str, str] = {
    "shonen": "color_shonen",
    "action": "color_shonen",
    "superhero": "color_shonen",
    "noir": "bw_noir_manga",
    "manga": "bw_noir_manga",
    "bw_manga": "bw_noir_manga",
    "bw_noir": "bw_noir_manga",
    "cyberpunk": "cyberpunk_hyperreal",
    "scifi": "cyberpunk_hyperreal",
    "sci_fi": "cyberpunk_hyperreal",
    "vice": "vice_sunset_gta",
    "gta": "vice_sunset_gta",
    "vice_sunset": "vice_sunset_gta",
    "crime": "vice_sunset_gta",
    "horror": "horror_occult",
    "occult": "horror_occult",
    "gothic": "horror_occult",
    "fantasy": "whimsical_fantasy",
    "whimsical": "whimsical_fantasy",
    "storybook": "whimsical_fantasy",
    "slice_of_life": "slice_of_life_indie",
    "indie": "slice_of_life_indie",
    "cozy": "slice_of_life_indie",
    "romance": "slice_of_life_indie",
}

for _preset in GENRE_STYLE_PRESETS.values():
    for _role_key in ("dialogue_font", "sfx_font", "title_font"):
        _fid = _preset[_role_key]
        if _fid not in FONT_CATALOG_BY_ID:
            raise RuntimeError(f"Style preset {_preset['id']!r} references unknown font {_fid!r}")


def resolve_style_preset(preset_id_or_genre: str | None) -> dict[str, Any] | None:
    """Resolve a preset ID or genre alias to a deep copy of the style preset dict."""
    if not preset_id_or_genre or not isinstance(preset_id_or_genre, str):
        return None
    cleaned = re.sub(r"[\s\-]+", "_", preset_id_or_genre.strip().lower())
    if not cleaned:
        return None
    if cleaned in GENRE_STYLE_PRESETS:
        return copy.deepcopy(GENRE_STYLE_PRESETS[cleaned])
    if cleaned in _PRESET_ALIASES:
        return copy.deepcopy(GENRE_STYLE_PRESETS[_PRESET_ALIASES[cleaned]])
    lowered = preset_id_or_genre.strip().lower()
    for preset in GENRE_STYLE_PRESETS.values():
        if any(kw in lowered for kw in preset["keywords"]):
            return copy.deepcopy(preset)
    return None


def infer_style_preset_from_text(
    text: str,
    render_mode: str | None = None,
) -> dict[str, Any]:
    """Deterministically infer the best-matching style preset from synopsis/title/prompt text."""
    lowered = str(text or "").strip().lower()
    best_id: str | None = None
    best_score = 0

    for preset_id, preset in GENRE_STYLE_PRESETS.items():
        score = 0
        for kw in preset["keywords"]:
            if re.search(rf"\b{re.escape(kw)}\b", lowered):
                score += 2 if " " in kw else 1
        if render_mode == "bw_manga" and preset_id == "bw_noir_manga":
            score += 3
        if score > best_score:
            best_score = score
            best_id = preset_id

    if best_id is None:
        best_id = "bw_noir_manga" if render_mode == "bw_manga" else "color_shonen"
    return copy.deepcopy(GENRE_STYLE_PRESETS[best_id])


def list_style_presets() -> list[dict[str, Any]]:
    """Return all registered genre style presets in display order."""
    return [copy.deepcopy(preset) for preset in GENRE_STYLE_PRESETS.values()]
