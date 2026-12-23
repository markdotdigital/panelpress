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
    "cyberpunk_2d_comic": {
        "id": "cyberpunk_2d_comic",
        "label": "Cyberpunk 2D Comic",
        "description": "Hand-inked 2D sci-fi comic art with sharp cel shadows, crisp linework, and neon cyan/amber color blocks.",
        "keywords": [
            "cyberpunk comic",
            "2d cyberpunk",
            "inked cyberpunk",
            "cel shaded sci-fi",
            "neon comic",
        ],
        "dialogue_font": "comic_relief",
        "sfx_font": "bangers",
        "title_font": "acme",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#06B6D4",
            "header_bg_color": "#0F172A",
            "border_color": "#0F172A",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 4,
            "border_style": "clean_ink",
        },
        "cover_accent_color": "#06B6D4",
        "visual_dna": "bold 2D hand-inked graphic novel comic illustration, thick crisp black ink outlines, sharp cel shading, vivid flat cyan and amber color blocks, halftone grain, NOT photorealistic",
    },
    "modern_anime": {
        "id": "modern_anime",
        "label": "Modern Theatrical Anime",
        "description": "Crisp theatrical cel-shaded anime frames with expressive acting and atmospheric painted backgrounds.",
        "keywords": [
            "modern anime",
            "theatrical anime",
            "cel shaded anime",
            "anime film",
            "sakuga",
        ],
        "dialogue_font": "comic_neue",
        "sfx_font": "luckiest_guy",
        "title_font": "bangers",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#60A5FA",
            "header_bg_color": "#111827",
            "border_color": "#111827",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 3,
            "border_style": "clean_ink",
        },
        "cover_accent_color": "#60A5FA",
        "visual_dna": "modern theatrical anime illustration, crisp clean lineart, expressive eye and mouth acting, rich painted atmospheric background lighting, subtle cel-shaded highlights, NOT photorealistic",
    },
    "indie_widescreen_scifi": {
        "id": "indie_widescreen_scifi",
        "label": "Indie Widescreen Sci-Fi",
        "description": "Expressive organic ink linework, warm-vs-cool painted color washes, and generous widescreen breathing room.",
        "keywords": [
            "widescreen scifi",
            "space opera",
            "literary sci-fi",
            "indie sci-fi",
            "orbital drama",
        ],
        "dialogue_font": "dekko",
        "sfx_font": "acme",
        "title_font": "patrick_hand_sc",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#F59E0B",
            "header_bg_color": "#171C28",
            "border_color": "#1E2433",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 3,
            "border_style": "rounded_thin",
        },
        "cover_accent_color": "#F59E0B",
        "visual_dna": "creator-owned widescreen graphic novel illustration, confident organic brush-pen linework, expressive naturalistic faces, single-hue atmospheric scene washes with warm-cool temperature contrast, clean negative space, NOT photorealistic",
    },
    "graphic_noir_chiaroscuro": {
        "id": "graphic_noir_chiaroscuro",
        "label": "Graphic Noir Chiaroscuro",
        "description": "Stark deep-black shadow spotting, razor silhouettes, and a single surgical spot-color accent.",
        "keywords": [
            "chiaroscuro",
            "hardboiled",
            "spot color",
            "shadow noir",
            "crime noir",
        ],
        "dialogue_font": "walter_turncoat",
        "sfx_font": "acme",
        "title_font": "bangers",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#EF4444",
            "header_bg_color": "#0A0A0A",
            "border_color": "#0A0A0A",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 5,
            "border_style": "noir_heavy",
        },
        "cover_accent_color": "#EF4444",
        "visual_dna": "high-contrast graphic noir illustration, 50 percent deep solid ink shadows, dramatic rim-lit silhouettes, stark off-white paper highlights, single crimson or amber spot-color accent, gritty dry-brush texture",
    },
    "kinetic_ink_action": {
        "id": "kinetic_ink_action",
        "label": "Kinetic Ink Action",
        "description": "Aggressive diagonal framing, jagged brush-ink energy, and high-saturation pop color blocks.",
        "keywords": [
            "kinetic",
            "punk action",
            "brawl",
            "skate",
            "street action",
            "heist action",
        ],
        "dialogue_font": "comic_neue",
        "sfx_font": "luckiest_guy",
        "title_font": "bangers",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#F97316",
            "header_bg_color": "#111014",
            "border_color": "#111014",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 4,
            "border_style": "clean_ink",
        },
        "cover_accent_color": "#F97316",
        "visual_dna": "kinetic modern indie action comic art, razor-sharp variable-weight black brush ink, tilted Dutch angles, bold saturated duotone color blocks, halftone speed texture, expressive exaggerated poses, NOT photorealistic",
    },
    "watercolor_fable": {
        "id": "watercolor_fable",
        "label": "Watercolor Fable",
        "description": "Hand-painted wet-on-wet watercolor blooms, delicate dip-pen lines, and airy storybook negative space.",
        "keywords": [
            "watercolor",
            "fable",
            "folklore",
            "mythic",
            "painted indie",
            "lyrical",
        ],
        "dialogue_font": "patrick_hand",
        "sfx_font": "mouse_memoirs",
        "title_font": "mystery_quest",
        "render_mode": "color",
        "reading_direction": "ltr",
        "page_chrome": {
            "header_accent_color": "#14B8A6",
            "header_bg_color": "#1B2428",
            "border_color": "#2C3B40",
            "gutter_color": _DEFAULT_GUTTER,
            "border_width": 2,
            "border_style": "storybook_frame",
        },
        "cover_accent_color": "#14B8A6",
        "visual_dna": "hand-painted watercolor graphic novel illustration on textured cold-press paper, soft pigment blooms, delicate sepia ink contours, luminous airy negative space, muted teal and ochre earth palette",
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
    "cyberpunk_neon": "cyberpunk_2d_comic",
    "cyberpunk_2d": "cyberpunk_2d_comic",
    "cyberpunk_comic": "cyberpunk_2d_comic",
    "neon_comic": "cyberpunk_2d_comic",
    "photoreal_cyberpunk": "cyberpunk_hyperreal",
    "hyperreal": "cyberpunk_hyperreal",
    "anime": "modern_anime",
    "modern_anime": "modern_anime",
    "widescreen_scifi": "indie_widescreen_scifi",
    "space_opera": "indie_widescreen_scifi",
    "graphic_noir": "graphic_noir_chiaroscuro",
    "chiaroscuro": "graphic_noir_chiaroscuro",
    "kinetic_action": "kinetic_ink_action",
    "watercolor": "watercolor_fable",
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
