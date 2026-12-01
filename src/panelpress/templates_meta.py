"""Canonical Koma-Wari B5 page template metadata and template alias resolution."""

from __future__ import annotations

import re
from typing import Any

PAGE_W = 1280
PAGE_H = 1816
GUTTER_COLOR = "#f4f5f8"
INK_BORDER_COLOR = "#10131a"
HEADER_BG_COLOR = "#10131a"


KOMA_TEMPLATES: dict[str, dict[str, Any]] = {
    "establishing_5panel": {
        "description": "Upper-left interior anchor + 2 stacked right aspect-to-aspect panels + slanted gutter + lower split.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_left_anchor",
                "bbox": (32, 68, 760, 896),
                "polygon": [(32, 68), (760, 68), (760, 870), (32, 896)],
                "is_inset": False,
                "native_size": (768, 896),
            },
            {
                "slot_id": "s2",
                "role": "top_right_upper_aspect",
                "bbox": (780, 68, 1248, 456),
                "polygon": [(780, 68), (1248, 68), (1248, 444), (780, 456)],
                "is_inset": False,
                "native_size": (896, 768),
            },
            {
                "slot_id": "s3",
                "role": "top_right_lower_aspect",
                "bbox": (780, 462, 1248, 868),
                "polygon": [(780, 474), (1248, 462), (1248, 850), (780, 868)],
                "is_inset": False,
                "native_size": (896, 768),
            },
            {
                "slot_id": "s4",
                "role": "bottom_left_tall",
                "bbox": (32, 892, 640, 1784),
                "polygon": [(32, 916), (640, 892), (640, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (768, 1152),
            },
            {
                "slot_id": "s5",
                "role": "bottom_right_closeup",
                "bbox": (660, 868, 1248, 1784),
                "polygon": [(660, 890), (1248, 868), (1248, 1784), (660, 1784)],
                "is_inset": False,
                "native_size": (768, 1152),
            },
        ],
    },
    "turning_point_4panel": {
        "description": "Top moment-to-moment pair + dominant bottom anchor + floating bottom-right inset.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s4"],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_left_moment",
                "bbox": (32, 68, 628, 660),
                "polygon": [(32, 68), (628, 68), (604, 642), (32, 660)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s2",
                "role": "top_right_moment",
                "bbox": (624, 68, 1248, 640),
                "polygon": [(648, 68), (1248, 68), (1248, 618), (624, 640)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s3",
                "role": "bottom_dominant_anchor",
                "bbox": (32, 638, 1248, 1784),
                "polygon": [(32, 680), (1248, 638), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1024, 960),
            },
            {
                "slot_id": "s4",
                "role": "floating_bottom_right_inset",
                "bbox": (816, 1264, 1224, 1752),
                "polygon": [(816, 1264), (1224, 1264), (1224, 1752), (816, 1752)],
                "is_inset": True,
                "native_size": (768, 896),
            },
        ],
    },
    "escalation_hero_insets": {
        "description": "Wide top predicament anchor + slanted gutter + bottom-left hero + 2 stacked right insets.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s3", "s4"],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_wide_anchor",
                "bbox": (32, 68, 1248, 820),
                "polygon": [(32, 68), (1248, 68), (1248, 780), (32, 820)],
                "is_inset": False,
                "native_size": (1024, 640),
            },
            {
                "slot_id": "s2",
                "role": "bottom_left_hero",
                "bbox": (32, 808, 824, 1784),
                "polygon": [(32, 840), (824, 808), (824, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s3",
                "role": "mid_right_eye_inset",
                "bbox": (776, 736, 1232, 1240),
                "polygon": [(776, 736), (1232, 736), (1232, 1240), (776, 1240)],
                "is_inset": True,
                "native_size": (768, 832),
            },
            {
                "slot_id": "s4",
                "role": "bottom_right_somatic_inset",
                "bbox": (776, 1268, 1232, 1768),
                "polygon": [(776, 1268), (1232, 1268), (1232, 1768), (776, 1768)],
                "is_inset": True,
                "native_size": (768, 832),
            },
        ],
    },
    "climax_resolution_spread": {
        "description": "Massive top climax anchor + floating top-left inset + bottom 2-panel scene-to-scene resolution.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s2"],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_climax_anchor",
                "bbox": (32, 68, 1248, 1088),
                "polygon": [(32, 68), (1248, 68), (1248, 1060), (32, 1088)],
                "is_inset": False,
                "native_size": (1024, 832),
            },
            {
                "slot_id": "s2",
                "role": "floating_top_left_inset",
                "bbox": (56, 624, 476, 1052),
                "polygon": [(56, 624), (476, 624), (476, 1052), (56, 1052)],
                "is_inset": True,
                "native_size": (768, 768),
            },
            {
                "slot_id": "s3",
                "role": "bottom_left_scene_transition",
                "bbox": (32, 1088, 520, 1784),
                "polygon": [(32, 1110), (520, 1094), (520, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (768, 1088),
            },
            {
                "slot_id": "s4",
                "role": "bottom_right_resolution",
                "bbox": (540, 1072, 1248, 1784),
                "polygon": [(540, 1092), (1248, 1072), (1248, 1784), (540, 1784)],
                "is_inset": False,
                "native_size": (896, 896),
            },
        ],
    },
    "chapter_cover_splash": {
        "description": "Chapter opener: Tall vertical left hero splash + 2 stacked right establishing/catalyst panels + wide bottom confrontation strip.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "left_vertical_splash",
                "bbox": (32, 68, 760, 1280),
                "polygon": [(32, 68), (760, 68), (760, 1256), (32, 1280)],
                "is_inset": False,
                "native_size": (768, 1216),
            },
            {
                "slot_id": "s2",
                "role": "top_right_establishing",
                "bbox": (780, 68, 1248, 656),
                "polygon": [(780, 68), (1248, 68), (1248, 642), (780, 656)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s3",
                "role": "mid_right_catalyst",
                "bbox": (780, 660, 1248, 1252),
                "polygon": [(780, 674), (1248, 660), (1248, 1236), (780, 1252)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s4",
                "role": "bottom_wide_confrontation",
                "bbox": (32, 1256, 1248, 1784),
                "polygon": [(32, 1298), (1248, 1256), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
        ],
    },
    "dialogue_duel_5panel": {
        "description": "Interrogation duel page: Top wide tension strip + slanted mid left/right speaker duel + bottom dominant reaction + floating eye-glint inset.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s5"],
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_wide_tension",
                "bbox": (32, 68, 1248, 580),
                "polygon": [(32, 68), (1248, 68), (1248, 556), (32, 580)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
            {
                "slot_id": "s2",
                "role": "mid_left_speaker",
                "bbox": (32, 576, 628, 1184),
                "polygon": [(32, 598), (628, 586), (608, 1172), (32, 1184)],
                "is_inset": False,
                "native_size": (832, 832),
            },
            {
                "slot_id": "s3",
                "role": "mid_right_counter",
                "bbox": (624, 566, 1248, 1168),
                "polygon": [(646, 584), (1248, 574), (1248, 1156), (626, 1168)],
                "is_inset": False,
                "native_size": (832, 832),
            },
            {
                "slot_id": "s4",
                "role": "bottom_dominant_reaction",
                "bbox": (32, 1174, 1248, 1784),
                "polygon": [(32, 1202), (1248, 1174), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1152, 576),
            },
            {
                "slot_id": "s5",
                "role": "floating_eye_glint_inset",
                "bbox": (836, 1310, 1220, 1756),
                "polygon": [(836, 1310), (1220, 1310), (1220, 1756), (836, 1756)],
                "is_inset": True,
                "native_size": (768, 896),
            },
        ],
    },
    "domino_contagion_insets": {
        "description": "Cascade reaction page: Top pair + massive bottom hero anchor flanked by twin left/right floating eye insets.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s4", "s5"],
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_left_accomplice",
                "bbox": (32, 68, 620, 668),
                "polygon": [(32, 68), (620, 68), (600, 650), (32, 668)],
                "is_inset": False,
                "native_size": (832, 832),
            },
            {
                "slot_id": "s2",
                "role": "top_right_target",
                "bbox": (616, 68, 1248, 648),
                "polygon": [(638, 68), (1248, 68), (1248, 628), (618, 648)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s3",
                "role": "bottom_hero_anchor",
                "bbox": (32, 646, 1248, 1784),
                "polygon": [(32, 686), (1248, 646), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1024, 960),
            },
            {
                "slot_id": "s4",
                "role": "floating_left_eye_inset",
                "bbox": (56, 1280, 444, 1752),
                "polygon": [(56, 1280), (444, 1280), (444, 1752), (56, 1752)],
                "is_inset": True,
                "native_size": (768, 896),
            },
            {
                "slot_id": "s5",
                "role": "floating_right_eye_inset",
                "bbox": (836, 1280, 1224, 1752),
                "polygon": [(836, 1280), (1224, 1280), (1224, 1752), (836, 1752)],
                "is_inset": True,
                "native_size": (768, 896),
            },
        ],
    },
    "harem_ensemble_spread": {
        "description": "Ensemble convergence page: Wide top panoramic anchor + 4 vertical portrait columns along the bottom.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_panoramic_anchor",
                "bbox": (32, 68, 1248, 920),
                "polygon": [(32, 68), (1248, 68), (1248, 896), (32, 920)],
                "is_inset": False,
                "native_size": (1024, 704),
            },
            {
                "slot_id": "s2",
                "role": "bottom_col_1",
                "bbox": (32, 932, 322, 1784),
                "polygon": [(32, 938), (322, 932), (322, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (640, 1152),
            },
            {
                "slot_id": "s3",
                "role": "bottom_col_2",
                "bbox": (340, 924, 630, 1784),
                "polygon": [(340, 930), (630, 924), (630, 1784), (340, 1784)],
                "is_inset": False,
                "native_size": (640, 1152),
            },
            {
                "slot_id": "s4",
                "role": "bottom_col_3",
                "bbox": (648, 916, 938, 1784),
                "polygon": [(648, 922), (938, 916), (938, 1784), (648, 1784)],
                "is_inset": False,
                "native_size": (640, 1152),
            },
            {
                "slot_id": "s5",
                "role": "bottom_col_4",
                "bbox": (956, 908, 1248, 1784),
                "polygon": [(956, 914), (1248, 908), (1248, 1784), (956, 1784)],
                "is_inset": False,
                "native_size": (640, 1152),
            },
        ],
    },
    "front_cover_hero": {
        "description": "Tankobon Front Cover: Full-frame portrait hero key art + optional floating corner teaser inset + publication masthead, subtitle, issue badge, tagline, and credits.",
        "is_cover": True,
        "cover_role": "front",
        "inset_slots": ["s2"],
        "slot_count": 2,
        "slot_ids": ["s1", "s2"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "cover_hero_splash",
                "bbox": (24, 24, 1256, 1792),
                "polygon": [(24, 24), (1256, 24), (1256, 1792), (24, 1792)],
                "is_inset": False,
                "native_size": (896, 1280),
            },
            {
                "slot_id": "s2",
                "role": "cover_teaser_inset",
                "bbox": (868, 1236, 1220, 1668),
                "polygon": [(868, 1236), (1220, 1236), (1220, 1668), (868, 1668)],
                "is_inset": True,
                "native_size": (768, 896),
            },
        ],
    },
    "back_cover_dossier": {
        "description": "Tankobon Back Cover & Dossier: Atmospheric feature art + floating portrait specimen inset + editorial synopsis blurb box, dossier table, and colophon/barcode footer.",
        "is_cover": True,
        "cover_role": "back",
        "inset_slots": ["s2"],
        "slot_count": 2,
        "slot_ids": ["s1", "s2"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "back_cover_feature_art",
                "bbox": (32, 84, 1248, 1020),
                "polygon": [(32, 84), (1248, 84), (1248, 988), (32, 1020)],
                "is_inset": False,
                "native_size": (1024, 768),
            },
            {
                "slot_id": "s2",
                "role": "dossier_portrait_inset",
                "bbox": (828, 760, 1224, 1272),
                "polygon": [(828, 760), (1224, 760), (1224, 1272), (828, 1272)],
                "is_inset": True,
                "native_size": (768, 960),
            },
        ],
    },
}

KOMA_TEMPLATE_META = KOMA_TEMPLATES

TEMPLATE_ALIASES: dict[str, str] = {
    "front_cover": "front_cover_hero",
    "cover_front": "front_cover_hero",
    "cover": "front_cover_hero",
    "hero_cover": "front_cover_hero",
    "back_cover": "back_cover_dossier",
    "cover_back": "back_cover_dossier",
    "dossier": "back_cover_dossier",
    "dossier_back": "back_cover_dossier",
    "action_diagonal_slash": "turning_point_4panel",
    "action_diagonal_4panel": "turning_point_4panel",
    "showcase_4panel_grid": "turning_point_4panel",
    "turning_point": "turning_point_4panel",
    "establishing": "establishing_5panel",
    "dynamic_5panel_action": "establishing_5panel",
    "action_cascade_5panel": "establishing_5panel",
    "dense_5panel_columns": "establishing_5panel",
    "action_5panel": "establishing_5panel",
    "escalation": "escalation_hero_insets",
    "portrait_3tier_4panel": "escalation_hero_insets",
    "dialogue": "dialogue_duel_5panel",
    "dialogue_4panel": "dialogue_duel_5panel",
    "climax": "climax_resolution_spread",
    "climax_hero_3panel": "climax_resolution_spread",
    "chapter_splash": "chapter_cover_splash",
    "ensemble": "harem_ensemble_spread",
    "domino": "domino_contagion_insets",
    "tension_5panel_wave": "domino_contagion_insets",
}


def resolve_template_name(
    raw_name: str | None,
    fallback: str = "escalation_hero_insets",
) -> str:
    """Resolve a canonical template ID or alias, returning `fallback` if unknown."""
    if not raw_name or not isinstance(raw_name, str):
        return fallback
    cleaned = re.sub(r"[\s\-]+", "_", raw_name.strip().lower())
    if cleaned in KOMA_TEMPLATES:
        return cleaned
    if cleaned in TEMPLATE_ALIASES:
        return TEMPLATE_ALIASES[cleaned]
    for k in KOMA_TEMPLATES:
        if len(cleaned) >= 5 and (cleaned in k or k in cleaned):
            return k
    return fallback


def resolve_template_id(raw_name: str | None) -> str:
    """Strict template resolver that raises ValueError on unknown template IDs."""
    if not raw_name or not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("Template ID cannot be empty")
    cleaned = re.sub(r"[\s\-]+", "_", raw_name.strip().lower())
    if cleaned in KOMA_TEMPLATES:
        return cleaned
    if cleaned in TEMPLATE_ALIASES:
        return TEMPLATE_ALIASES[cleaned]
    for k in KOMA_TEMPLATES:
        if len(cleaned) >= 5 and (cleaned in k or k in cleaned):
            return k
    raise ValueError(f"Unknown koma_wari template: {raw_name}")


STORY_TEMPLATE_GUIDE: dict[str, str] = {
    "establishing_5panel": "opening, world/setting intro, village/home departure, quiet atmospheric pacing (5 panels)",
    "chapter_cover_splash": "bold chapter opener, hero entrance + 2 beats + wide confrontation strip (4 panels)",
    "dialogue_duel_5panel": "conversation, woods/first encounter, persuasion, interrogation duel + reaction (5 panels)",
    "turning_point_4panel": "plot twist, deception, trick/choice pivot + floating reaction inset (4 panels)",
    "escalation_hero_insets": "rising dread, suspense, eerie cottage/uncanny clues, trap closing in (4 panels)",
    "domino_contagion_insets": "chain reaction, simultaneous shock, twin reaction eye insets (5 panels)",
    "harem_ensemble_spread": "ensemble lineup or multi-character convergence (5 panels)",
    "climax_resolution_spread": "major showdown/climax top splash + 2-panel aftermath/resolution (4 panels)",
    "front_cover_hero": "Tankobon front cover only (2 panels, cover)",
    "back_cover_dossier": "Tankobon back cover & synopsis dossier only (2 panels, cover)",
}

_INTERIOR_ROTATION_4 = (
    "turning_point_4panel",
    "escalation_hero_insets",
    "chapter_cover_splash",
    "climax_resolution_spread",
)
_INTERIOR_ROTATION_5 = (
    "establishing_5panel",
    "dialogue_duel_5panel",
    "domino_contagion_insets",
    "harem_ensemble_spread",
)


def format_template_catalog_for_prompt() -> str:
    """Format a compact Koma-Wari template catalog for the Showrunner system prompt."""
    lines = []
    for tpl_id, meta in KOMA_TEMPLATES.items():
        guide = STORY_TEMPLATE_GUIDE.get(tpl_id) or meta["description"]
        lines.append(f"- {tpl_id} ({int(meta['slot_count'])} slots): {guide}")
    return "\n".join(lines)


def recommend_template_for_beat(
    *,
    scene_header: str = "",
    page_index: int = 0,
    total_pages: int = 1,
    panel_count: int | None = None,
    prev_template: str | None = None,
) -> str:
    """Choose an appropriate Koma-Wari template from a page's scene beat and arc position."""
    text = (scene_header or "").strip().lower()

    if any(tok in text for tok in ("front cover", "front_cover", "cover hero")) and panel_count in (None, 2):
        return "front_cover_hero"
    if any(tok in text for tok in ("back cover", "back_cover", "dossier")) and panel_count in (None, 2):
        return "back_cover_dossier"

    candidates: list[str] = []

    if any(
        tok in text
        for tok in (
            "climax",
            "showdown",
            "finale",
            "resolution",
            "aftermath",
            "battle",
            "big teeth",
            "eat you",
            "rescue",
        )
    ):
        candidates.extend(["climax_resolution_spread", "escalation_hero_insets", "domino_contagion_insets"])
    if any(
        tok in text
        for tok in (
            "duel",
            "interrogat",
            "conver",
            "dialogue",
            "meet",
            "encounter",
            "woods",
            "forest path",
            "talk",
            "parley",
            "question",
        )
    ):
        candidates.extend(["dialogue_duel_5panel", "turning_point_4panel", "escalation_hero_insets"])
    if any(tok in text for tok in ("ensemble", "group", "lineup", "squad", "all together")):
        candidates.extend(["harem_ensemble_spread", "establishing_5panel"])
    if any(tok in text for tok in ("domino", "cascade", "panic", "chaos", "shock", "contagion")):
        candidates.extend(["domino_contagion_insets", "escalation_hero_insets"])
    if any(
        tok in text
        for tok in (
            "trick",
            "decept",
            "trap",
            "betray",
            "decision",
            "turning point",
            "detour",
            "flower",
            "fork",
        )
    ):
        candidates.extend(["turning_point_4panel", "dialogue_duel_5panel", "escalation_hero_insets"])
    if any(
        tok in text
        for tok in (
            "escalat",
            "suspense",
            "dread",
            "knock",
            "arrive",
            "cottage",
            "grandma",
            "ears",
            "eyes",
            "disguise",
        )
    ):
        candidates.extend(["escalation_hero_insets", "turning_point_4panel", "domino_contagion_insets"])
    if any(tok in text for tok in ("chapter", "splash", "prologue", "entrance", "reveal")):
        candidates.extend(["chapter_cover_splash", "establishing_5panel"])
    if any(
        tok in text
        for tok in (
            "establish",
            "depart",
            "morning",
            "village",
            "home",
            "send",
            "opening",
            "basket",
            "begin",
        )
    ):
        candidates.extend(["establishing_5panel", "chapter_cover_splash"])

    # Arc-position defaults when scene header gives few explicit cues
    if not candidates:
        if page_index == 0 and total_pages >= 2:
            candidates.extend(["establishing_5panel", "chapter_cover_splash"])
        elif total_pages >= 3 and page_index == total_pages - 1:
            candidates.extend(["climax_resolution_spread", "escalation_hero_insets"])
        elif page_index == 1 and total_pages >= 3:
            candidates.extend(["dialogue_duel_5panel", "turning_point_4panel"])
        elif total_pages >= 4 and page_index == total_pages - 2:
            candidates.extend(["escalation_hero_insets", "turning_point_4panel"])

    if panel_count == 4:
        candidates.extend(_INTERIOR_ROTATION_4)
        filtered = [c for c in candidates if int(KOMA_TEMPLATES[c]["slot_count"]) == 4]
        candidates = filtered or list(_INTERIOR_ROTATION_4)
    elif panel_count == 5:
        candidates.extend(_INTERIOR_ROTATION_5)
        filtered = [c for c in candidates if int(KOMA_TEMPLATES[c]["slot_count"]) == 5]
        candidates = filtered or list(_INTERIOR_ROTATION_5)
    else:
        candidates.extend(
            [
                "establishing_5panel",
                "dialogue_duel_5panel",
                "turning_point_4panel",
                "escalation_hero_insets",
                "climax_resolution_spread",
                "chapter_cover_splash",
                "domino_contagion_insets",
                "harem_ensemble_spread",
            ]
        )

    deduped = list(dict.fromkeys(candidates))
    for cand in deduped:
        if cand != prev_template:
            return cand
    return deduped[0]


def serialize_koma_templates_metadata() -> dict[str, Any]:
    """Return JSON-serializable template metadata for `/api/health` and UI clients."""
    out: dict[str, Any] = {}
    for tpl_id, meta in KOMA_TEMPLATES.items():
        out[tpl_id] = {
            "description": meta["description"],
            "is_cover": bool(meta.get("is_cover", False)),
            "cover_role": meta.get("cover_role"),
            "slot_count": int(meta["slot_count"]),
            "inset_slots": list(meta.get("inset_slots", [])),
            "slots": [
                {
                    "slot_id": s["slot_id"],
                    "role": s["role"],
                    "bbox": list(s["bbox"]),
                    "polygon": [list(pt) for pt in s["polygon"]],
                    "is_inset": bool(s["is_inset"]),
                    "native_size": list(s["native_size"]),
                }
                for s in meta["slots"]
            ],
        }
    return out
