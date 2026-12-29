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
    "widescreen_3tier_cinema": {
        "description": "Three stacked wide horizontal cinema strips for quiet tension, landscape drama, and measured conversational beats.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 3,
        "slot_ids": ["s1", "s2", "s3"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_widescreen_strip",
                "bbox": (32, 68, 1248, 622),
                "polygon": [(32, 68), (1248, 68), (1248, 622), (32, 622)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
            {
                "slot_id": "s2",
                "role": "middle_widescreen_strip",
                "bbox": (32, 648, 1248, 1202),
                "polygon": [(32, 648), (1248, 648), (1248, 1202), (32, 1202)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
            {
                "slot_id": "s3",
                "role": "bottom_widescreen_strip",
                "bbox": (32, 1228, 1248, 1784),
                "polygon": [(32, 1228), (1248, 1228), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
        ],
    },
    "splash_hero_2beat": {
        "description": "Dominant upper splash (~66% height) establishing scale or impact, anchored by two compact reaction/follow-through panels below.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 3,
        "slot_ids": ["s1", "s2", "s3"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "dominant_top_splash",
                "bbox": (32, 68, 1248, 1206),
                "polygon": [(32, 68), (1248, 68), (1248, 1206), (32, 1206)],
                "is_inset": False,
                "native_size": (1024, 960),
            },
            {
                "slot_id": "s2",
                "role": "bottom_left_beat",
                "bbox": (32, 1234, 626, 1784),
                "polygon": [(32, 1234), (626, 1234), (626, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (896, 768),
            },
            {
                "slot_id": "s3",
                "role": "bottom_right_beat",
                "bbox": (650, 1234, 1248, 1784),
                "polygon": [(650, 1234), (1248, 1234), (1248, 1784), (650, 1784)],
                "is_inset": False,
                "native_size": (896, 768),
            },
        ],
    },
    "asymmetric_6panel_grid": {
        "description": "Alternating asymmetric 3x2 grid for tight verbal sparring, suspense escalation, and rhythmic cutaways.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 6,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "row1_wide_left",
                "bbox": (32, 68, 708, 614),
                "polygon": [(32, 68), (708, 68), (708, 614), (32, 614)],
                "is_inset": False,
                "native_size": (896, 768),
            },
            {
                "slot_id": "s2",
                "role": "row1_tight_right",
                "bbox": (730, 68, 1248, 614),
                "polygon": [(730, 68), (1248, 68), (1248, 614), (730, 614)],
                "is_inset": False,
                "native_size": (768, 832),
            },
            {
                "slot_id": "s3",
                "role": "row2_tight_left",
                "bbox": (32, 642, 550, 1188),
                "polygon": [(32, 642), (550, 642), (550, 1188), (32, 1188)],
                "is_inset": False,
                "native_size": (768, 832),
            },
            {
                "slot_id": "s4",
                "role": "row2_wide_right",
                "bbox": (572, 642, 1248, 1188),
                "polygon": [(572, 642), (1248, 642), (1248, 1188), (572, 1188)],
                "is_inset": False,
                "native_size": (896, 768),
            },
            {
                "slot_id": "s5",
                "role": "row3_left_turn",
                "bbox": (32, 1216, 628, 1784),
                "polygon": [(32, 1216), (628, 1216), (628, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (832, 832),
            },
            {
                "slot_id": "s6",
                "role": "row3_right_button",
                "bbox": (650, 1216, 1248, 1784),
                "polygon": [(650, 1216), (1248, 1216), (1248, 1784), (650, 1784)],
                "is_inset": False,
                "native_size": (832, 832),
            },
        ],
    },
    "vertical_drop_3panel": {
        "description": "Tall full-height left vertical anchor paired with two stacked vertical right counter-panels for gravity, architecture, or pursuit.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 3,
        "slot_ids": ["s1", "s2", "s3"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "tall_left_vertical_drop",
                "bbox": (32, 68, 760, 1784),
                "polygon": [(32, 68), (760, 68), (760, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (768, 1280),
            },
            {
                "slot_id": "s2",
                "role": "top_right_counter",
                "bbox": (784, 68, 1248, 912),
                "polygon": [(784, 68), (1248, 68), (1248, 912), (784, 912)],
                "is_inset": False,
                "native_size": (768, 1088),
            },
            {
                "slot_id": "s3",
                "role": "bottom_right_counter",
                "bbox": (784, 938, 1248, 1784),
                "polygon": [(784, 938), (1248, 938), (1248, 1784), (784, 1784)],
                "is_inset": False,
                "native_size": (768, 1088),
            },
        ],
    },
    "silent_decompression_4panel": {
        "description": "Wide atmospheric opener, twin quiet aspect-to-aspect middle beats, and wide bottom emotional payoff.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_wide_atmosphere",
                "bbox": (32, 68, 1248, 560),
                "polygon": [(32, 68), (1248, 68), (1248, 560), (32, 560)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
            {
                "slot_id": "s2",
                "role": "mid_left_detail",
                "bbox": (32, 586, 628, 1188),
                "polygon": [(32, 586), (628, 586), (628, 1188), (32, 1188)],
                "is_inset": False,
                "native_size": (832, 832),
            },
            {
                "slot_id": "s3",
                "role": "mid_right_detail",
                "bbox": (652, 586, 1248, 1188),
                "polygon": [(652, 586), (1248, 586), (1248, 1188), (652, 1188)],
                "is_inset": False,
                "native_size": (832, 832),
            },
            {
                "slot_id": "s4",
                "role": "bottom_wide_payoff",
                "bbox": (32, 1214, 1248, 1784),
                "polygon": [(32, 1214), (1248, 1214), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1152, 576),
            },
        ],
    },
    "inset_bleed_reveal_3panel": {
        "description": "Near-full-bleed dominant scenic canvas with two staggered floating reaction/detail insets for dramatic reveals.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s2", "s3"],
        "slot_count": 3,
        "slot_ids": ["s1", "s2", "s3"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "full_bleed_reveal_canvas",
                "bbox": (24, 64, 1256, 1792),
                "polygon": [(24, 64), (1256, 64), (1256, 1792), (24, 1792)],
                "is_inset": False,
                "native_size": (896, 1280),
            },
            {
                "slot_id": "s2",
                "role": "upper_left_floating_inset",
                "bbox": (64, 148, 468, 616),
                "polygon": [(64, 148), (468, 148), (468, 616), (64, 616)],
                "is_inset": True,
                "native_size": (768, 896),
            },
            {
                "slot_id": "s3",
                "role": "lower_right_floating_inset",
                "bbox": (808, 1248, 1216, 1720),
                "polygon": [(808, 1248), (1216, 1248), (1216, 1720), (808, 1720)],
                "is_inset": True,
                "native_size": (768, 896),
            },
        ],
    },
    "full_bleed_splash_1panel": {
        "description": "Dramatic full-page interior splash canvas for iconic reveals, awe-inspiring vistas, or chapter climaxes.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 1,
        "slot_ids": ["s1"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "full_page_splash",
                "bbox": (24, 64, 1256, 1792),
                "polygon": [(24, 64), (1256, 64), (1256, 1792), (24, 1792)],
                "is_inset": False,
                "native_size": (896, 1280),
            },
        ],
    },
    "manga_4koma_strip": {
        "description": "Classic centered 4-beat vertical yonkoma strip with balanced side margins for comedy, slice-of-life, or concise setups.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "koma_1_ki_setup",
                "bbox": (128, 72, 1152, 476),
                "polygon": [(128, 72), (1152, 72), (1152, 476), (128, 476)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
            {
                "slot_id": "s2",
                "role": "koma_2_sho_develop",
                "bbox": (128, 504, 1152, 908),
                "polygon": [(128, 504), (1152, 504), (1152, 908), (128, 908)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
            {
                "slot_id": "s3",
                "role": "koma_3_ten_twist",
                "bbox": (128, 936, 1152, 1340),
                "polygon": [(128, 936), (1152, 936), (1152, 1340), (128, 1340)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
            {
                "slot_id": "s4",
                "role": "koma_4_ketsu_payoff",
                "bbox": (128, 1368, 1152, 1772),
                "polygon": [(128, 1368), (1152, 1368), (1152, 1772), (128, 1772)],
                "is_inset": False,
                "native_size": (1152, 512),
            },
        ],
    },
    "diagonal_shonen_clash_5panel": {
        "description": "High-velocity diagonal clash layout: slanted opener pair, dominant diagonal impact band, and twin tilted fallout panels.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_left_charge",
                "bbox": (32, 68, 636, 560),
                "polygon": [(32, 68), (636, 68), (596, 520), (32, 560)],
                "is_inset": False,
                "native_size": (896, 704),
            },
            {
                "slot_id": "s2",
                "role": "top_right_charge",
                "bbox": (616, 68, 1248, 520),
                "polygon": [(656, 68), (1248, 68), (1248, 480), (616, 520)],
                "is_inset": False,
                "native_size": (896, 704),
            },
            {
                "slot_id": "s3",
                "role": "center_diagonal_clash",
                "bbox": (32, 502, 1248, 1260),
                "polygon": [(32, 584), (1248, 502), (1248, 1178), (32, 1260)],
                "is_inset": False,
                "native_size": (1088, 640),
            },
            {
                "slot_id": "s4",
                "role": "bottom_left_recoil",
                "bbox": (32, 1242, 650, 1784),
                "polygon": [(32, 1284), (650, 1242), (612, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (832, 768),
            },
            {
                "slot_id": "s5",
                "role": "bottom_right_resolve",
                "bbox": (632, 1200, 1248, 1784),
                "polygon": [(672, 1240), (1248, 1200), (1248, 1784), (632, 1784)],
                "is_inset": False,
                "native_size": (832, 768),
            },
        ],
    },
    "cinematic_9panel_grid": {
        "description": "Disciplined 3x3 Watchmen-style symmetrical grid for tense interrogations, countdowns, and layered visual echoes.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 9,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "r1_c1",
                "bbox": (32, 68, 421, 624),
                "polygon": [(32, 68), (421, 68), (421, 624), (32, 624)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s2",
                "role": "r1_c2",
                "bbox": (445, 68, 834, 624),
                "polygon": [(445, 68), (834, 68), (834, 624), (445, 624)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s3",
                "role": "r1_c3",
                "bbox": (858, 68, 1248, 624),
                "polygon": [(858, 68), (1248, 68), (1248, 624), (858, 624)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s4",
                "role": "r2_c1",
                "bbox": (32, 648, 421, 1204),
                "polygon": [(32, 648), (421, 648), (421, 1204), (32, 1204)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s5",
                "role": "r2_c2_center",
                "bbox": (445, 648, 834, 1204),
                "polygon": [(445, 648), (834, 648), (834, 1204), (445, 1204)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s6",
                "role": "r2_c3",
                "bbox": (858, 648, 1248, 1204),
                "polygon": [(858, 648), (1248, 648), (1248, 1204), (858, 1204)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s7",
                "role": "r3_c1",
                "bbox": (32, 1228, 421, 1784),
                "polygon": [(32, 1228), (421, 1228), (421, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s8",
                "role": "r3_c2",
                "bbox": (445, 1228, 834, 1784),
                "polygon": [(445, 1228), (834, 1228), (834, 1784), (445, 1784)],
                "is_inset": False,
                "native_size": (640, 896),
            },
            {
                "slot_id": "s9",
                "role": "r3_c3",
                "bbox": (858, 1228, 1248, 1784),
                "polygon": [(858, 1228), (1248, 1228), (1248, 1784), (858, 1784)],
                "is_inset": False,
                "native_size": (640, 896),
            },
        ],
    },
    "l_shape_anchor_4panel": {
        "description": "Three stacked left cutaway beats paired alongside a towering full-height right anchor frame.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "left_cutaway_top",
                "bbox": (32, 68, 486, 624),
                "polygon": [(32, 68), (486, 68), (486, 624), (32, 624)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s2",
                "role": "left_cutaway_mid",
                "bbox": (32, 648, 486, 1204),
                "polygon": [(32, 648), (486, 648), (486, 1204), (32, 1204)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s3",
                "role": "left_cutaway_bottom",
                "bbox": (32, 1228, 486, 1784),
                "polygon": [(32, 1228), (486, 1228), (486, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s4",
                "role": "right_tower_anchor",
                "bbox": (510, 68, 1248, 1784),
                "polygon": [(510, 68), (1248, 68), (1248, 1784), (510, 1784)],
                "is_inset": False,
                "native_size": (576, 1280),
            },
        ],
    },
    "panorama_and_beats_5panel": {
        "description": "Wide top establishing panorama, three compact middle reaction beats, and wide bottom payoff strip.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_panorama",
                "bbox": (32, 68, 1248, 640),
                "polygon": [(32, 68), (1248, 68), (1248, 640), (32, 640)],
                "is_inset": False,
                "native_size": (1152, 576),
            },
            {
                "slot_id": "s2",
                "role": "mid_beat_left",
                "bbox": (32, 666, 421, 1186),
                "polygon": [(32, 666), (421, 666), (421, 1186), (32, 1186)],
                "is_inset": False,
                "native_size": (704, 896),
            },
            {
                "slot_id": "s3",
                "role": "mid_beat_center",
                "bbox": (445, 666, 834, 1186),
                "polygon": [(445, 666), (834, 666), (834, 1186), (445, 1186)],
                "is_inset": False,
                "native_size": (704, 896),
            },
            {
                "slot_id": "s4",
                "role": "mid_beat_right",
                "bbox": (858, 666, 1248, 1186),
                "polygon": [(858, 666), (1248, 666), (1248, 1186), (858, 1186)],
                "is_inset": False,
                "native_size": (704, 896),
            },
            {
                "slot_id": "s5",
                "role": "bottom_panorama_payoff",
                "bbox": (32, 1212, 1248, 1784),
                "polygon": [(32, 1212), (1248, 1212), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1152, 576),
            },
        ],
    },
    "dual_parallel_split_6panel": {
        "description": "Twin parallel 3-tier vertical columns separated by a bold center gutter for simultaneous timelines or rival POVs.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 6,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "left_col_r1",
                "bbox": (32, 68, 620, 624),
                "polygon": [(32, 68), (620, 68), (620, 624), (32, 624)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s2",
                "role": "right_col_r1",
                "bbox": (660, 68, 1248, 624),
                "polygon": [(660, 68), (1248, 68), (1248, 624), (660, 624)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s3",
                "role": "left_col_r2",
                "bbox": (32, 648, 620, 1204),
                "polygon": [(32, 648), (620, 648), (620, 1204), (32, 1204)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s4",
                "role": "right_col_r2",
                "bbox": (660, 648, 1248, 1204),
                "polygon": [(660, 648), (1248, 648), (1248, 1204), (660, 1204)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s5",
                "role": "left_col_r3",
                "bbox": (32, 1228, 620, 1784),
                "polygon": [(32, 1228), (620, 1228), (620, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s6",
                "role": "right_col_r3",
                "bbox": (660, 1228, 1248, 1784),
                "polygon": [(660, 1228), (1248, 1228), (1248, 1784), (660, 1784)],
                "is_inset": False,
                "native_size": (896, 832),
            },
        ],
    },
    "spotlight_center_5panel": {
        "description": "Four surrounding quadrant panels converged on a bold centered floating spotlight inset.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s5"],
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "quad_top_left",
                "bbox": (32, 68, 628, 914),
                "polygon": [(32, 68), (628, 68), (628, 914), (32, 914)],
                "is_inset": False,
                "native_size": (768, 1088),
            },
            {
                "slot_id": "s2",
                "role": "quad_top_right",
                "bbox": (652, 68, 1248, 914),
                "polygon": [(652, 68), (1248, 68), (1248, 914), (652, 914)],
                "is_inset": False,
                "native_size": (768, 1088),
            },
            {
                "slot_id": "s3",
                "role": "quad_bottom_left",
                "bbox": (32, 938, 628, 1784),
                "polygon": [(32, 938), (628, 938), (628, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (768, 1088),
            },
            {
                "slot_id": "s4",
                "role": "quad_bottom_right",
                "bbox": (652, 938, 1248, 1784),
                "polygon": [(652, 938), (1248, 938), (1248, 1784), (652, 1784)],
                "is_inset": False,
                "native_size": (768, 1088),
            },
            {
                "slot_id": "s5",
                "role": "center_spotlight_inset",
                "bbox": (436, 650, 844, 1202),
                "polygon": [(436, 650), (844, 650), (844, 1202), (436, 1202)],
                "is_inset": True,
                "native_size": (768, 1024),
            },
        ],
    },
    "manga_action_slash_4panel": {
        "description": "High-energy diagonal action slash page: twin top kinetic leads over a massive slanted strike panel with a floating bottom-left impact inset.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": ["s4"],
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_left_kinetic_lead",
                "bbox": (32, 68, 748, 696),
                "polygon": [(32, 68), (748, 68), (684, 660), (32, 696)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s2",
                "role": "top_right_speed_slash",
                "bbox": (704, 68, 1248, 668),
                "polygon": [(768, 68), (1248, 68), (1248, 628), (704, 668)],
                "is_inset": False,
                "native_size": (832, 896),
            },
            {
                "slot_id": "s3",
                "role": "lower_climax_slash",
                "bbox": (32, 648, 1248, 1784),
                "polygon": [(32, 716), (1248, 648), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1024, 960),
            },
            {
                "slot_id": "s4",
                "role": "floating_impact_inset",
                "bbox": (64, 1240, 488, 1748),
                "polygon": [(64, 1240), (488, 1240), (488, 1748), (64, 1748)],
                "is_inset": True,
                "native_size": (768, 896),
            },
        ],
    },
    "character_spotlight_3panel": {
        "description": "Asymmetric editorial hero spread: towering full-height left portrait spotlight paired with two slanted right reaction and detail panels.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 3,
        "slot_ids": ["s1", "s2", "s3"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "left_full_hero_spotlight",
                "bbox": (32, 68, 736, 1784),
                "polygon": [(32, 68), (736, 68), (704, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (576, 1280),
            },
            {
                "slot_id": "s2",
                "role": "top_right_expression_beat",
                "bbox": (744, 68, 1248, 924),
                "polygon": [(760, 68), (1248, 68), (1248, 900), (744, 924)],
                "is_inset": False,
                "native_size": (704, 1088),
            },
            {
                "slot_id": "s3",
                "role": "bottom_right_detail_beat",
                "bbox": (728, 922, 1248, 1784),
                "polygon": [(744, 946), (1248, 922), (1248, 1784), (728, 1784)],
                "is_inset": False,
                "native_size": (704, 1088),
            },
        ],
    },
    "dramatic_reveal_triptych_3panel": {
        "description": "High-impact editorial reveal spread: narrow vertical tension column alongside a towering 2/3-width hero reveal above a wide epilogue strip.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 3,
        "slot_ids": ["s1", "s2", "s3"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "left_tension_lead",
                "bbox": (32, 68, 412, 1304),
                "polygon": [(32, 68), (412, 68), (412, 1304), (32, 1304)],
                "is_inset": False,
                "native_size": (512, 1280),
            },
            {
                "slot_id": "s2",
                "role": "right_monumental_reveal",
                "bbox": (432, 68, 1248, 1304),
                "polygon": [(432, 68), (1248, 68), (1248, 1304), (432, 1304)],
                "is_inset": False,
                "native_size": (832, 1216),
            },
            {
                "slot_id": "s3",
                "role": "bottom_epilogue_strip",
                "bbox": (32, 1324, 1248, 1784),
                "polygon": [(32, 1324), (1248, 1324), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1280, 512),
            },
        ],
    },
    "kinetic_shatter_6panel": {
        "description": "Explosive 6-panel diagonal-shard action spread with twin slanted openers, central diamond shockwave clash, and fractured fallout panels.",
        "is_cover": False,
        "cover_role": None,
        "inset_slots": [],
        "slot_count": 6,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_left_shard",
                "bbox": (32, 68, 668, 620),
                "polygon": [(32, 68), (668, 68), (588, 568), (32, 620)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s2",
                "role": "top_right_shard",
                "bbox": (612, 68, 1248, 620),
                "polygon": [(688, 68), (1248, 68), (1248, 620), (612, 568)],
                "is_inset": False,
                "native_size": (896, 832),
            },
            {
                "slot_id": "s3",
                "role": "mid_left_impact",
                "bbox": (32, 596, 560, 1228),
                "polygon": [(32, 644), (560, 596), (492, 1205), (32, 1228)],
                "is_inset": False,
                "native_size": (768, 896),
            },
            {
                "slot_id": "s4",
                "role": "mid_right_clash",
                "bbox": (516, 596, 1248, 1204),
                "polygon": [(584, 596), (1248, 644), (1248, 1168), (516, 1204)],
                "is_inset": False,
                "native_size": (960, 832),
            },
            {
                "slot_id": "s5",
                "role": "bottom_left_fallout",
                "bbox": (32, 1217, 740, 1784),
                "polygon": [(32, 1252), (740, 1217), (684, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (960, 768),
            },
            {
                "slot_id": "s6",
                "role": "bottom_right_aftershock",
                "bbox": (708, 1192, 1248, 1784),
                "polygon": [(764, 1216), (1248, 1192), (1248, 1784), (708, 1784)],
                "is_inset": False,
                "native_size": (768, 832),
            },
        ],
    },
    "golden_spiral_5panel": {
        "description": "Fibonacci golden-ratio spiral cascade guiding the reader inward from a commanding top anchor through sweeping turns to a tight focal eye.",
        "is_cover": False,
        "cover_role": None,
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "inset_slots": [],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_spiral_anchor",
                "bbox": (32, 68, 1248, 960),
                "polygon": [(32, 68), (1248, 68), (1248, 960), (32, 960)],
                "is_inset": False,
                "native_size": (1152, 832),
            },
            {
                "slot_id": "s2",
                "role": "bottom_left_spiral_sweep",
                "bbox": (32, 980, 696, 1784),
                "polygon": [(32, 980), (696, 980), (696, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (832, 896),
            },
            {
                "slot_id": "s3",
                "role": "mid_right_spiral_turn",
                "bbox": (716, 980, 1248, 1436),
                "polygon": [(716, 980), (1248, 980), (1248, 1436), (716, 1436)],
                "is_inset": False,
                "native_size": (832, 704),
            },
            {
                "slot_id": "s4",
                "role": "bottom_right_inner_beat",
                "bbox": (716, 1456, 996, 1784),
                "polygon": [(716, 1456), (996, 1456), (996, 1784), (716, 1784)],
                "is_inset": False,
                "native_size": (640, 768),
            },
            {
                "slot_id": "s5",
                "role": "bottom_right_focal_eye",
                "bbox": (1016, 1456, 1248, 1784),
                "polygon": [(1016, 1456), (1248, 1456), (1248, 1784), (1016, 1784)],
                "is_inset": False,
                "native_size": (576, 768),
            },
        ],
    },
    "cinematic_flashback_4panel": {
        "description": "Wide present-day establishing header, diagonally cleaved dual-memory middle tier, and panoramic bottom reckoning bar.",
        "is_cover": False,
        "cover_role": None,
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "inset_slots": [],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_present_panorama",
                "bbox": (32, 68, 1248, 540),
                "polygon": [(32, 68), (1248, 68), (1248, 540), (32, 540)],
                "is_inset": False,
                "native_size": (1280, 512),
            },
            {
                "slot_id": "s2",
                "role": "mid_left_memory_shard",
                "bbox": (32, 560, 684, 1264),
                "polygon": [(32, 560), (684, 560), (580, 1264), (32, 1264)],
                "is_inset": False,
                "native_size": (832, 896),
            },
            {
                "slot_id": "s3",
                "role": "mid_right_echo_shard",
                "bbox": (604, 560, 1248, 1264),
                "polygon": [(708, 560), (1248, 560), (1248, 1264), (604, 1264)],
                "is_inset": False,
                "native_size": (832, 896),
            },
            {
                "slot_id": "s4",
                "role": "bottom_reckoning_bar",
                "bbox": (32, 1284, 1248, 1784),
                "polygon": [(32, 1284), (1248, 1284), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1280, 512),
            },
        ],
    },
    "cinema_anamorphic_4tier": {
        "description": "Four stacked ultra-widescreen 2.39:1 anamorphic cinema strips for slow-burn filmic montage and dramatic pacing.",
        "is_cover": False,
        "cover_role": None,
        "slot_count": 4,
        "slot_ids": ["s1", "s2", "s3", "s4"],
        "inset_slots": [],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_anamorphic_strip",
                "bbox": (32, 68, 1248, 479),
                "polygon": [(32, 68), (1248, 68), (1248, 479), (32, 479)],
                "is_inset": False,
                "native_size": (1280, 512),
            },
            {
                "slot_id": "s2",
                "role": "upper_mid_anamorphic_strip",
                "bbox": (32, 503, 1248, 914),
                "polygon": [(32, 503), (1248, 503), (1248, 914), (32, 914)],
                "is_inset": False,
                "native_size": (1280, 512),
            },
            {
                "slot_id": "s3",
                "role": "lower_mid_anamorphic_strip",
                "bbox": (32, 938, 1248, 1349),
                "polygon": [(32, 938), (1248, 938), (1248, 1349), (32, 1349)],
                "is_inset": False,
                "native_size": (1280, 512),
            },
            {
                "slot_id": "s4",
                "role": "bottom_anamorphic_strip",
                "bbox": (32, 1373, 1248, 1784),
                "polygon": [(32, 1373), (1248, 1373), (1248, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (1280, 512),
            },
        ],
    },
    "radial_impact_5panel": {
        "description": "Four chevron-angled outer reaction panels converging on a bold central floating impact inset for explosive reveals.",
        "is_cover": False,
        "cover_role": None,
        "slot_count": 5,
        "slot_ids": ["s1", "s2", "s3", "s4", "s5"],
        "inset_slots": ["s5"],
        "slots": [
            {
                "slot_id": "s1",
                "role": "top_left_radial_shard",
                "bbox": (32, 68, 626, 914),
                "polygon": [(32, 68), (612, 68), (626, 914), (32, 886)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s2",
                "role": "top_right_radial_shard",
                "bbox": (654, 68, 1248, 914),
                "polygon": [(668, 68), (1248, 68), (1248, 886), (654, 914)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s3",
                "role": "bottom_left_radial_shard",
                "bbox": (32, 914, 626, 1784),
                "polygon": [(32, 914), (626, 942), (612, 1784), (32, 1784)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s4",
                "role": "bottom_right_radial_shard",
                "bbox": (654, 914, 1248, 1784),
                "polygon": [(654, 942), (1248, 914), (1248, 1784), (668, 1784)],
                "is_inset": False,
                "native_size": (768, 960),
            },
            {
                "slot_id": "s5",
                "role": "center_radial_impact_inset",
                "bbox": (384, 640, 896, 1216),
                "polygon": [(384, 640), (896, 640), (896, 1216), (384, 1216)],
                "is_inset": True,
                "native_size": (768, 832),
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
    "widescreen": "widescreen_3tier_cinema",
    "cinema_3tier": "widescreen_3tier_cinema",
    "3tier_widescreen": "widescreen_3tier_cinema",
    "splash": "splash_hero_2beat",
    "splash_2beat": "splash_hero_2beat",
    "grid_6panel": "asymmetric_6panel_grid",
    "six_panel_grid": "asymmetric_6panel_grid",
    "vertical_drop": "vertical_drop_3panel",
    "decompression": "silent_decompression_4panel",
    "quiet_4panel": "silent_decompression_4panel",
    "bleed_reveal": "inset_bleed_reveal_3panel",
    "full_bleed_insets": "inset_bleed_reveal_3panel",
    "full_splash": "full_bleed_splash_1panel",
    "single_splash": "full_bleed_splash_1panel",
    "4koma": "manga_4koma_strip",
    "yonkoma": "manga_4koma_strip",
    "shonen_clash": "diagonal_shonen_clash_5panel",
    "diagonal_clash": "diagonal_shonen_clash_5panel",
    "9panel": "cinematic_9panel_grid",
    "watchmen_grid": "cinematic_9panel_grid",
    "l_shape": "l_shape_anchor_4panel",
    "panorama_beats": "panorama_and_beats_5panel",
    "parallel_split": "dual_parallel_split_6panel",
    "spotlight_center": "spotlight_center_5panel",
    "action_slash": "manga_action_slash_4panel",
    "manga_slash": "manga_action_slash_4panel",
    "character_spotlight": "character_spotlight_3panel",
    "hero_spotlight_3panel": "character_spotlight_3panel",
    "reveal_triptych": "dramatic_reveal_triptych_3panel",
    "dramatic_triptych": "dramatic_reveal_triptych_3panel",
    "triptych_3panel": "dramatic_reveal_triptych_3panel",
    "kinetic_shatter": "kinetic_shatter_6panel",
    "shatter_6panel": "kinetic_shatter_6panel",
    "action_shatter": "kinetic_shatter_6panel",
    "golden_spiral": "golden_spiral_5panel",
    "fibonacci_5panel": "golden_spiral_5panel",
    "spiral_reveal": "golden_spiral_5panel",
    "flashback_4panel": "cinematic_flashback_4panel",
    "memory_inset": "cinematic_flashback_4panel",
    "montage_4panel": "cinematic_flashback_4panel",
    "anamorphic_4tier": "cinema_anamorphic_4tier",
    "cinema_4tier": "cinema_anamorphic_4tier",
    "letterbox_4panel": "cinema_anamorphic_4tier",
    "radial_impact": "radial_impact_5panel",
    "radial_5panel": "radial_impact_5panel",
    "impact_burst_5panel": "radial_impact_5panel",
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
    "widescreen_3tier_cinema": "cinematic 3-strip widescreen drama, landscape horizon, quiet tension (3 panels)",
    "splash_hero_2beat": "scale-dwarfing reveal or hero impact splash + 2 follow-through beats (3 panels)",
    "asymmetric_6panel_grid": "tight asymmetric 3x2 grid for rapid dialogue, suspense, or claustrophobic beats (6 panels)",
    "vertical_drop_3panel": "tall vertical architecture, falling/ascending motion, towering stakes + 2 counter beats (3 panels)",
    "silent_decompression_4panel": "wide opener, twin quiet aspect-to-aspect detail beats, wide payoff (4 panels)",
    "inset_bleed_reveal_3panel": "near-full-bleed scenic reveal canvas with 2 staggered floating insets (3 panels)",
    "full_bleed_splash_1panel": "single full-page dramatic reveal or iconic climax splash (1 panel)",
    "manga_4koma_strip": "classic vertical 4-beat yonkoma strip for comedy or crisp slice-of-life gags (4 panels)",
    "diagonal_shonen_clash_5panel": "high-energy diagonal clash gutters + dominant center impact panel (5 panels)",
    "cinematic_9panel_grid": "symmetrical 3x3 Watchmen-style grid for countdowns, interrogations, and visual echoes (9 panels)",
    "l_shape_anchor_4panel": "3 stacked left cutaway beats paired alongside a towering full-height right anchor (4 panels)",
    "panorama_and_beats_5panel": "wide top panorama, 3 tight middle reaction beats, wide bottom payoff strip (5 panels)",
    "dual_parallel_split_6panel": "twin 3-tier vertical columns for simultaneous timelines or rival perspectives (6 panels)",
    "spotlight_center_5panel": "4 corner quadrant panels converged on a bold center floating spotlight inset (5 panels)",
    "manga_action_slash_4panel": "diagonal kinetic action opener + slanted dominant climax strike + floating bottom-left impact inset (4 panels)",
    "character_spotlight_3panel": "towering full-height left character portrait spotlight + 2 slanted right expression/detail beats (3 panels)",
    "dramatic_reveal_triptych_3panel": "narrow vertical tension lead-in beside a massive 2/3-width monumental reveal + wide epilogue strip (3 panels)",
    "kinetic_shatter_6panel": "explosive 6-panel diagonal-shard action spread for climactic shockwaves and fractured fights (6 panels)",
    "golden_spiral_5panel": "Fibonacci golden-ratio spiral cascade guiding the eye from wide anchor to tight focal detail (5 panels)",
    "cinematic_flashback_4panel": "wide present panorama + diagonally cleaved dual-memory middle tier + wide reckoning payoff (4 panels)",
    "cinema_anamorphic_4tier": "four stacked ultra-widescreen 2.39:1 letterbox film strips for slow-burn cinema montage (4 panels)",
    "radial_impact_5panel": "four slanted radial reaction shards surrounding a bold central floating impact focal inset (5 panels)",
    "front_cover_hero": "Tankobon front cover only (2 panels, cover)",
    "back_cover_dossier": "Tankobon back cover & synopsis dossier only (2 panels, cover)",
}

_INTERIOR_ROTATION_4 = (
    "turning_point_4panel",
    "cinematic_flashback_4panel",
    "cinema_anamorphic_4tier",
    "silent_decompression_4panel",
    "escalation_hero_insets",
    "manga_action_slash_4panel",
    "l_shape_anchor_4panel",
    "manga_4koma_strip",
    "chapter_cover_splash",
    "climax_resolution_spread",
)
_INTERIOR_ROTATION_5 = (
    "establishing_5panel",
    "golden_spiral_5panel",
    "radial_impact_5panel",
    "dialogue_duel_5panel",
    "diagonal_shonen_clash_5panel",
    "panorama_and_beats_5panel",
    "spotlight_center_5panel",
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
    if any(tok in text for tok in ("chapter", "prologue", "entrance")):
        candidates.extend(["chapter_cover_splash", "establishing_5panel"])
    if any(tok in text for tok in ("9-panel", "nine panel", "countdown", "watchmen", "3x3")):
        candidates.extend(["cinematic_9panel_grid", "asymmetric_6panel_grid"])
    if any(tok in text for tok in ("4koma", "yonkoma", "gag", "strip", "punchline")):
        candidates.extend(["manga_4koma_strip", "silent_decompression_4panel"])
    if any(tok in text for tok in ("parallel", "split timeline", "simultaneous", "meanwhile", "rival pov")):
        candidates.extend(["dual_parallel_split_6panel", "dialogue_duel_5panel"])
    if any(tok in text for tok in ("spotlight", "converge", "centerpiece", "artifact")):
        candidates.extend(["spotlight_center_5panel", "domino_contagion_insets"])
    if any(tok in text for tok in ("sword slash", "action slash", "blade strike", "manga slash")):
        candidates.extend(["manga_action_slash_4panel", "diagonal_shonen_clash_5panel"])
    if any(tok in text for tok in ("clash", "strike", "explosion", "diagonal", "duel clash")):
        candidates.extend(["diagonal_shonen_clash_5panel", "manga_action_slash_4panel", "climax_resolution_spread"])
    if any(tok in text for tok in ("character spotlight", "hero intro", "portrait spread", "grand entrance")):
        candidates.extend(["character_spotlight_3panel", "chapter_cover_splash"])
    if any(tok in text for tok in ("triptych", "monumental reveal", "cathedral", "grand reveal")):
        candidates.extend(["dramatic_reveal_triptych_3panel", "character_spotlight_3panel"])
    if any(tok in text for tok in ("shatter", "fracture", "shockwave", "6-panel action")):
        candidates.extend(["kinetic_shatter_6panel", "diagonal_shonen_clash_5panel"])
    if any(tok in text for tok in ("panorama", "horizon beats", "three beats")):
        candidates.extend(["panorama_and_beats_5panel", "widescreen_3tier_cinema"])
    if any(tok in text for tok in ("l-shape", "tall anchor", "right tower")):
        candidates.extend(["l_shape_anchor_4panel", "vertical_drop_3panel"])
    if any(tok in text for tok in ("full page", "full bleed", "single splash", "pinup")):
        candidates.extend(["full_bleed_splash_1panel", "splash_hero_2beat"])
    if any(tok in text for tok in ("widescreen", "cinema", "horizon", "vast", "quiet drive", "landscape")):
        candidates.extend(["widescreen_3tier_cinema", "silent_decompression_4panel"])
    if any(tok in text for tok in ("splash", "awe", "impact", "monument", "arrival", "reveal")):
        candidates.extend(["splash_hero_2beat", "inset_bleed_reveal_3panel", "chapter_cover_splash"])
    if any(tok in text for tok in ("vertical", "fall", "tower", "skyscraper", "descent", "elevator", "cliff")):
        candidates.extend(["vertical_drop_3panel", "escalation_hero_insets"])
    if any(tok in text for tok in ("silent", "breath", "stillness", "pause", "aftermath", "decompression")):
        candidates.extend(["silent_decompression_4panel", "widescreen_3tier_cinema"])
    if any(tok in text for tok in ("interrogat", "argument", "claustrophob", "rapid", "tight grid", "6-panel")):
        candidates.extend(["asymmetric_6panel_grid", "dialogue_duel_5panel"])
    if any(tok in text for tok in ("establish", "depart", "morning", "village", "home", "send", "opening", "basket", "begin")):
        candidates.extend(["establishing_5panel", "widescreen_3tier_cinema", "chapter_cover_splash"])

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


def is_cover_page(page: Any) -> bool:
    """Return True if a Page model or dict spec uses a cover template."""
    raw_tpl = (
        page.get("template_id") or page.get("koma_template")
        if isinstance(page, dict)
        else getattr(page, "template_id", "")
    )
    if not raw_tpl:
        return False
    tpl_id = resolve_template_id(str(raw_tpl))
    return bool(KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False))


def is_hidden_cover_inset_slot(page: Any, slot_id: str) -> bool:
    """Return True if `slot_id` is an inset slot explicitly hidden via `cover_meta.hide_inset`."""
    raw_tpl = (
        page.get("template_id") or page.get("koma_template")
        if isinstance(page, dict)
        else getattr(page, "template_id", "")
    )
    if not raw_tpl:
        return False
    tpl_id = resolve_template_id(str(raw_tpl))
    tpl_meta = KOMA_TEMPLATES.get(tpl_id, {})
    if not tpl_meta.get("is_cover", False):
        return False
    inset_slots = tpl_meta.get("inset_slots") or []
    if str(slot_id or "").strip() not in inset_slots:
        return False
    cmeta = page.get("cover_meta") if isinstance(page, dict) else getattr(page, "cover_meta", None)
    if cmeta is None:
        raw_hide = page.get("hide_inset", False) if isinstance(page, dict) else False
    elif isinstance(cmeta, dict):
        raw_hide = cmeta.get("hide_inset", False)
    else:
        raw_hide = getattr(cmeta, "hide_inset", False)
    if isinstance(raw_hide, str):
        return raw_hide.strip().lower() in ("1", "true", "yes")
    return bool(raw_hide)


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
