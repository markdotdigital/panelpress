"""Capability-driven character sheet classifier, prompt crafter, OpenPose guide, and 3-view stitcher."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from panelpress.models import UNIVERSAL_NEGATIVE, CastMember, ProjectState

QWEN_21_CHARSHEET_MODEL = "qwen_image_2.1_q8p.ckpt"

_MONOCHROME_STYLE_TOKENS: tuple[str, ...] = (
    "monochrome",
    "black and white",
    "b&w",
    "grayscale",
    "greyscale",
    "manga ink",
    "screentone",
    "ink wash",
)

_COLOR_WORD_RE = re.compile(
    r"\b(?:red|blue|green|purple|violet|pink|blonde|blond|gold|golden|silver|yellow|orange|crimson|emerald|scarlet|magenta|teal|cyan|ruby|indigo)\b",
    re.IGNORECASE,
)
_BW_COLOR_PHRASE_RE = re.compile(
    r"\b(?:(?:bright|deep|dark|light|pale|vivid|neon|midnight|shimmering|warm)\s+)?"
    r"(?:red|blue|green|purple|violet|pink|blonde|blond|gold|golden|silver|yellow|orange|"
    r"crimson|emerald|scarlet|magenta|teal|cyan|ruby|indigo|cobalt|mustard|lavender|sapphire|navy)"
    r"(?:-(?:red|blue|green|purple|violet|pink|blonde|blond|gold|golden|silver|yellow|orange|"
    r"crimson|emerald|scarlet|magenta|teal|cyan|ruby|indigo|streaked|rimmed|tinted))?\b",
    re.IGNORECASE,
)


def strip_color_adjectives_for_bw_manga(text: str) -> str:
    """Strip explicit hue words while keeping silhouettes, fabrics, and props intact for B&W manga."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = _BW_COLOR_PHRASE_RE.sub("", raw)
    cleaned = re.sub(r"\bfull[\s-]+color\b", "monochrome", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip(" ,")


def apply_bw_manga_prompt_directives(positive: str, negative: str) -> tuple[str, str]:
    """Strip conflicting colors and enforce crisp B&W manga ink + halftone screentone directives."""
    pos_clean = strip_color_adjectives_for_bw_manga(positive)
    pos_low = pos_clean.lower()
    bw_pos = (
        "black and white manga ink, high contrast crisp black ink linework, "
        "halftone screentone shading, monochrome, no color"
    )
    if "monochrome" not in pos_low and "black and white" not in pos_low:
        pos_out = f"{pos_clean}, {bw_pos}" if pos_clean else bw_pos
    else:
        pos_out = f"{pos_clean}, halftone screentone shading, no color"

    neg_clean = strip_color_adjectives_for_bw_manga(negative)
    bw_neg = "color, colorful, full color, chromatic, watercolor, selective color"
    neg_out = f"{neg_clean}, {bw_neg}" if neg_clean else bw_neg
    return pos_out, neg_out

_FEMALE_RE = re.compile(
    r"\b(?:1girl|girl|woman|female|lady|queen|princess|maiden|mother|daughter|sister|wife|gown|dress|blouse|skirt)\b",
    re.IGNORECASE,
)
_MALE_RE = re.compile(
    r"\b(?:1boy|boy|man|male|gentleman|king|prince|father|son|brother|husband|guy|dude|fellow|sir|mr|lord|wizard|bearded|beard|mustache|grandpa|grandfather)\b",
    re.IGNORECASE,
)
_NON_HUMAN_SPECIES_RE = re.compile(
    r"\b(?:wolf|creature|monster|animal|dog|cat|tabby|feline|canine|fox|bear|dragon|beast|"
    r"robot|bot|drone|droid|android|cyborg|automaton|mech|bird|owl|crow|horse|deer|stag|werewolf|"
    r"pig|piglet|frog|toad|mouse|rat|duck|goose|lion|tiger|monkey|ape|gorilla|panda|koala|"
    r"raccoon|rabbit|bunny|hare|squirrel|otter|badger|penguin|octopus|hamster|hedgehog|"
    r"turtle|lizard|snake|shark|whale|dolphin|skeleton|slime|sprite|goblin|orc|troll|ogre|golem|alien)\b",
    re.IGNORECASE,
)
_NON_HUMAN_RE = re.compile(
    _NON_HUMAN_SPECIES_RE.pattern + r"|\b(?:anthropomorphic|no humans)\b",
    re.IGNORECASE,
)
_HUMAN_APPEARANCE_HINT_RE = re.compile(
    r"\b(?:hair|ponytail|braid|braids|freckles|beard|mustache|eyebrow|eyebrows|woman|man|girl|boy|human)\b",
    re.IGNORECASE,
)
_NON_HUMAN_FEATURE_HINT_RE = re.compile(
    r"\b(?:fur|snout|paws|paw|tail|whiskers|feathers|scales|beak|claws|hooves|chassis|metallic|brass|antenna|antennae)\b",
    re.IGNORECASE,
)
_COMPACT_NON_HUMAN_RE = re.compile(
    r"\b(?:pig|piglet|cat|kitten|tabby|dog|puppy|frog|toad|mouse|rat|duck|goose|"
    r"rabbit|bunny|hare|squirrel|otter|badger|penguin|hamster|hedgehog|turtle|raccoon|"
    r"owl|crow|bird|droid|robot|bot|drone|automaton|astromech|goblin|gnome|dwarf|imp|sprite|"
    r"boxy|palm-sized|pocket-sized|"
    r"chibi|stout|chubby|plump|squat|stubby|compact|tiny|small|short|miniature)\b",
    re.IGNORECASE,
)

_HAIR_ADJECTIVE_STOPWORDS = frozenset(
    {"with", "a", "an", "the", "and", "or", "has", "have", "had", "wearing", "her", "his", "their", "in", "on", "of"}
)
_HAIR_PHRASE_RE = re.compile(
    r"\b(?:"
    r"(?:[a-z]+-haired)"
    r"|"
    r"(?:(?:[a-z0-9-]+\s+){0,3}"
    r"(?:hair|hairstyle|locks|bob|pixie|ponytail|pigtails|twintails|braids?|buns?|bangs|fringe|"
    r"undercut|mohawk|afro|dreads|dreadlocks|mullet|pompadour|quiff|buzzcut|buzz cut|crew cut|"
    r"curls|waves|mane|fur|plumage|feathers|scales|horns|antlers|whiskers)"
    r"(?:\s+(?:with|and)\s+(?:a\s+)?(?:[a-z0-9-]+\s+){0,2}"
    r"(?:streaks?|highlights?|tips|ribbons?|bows?|clips?|bands?))?)"
    r"|"
    r"(?:bald(?:\s+head)?|shaved\s+head|clean-shaven)"
    r")\b",
    re.IGNORECASE,
)
_HEADGEAR_FALLBACK_RE = re.compile(
    r"\b(?:(?:[a-z0-9-]+\s+){0,2}(?:helmet|hood|turban|hijab))\b",
    re.IGNORECASE,
)

_COLOR_MODIFIER_PREFIX = (
    r"(?:(?:bright|deep|dark|light|pale|vivid|neon|midnight|shimmering|warm|matte|glossy|"
    r"burnt|rich|soft|royal|forest|sky|metallic|brushed|jet|ash|icy|pastel|snow|raven)\s+)"
)
_BASE_COLOR_TOKEN = (
    r"(?:red|blue|green|purple|violet|pink|blonde|blond|gold|golden|silver|yellow|orange|"
    r"crimson|emerald|scarlet|magenta|teal|cyan|ruby|indigo|cobalt|mustard|lavender|sapphire|"
    r"navy|auburn|chestnut|copper|bronze|brass|amber|jade|turquoise|coral|maroon|burgundy|"
    r"charcoal|ivory|cream|tan|khaki|beige|brown|black|white|gray|grey|onyx|pearl|obsidian|"
    r"plum|lilac|ochre|olive|rust|rose|aqua|mint|slate)"
)
_ITEM_WORD_STOP = (
    r"(?!with\b|and\b|or\b|in\b|on\b|of\b|for\b|the\b|a\b|an\b|to\b|from\b|at\b|by\b|"
    r"over\b|under\b|across\b|beneath\b|around\b|through\b|into\b|onto\b|behind\b|beside\b|"
    r"covering\b|wearing\b|holding\b|flowing\b|hanging\b|framing\b|falling\b)[a-z][a-z-]{1,24}"
)
_COLOR_PHRASE_RE = re.compile(
    rf"\b{_COLOR_MODIFIER_PREFIX}?{_BASE_COLOR_TOKEN}"
    rf"(?:-{_BASE_COLOR_TOKEN}|-(?:streaked|rimmed|tinted|toned|trimmed|colored|hued))?"
    rf"(?:\s+{_ITEM_WORD_STOP}){{1,3}}\b",
    re.IGNORECASE,
)


def _trim_leading_stopwords(phrase: str) -> str:
    words = [w for w in str(phrase or "").strip().split() if w]
    while words and words[0].lower().rstrip(",") in _HAIR_ADJECTIVE_STOPWORDS:
        words.pop(0)
    return " ".join(words).strip(" ,.;:")


def _is_monochrome_context(render_mode: str = "color", art_style: str = "") -> bool:
    if str(render_mode or "color").strip().lower() == "bw_manga":
        return True
    style_low = str(art_style or "").strip().lower()
    return bool(style_low and any(tok in style_low for tok in _MONOCHROME_STYLE_TOKENS))


def extract_hair_and_palette_locks(
    name: str = "",
    canonical_hair_lock: str = "",
    default_wardrobe: str = "",
    accessories: str = "",
    sheet_notes: str = "",
    chunk1_identity: str = "",
    palette_locks: list[str] | tuple[str, ...] | None = None,
    *,
    render_mode: str = "color",
    art_style: str = "",
) -> tuple[str, list[str]]:
    """
    Deterministically extract `canonical_hair_lock` and deduplicated `palette_locks`
    from character profile fields and identity cues.
    """
    hair_lock = str(canonical_hair_lock or "").strip()
    if not hair_lock:
        extracted_hair: list[str] = []
        seen_hair: set[str] = set()
        for source in (chunk1_identity, sheet_notes, default_wardrobe, accessories):
            raw_src = str(source or "").strip()
            if not raw_src:
                continue
            for m in _HAIR_PHRASE_RE.finditer(raw_src):
                cleaned = _trim_leading_stopwords(m.group(0))
                if not cleaned:
                    continue
                key = cleaned.lower()
                if key not in seen_hair:
                    seen_hair.add(key)
                    extracted_hair.append(cleaned)
        if not extracted_hair:
            for source in (chunk1_identity, sheet_notes, default_wardrobe, accessories, name):
                raw_src = str(source or "").strip()
                if not raw_src:
                    continue
                m_sp = _NON_HUMAN_SPECIES_RE.search(raw_src)
                if m_sp:
                    phrase = raw_src if source is not name else m_sp.group(0)
                    phrase = _trim_leading_stopwords(phrase)
                    if phrase:
                        extracted_hair.append(phrase)
                        break
        if not extracted_hair:
            for source in (chunk1_identity, sheet_notes, default_wardrobe, accessories):
                raw_src = str(source or "").strip()
                if not raw_src:
                    continue
                m_hg = _HEADGEAR_FALLBACK_RE.search(raw_src)
                if m_hg:
                    phrase = _trim_leading_stopwords(m_hg.group(0))
                    if phrase:
                        extracted_hair.append(phrase)
                        break
        hair_lock = ", ".join(extracted_hair)

    extracted_palette: list[str] = []
    seen_pal: set[str] = set()

    def _add_palette(token: str) -> None:
        cleaned = re.sub(r"\s+", " ", str(token or "")).strip(" ,.;:")
        if not cleaned:
            return
        low = cleaned.lower()
        if low not in seen_pal:
            seen_pal.add(low)
            extracted_palette.append(cleaned)

    for item in palette_locks or []:
        _add_palette(item)

    for source in (hair_lock, default_wardrobe, accessories, chunk1_identity, sheet_notes):
        raw_src = str(source or "").strip()
        if not raw_src:
            continue
        for m in _COLOR_PHRASE_RE.finditer(raw_src):
            _add_palette(m.group(0))

    if not extracted_palette and _is_monochrome_context(render_mode=render_mode, art_style=art_style):
        _add_palette("monochrome black and white ink")

    return hair_lock, extracted_palette


def upsert_character_profile(
    project: ProjectState,
    data: dict[str, Any],
    *,
    require_hair_lock: bool = True,
    require_palette_locks: bool = True,
    allow_monochrome_palette: bool = True,
) -> CastMember:
    """
    Create or update a `CastMember` in `project.cast`, auto-extracting and enforcing
    `canonical_hair_lock` and `palette_locks` when required.
    """
    raw = dict(data or {})
    raw_id = str(raw.get("id") or raw.get("profile_id") or "").strip()
    raw_name = str(raw.get("name") or "").strip()
    if not raw_id:
        slug_base = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name.lower()).strip("_")
        raw_id = slug_base[:64] if slug_base else "character"

    if raw_id not in project.cast:
        norm_target = re.sub(r"[^a-z0-9]+", "", raw_id.lower())
        name_target = raw_name.lower()
        matched_key: str | None = None
        if norm_target:
            for cand_key in project.cast:
                if re.sub(r"[^a-z0-9]+", "", cand_key.lower()) == norm_target:
                    matched_key = cand_key
                    break
        if matched_key is None and name_target:
            for cand_key, cand_member in project.cast.items():
                if (cand_member.name or "").strip().lower() == name_target:
                    matched_key = cand_key
                    break
        if matched_key is not None:
            raw_id = matched_key

    existing = project.cast.get(raw_id)
    name = raw_name or (existing.name if existing is not None else raw_id)

    def _pick_str(key: str, default: str = "") -> str:
        if key in raw and raw[key] is not None:
            return str(raw[key]).strip()
        if existing is not None:
            return str(getattr(existing, key, default) or "").strip()
        return default

    hair_in = _pick_str("canonical_hair_lock")
    wardrobe = _pick_str("default_wardrobe")
    accessories = _pick_str("accessories")
    sheet_notes = _pick_str("sheet_notes")
    art_style = _pick_str("art_style")
    voice_description = _pick_str("voice_description")
    archetype = _pick_str("archetype")
    personality = _pick_str("personality")
    speech_style = _pick_str("speech_style")
    relationships = _pick_str("relationships")
    chunk1_identity = str(raw.get("chunk1_identity") or "").strip()

    if "palette_locks" in raw and raw["palette_locks"] is not None:
        raw_pal = raw["palette_locks"]
        if isinstance(raw_pal, str):
            pal_in = [p.strip() for p in raw_pal.split(",") if p.strip()]
        else:
            pal_in = [str(p).strip() for p in raw_pal if str(p or "").strip()]
    elif existing is not None:
        pal_in = list(existing.palette_locks)
    else:
        pal_in = []

    eff_render_mode = project.render_mode if allow_monochrome_palette else "color"
    eff_art_style = art_style if allow_monochrome_palette else ""
    extracted_hair, extracted_palette = extract_hair_and_palette_locks(
        name=name,
        canonical_hair_lock=hair_in,
        default_wardrobe=wardrobe,
        accessories=accessories,
        sheet_notes=sheet_notes,
        chunk1_identity=chunk1_identity,
        palette_locks=pal_in,
        render_mode=eff_render_mode,
        art_style=eff_art_style,
    )

    if require_hair_lock and not extracted_hair.strip():
        raise ValueError(
            "canonical_hair_lock is required (provide canonical_hair_lock or descriptive hair/species/appearance traits)"
        )
    if require_palette_locks and not extracted_palette:
        raise ValueError(
            "palette_locks are required (provide palette_locks or color-coded costume/appearance traits)"
        )

    neg_bans = (
        [str(b).strip() for b in (raw.get("negative_hair_bans") or []) if str(b or "").strip()]
        if "negative_hair_bans" in raw and raw["negative_hair_bans"] is not None
        else (list(existing.negative_hair_bans) if existing is not None else [])
    )
    lora_name = raw["lora_name"] if "lora_name" in raw else (existing.lora_name if existing is not None else None)
    lora_strength = (
        float(raw["lora_strength"])
        if "lora_strength" in raw and raw["lora_strength"] is not None
        else (existing.lora_strength if existing is not None else 0.75)
    )
    sheet_layout = _pick_str("sheet_layout", "auto") or "auto"
    sheet_pose = _pick_str("sheet_pose", "relaxed_standing") or "relaxed_standing"
    sheet_generation_count = (
        int(raw["sheet_generation_count"])
        if "sheet_generation_count" in raw and raw["sheet_generation_count"] is not None
        else (existing.sheet_generation_count if existing is not None else 0)
    )
    sheet_paths = (
        list(raw["sheet_paths"])
        if "sheet_paths" in raw and raw["sheet_paths"] is not None
        else (list(existing.sheet_paths) if existing is not None else [])
    )
    variant_sheets = (
        dict(raw["variant_sheets"])
        if "variant_sheets" in raw and raw["variant_sheets"] is not None
        else (dict(existing.variant_sheets) if existing is not None else {})
    )
    latest_sheet_qa = (
        raw["latest_sheet_qa"]
        if "latest_sheet_qa" in raw
        else (existing.latest_sheet_qa if existing is not None else None)
    )

    member = CastMember(
        id=raw_id,
        name=name,
        canonical_hair_lock=extracted_hair,
        palette_locks=extracted_palette,
        negative_hair_bans=neg_bans,
        default_wardrobe=wardrobe,
        accessories=accessories,
        voice_description=voice_description,
        archetype=archetype,
        personality=personality,
        speech_style=speech_style,
        relationships=relationships,
        lora_name=lora_name,
        lora_strength=lora_strength,
        art_style=art_style,
        sheet_layout=sheet_layout,  # type: ignore[arg-type]
        sheet_pose=sheet_pose,  # type: ignore[arg-type]
        sheet_notes=sheet_notes,
        sheet_generation_count=sheet_generation_count,
        sheet_paths=sheet_paths,
        variant_sheets=variant_sheets,
        latest_sheet_qa=latest_sheet_qa,
    )
    project.cast[member.id] = member
    return member


def prefers_portrait_charsheet(
    name: str = "",
    canonical_hair_lock: str = "",
    default_wardrobe: str = "",
    sheet_notes: str = "",
    accessories: str = "",
) -> bool:
    """
    Return True for compact/short/chubby non-human characters where square 1024x1024
    `Z-Image-Turbo-CharacterDesignSheet` turnarounds frequently collapse into 2x3 grids.
    Tall bipedal non-humans (e.g., wolf, grizzly bear) still benefit from 1024x1024 3-view turnarounds.
    """
    desc_for_species = " ".join(
        p for p in (canonical_hair_lock, default_wardrobe, accessories, sheet_notes) if (p or "").strip()
    ).strip()
    if not is_non_human_subject(name, desc_for_species):
        return False
    blob = " ".join(
        p for p in (name, canonical_hair_lock, default_wardrobe, accessories, sheet_notes) if p
    ).strip()
    return bool(_COMPACT_NON_HUMAN_RE.search(blob))


def is_non_human_subject(name: str = "", canonical_hair_lock: str = "") -> bool:
    """Return True when a cast profile describes an animal, creature, robot, or non-human subject."""
    clean_name = (name or "").strip()
    clean_lock = (canonical_hair_lock or "").strip()
    blob = f"{clean_name} {clean_lock}".strip()
    if not blob:
        return False
    if "no humans" in blob.lower() or "anthropomorphic" in blob.lower():
        return True
    # Explicit animal/creature/robot species in appearance description always wins (even with "Sir"/"Mr."/"Lady")
    if clean_lock and _NON_HUMAN_SPECIES_RE.search(clean_lock):
        return True
    # Name matches a species token (e.g. "Wolf" or "Marcus Raccoon"), but avoid false positives on
    # human surnames like "Jessica Rabbit" or "Peter Fox" when appearance clearly describes a human.
    if _NON_HUMAN_RE.search(clean_name):
        if clean_lock and _HUMAN_APPEARANCE_HINT_RE.search(clean_lock) and not _NON_HUMAN_FEATURE_HINT_RE.search(clean_lock):
            return False
        if not _FEMALE_RE.search(blob) and not _MALE_RE.search(blob):
            return True
    return False

# Standard COCO-18 OpenPose limb connections (0-indexed) and RGB colors.
# Keypoint order:
# 0:Nose, 1:Neck, 2:RShoulder, 3:RElbow, 4:RWrist, 5:LShoulder, 6:LElbow, 7:LWrist,
# 8:RHip, 9:RKnee, 10:RAnkle, 11:LHip, 12:LKnee, 13:LAnkle, 14:REye, 15:LEye, 16:REar, 17:LEar
_OPENPOSE_LIMBS: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (1, 2, (255, 0, 0)),
    (1, 5, (255, 85, 0)),
    (2, 3, (255, 170, 0)),
    (3, 4, (255, 255, 0)),
    (5, 6, (170, 255, 0)),
    (6, 7, (85, 255, 0)),
    (1, 8, (0, 255, 0)),
    (8, 9, (0, 255, 85)),
    (9, 10, (0, 255, 170)),
    (1, 11, (0, 255, 255)),
    (11, 12, (0, 170, 255)),
    (12, 13, (0, 85, 255)),
    (1, 0, (0, 0, 255)),
    (0, 14, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
    (0, 15, (255, 0, 255)),
    (15, 17, (255, 0, 170)),
)

_OPENPOSE_KP_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 85),
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
)


def _find_pose_controlnet(
    probe_inventory: dict[str, Any] | None,
    model_version: str = "",
) -> str | None:
    if not isinstance(probe_inventory, dict):
        return None
    cns = probe_inventory.get("control_nets") or []
    if not isinstance(cns, list):
        return None
    ver_low = model_version.strip().lower()
    best_match: str | None = None
    for cn in cns:
        if not isinstance(cn, dict):
            continue
        c_file = str(cn.get("file") or "").strip()
        c_name = str(cn.get("name") or "").strip()
        c_type = str(cn.get("type") or "").strip().lower()
        c_mod = str(cn.get("modifier") or "").strip().lower()
        c_ver = str(cn.get("version") or "").strip().lower()
        if ver_low and c_ver and c_ver != ver_low:
            continue
        blob = f"{c_file} {c_name} {c_type} {c_mod}".lower()
        if c_type in ("controlnetunion", "pose", "openpose") or any(
            tok in blob for tok in ("openpose", "union_promax", "union-promax", "pose")
        ):
            if "openpose" in blob or c_type in ("pose", "openpose"):
                return c_file
            if best_match is None and c_file:
                best_match = c_file
    return best_match


def _has_ipadapter_controlnet(
    probe_inventory: dict[str, Any] | None,
    model_version: str = "",
) -> bool:
    if not isinstance(probe_inventory, dict):
        return False
    cns = probe_inventory.get("control_nets") or []
    if not isinstance(cns, list):
        return False
    ver_low = model_version.strip().lower()
    for cn in cns:
        if not isinstance(cn, dict):
            continue
        c_type = str(cn.get("type") or "").strip().lower()
        c_mod = str(cn.get("modifier") or "").strip().lower()
        c_ver = str(cn.get("version") or "").strip().lower()
        if ver_low and c_ver and c_ver != ver_low:
            continue
        if c_mod in ("shuffle", "ipadapter") or "ipadapter" in c_type:
            return True
    return False


def classify_charsheet_model(
    model_name: str | None,
    adapter: str,
    probe_inventory: dict[str, Any] | None = None,
    probe_models: list[str] | None = None,
) -> dict[str, Any]:
    """
    Classify an image checkpoint + engine into a character-sheet model family,
    capabilities, and sufficiency rating without hardcoded host assumptions.
    """
    raw = str(model_name or "").strip()
    low = raw.lower()
    adp = str(adapter or "").strip().lower()

    from panelpress.model_registry import resolve_model_capability

    spec = resolve_model_capability(raw, adapter=adp)

    model_version = ""
    if isinstance(probe_inventory, dict):
        for m in probe_inventory.get("models") or []:
            if isinstance(m, dict) and str(m.get("file") or "").strip().lower() == low:
                model_version = str(m.get("version") or "").strip()
                break

    if adp == "blueprint" or "blueprint" in low:
        family = "blueprint"
    elif spec is not None:
        if spec.prompt_syntax == "zimage_izt":
            family = "zimage_charsheet"
        elif spec.family == "noobai":
            family = "noobai"
        elif spec.family in {"illustrious", "pony"}:
            family = "illustrious"
        elif spec.family == "qwen_image":
            family = "qwen_image"
        elif spec.family == "cloud_multiref":
            family = "cloud_image"
        elif spec.supports_kontext or spec.supports_multi_ref:
            family = "flux_kontext"
        elif spec.family in {"flux_1", "flux_2", "flux_3", "ideogram", "krea", "minimax", "ernie", "hidream"}:
            family = "flux_base"
        elif spec.family == "z_image":
            family = "zimage"
        elif spec.family == "sdxl":
            family = "sdxl_general"
        else:
            family = "unknown"
    elif "characterdesignsheet" in low:
        family = "zimage_charsheet"
    elif any(tok in low for tok in ("noob", "wai_shuffle", "wai_")):
        family = "noobai"
    elif any(tok in low for tok in ("illustrious", "nova_anime", "hassaku", "pony")):
        family = "illustrious"
    elif "qwen_image" in low or "qwen-image" in low:
        family = "qwen_image"
    elif any(
        tok in low
        for tok in (
            "kontext",
            "flux_2",
            "flux-2",
            "flux_3",
            "flux-3",
            "klein",
            "ideogram_4.6",
            "ideogram-4.6",
            "minimax_h3",
            "minimax-h3",
        )
    ):
        family = "flux_kontext"
    elif any(
        tok in low
        for tok in (
            "flux",
            "chroma",
            "hidream",
            "shuttle",
            "rayflux",
            "krea_2",
            "krea-2",
            "krea2",
            "ideogram_4",
            "ideogram-4",
            "ernie_image",
            "ernie-image",
        )
    ):
        family = "flux_base"
    elif "z_image" in low or "z-image" in low:
        family = "zimage"
    elif any(
        tok in low
        for tok in (
            "sdxl",
            "juggernaut",
            "realvis",
            "dreamshaper",
            "proteus",
            "playground",
            "colorfulxl",
            "pixelwave",
            "icatcher",
            "kolors",
            "animagine",
        )
    ):
        family = "sdxl_general"
    elif adp in ("openai_image", "runpod_serverless", "fal_ai", "gemini_image") and raw:
        family = "cloud_image"
    else:
        family = "unknown"

    is_turbo = any(tok in low for tok in ("turbo", "schnell", "lightning", "characterdesignsheet")) or (
        spec is not None and spec.sampler_defaults.steps <= 12
    )
    has_comfy_ipa = (
        adp == "comfyui"
        and family not in ("noobai", "illustrious")
        and isinstance(probe_inventory, dict)
        and bool((probe_inventory.get("flags") or {}).get("has_ipadapter"))
    )
    has_sdxl_ipa = (
        adp == "draw_things_grpc"
        and family not in ("noobai", "illustrious")
        and _has_ipadapter_controlnet(probe_inventory, model_version)
    ) or has_comfy_ipa
    supports_reference = family in ("qwen_image", "flux_kontext", "cloud_image") or has_sdxl_ipa

    pose_controlnet_file: str | None = None
    if adp == "draw_things_grpc" and family in ("noobai", "illustrious", "sdxl_general"):
        pose_controlnet_file = _find_pose_controlnet(
            probe_inventory, model_version or "sdxl_base_v0.9"
        )
    supports_pose_controlnet = bool(pose_controlnet_file)

    available_models = [str(m).strip() for m in (probe_models or []) if str(m).strip()]
    if family in ("qwen_image", "flux_kontext", "noobai", "illustrious") or (
        family == "flux_base" and "chroma" in low
    ):
        sufficiency = "recommended"
        sufficiency_reason = f"Strong character-sheet adherence ({family})."
    elif family in ("sdxl_general", "flux_base", "zimage", "cloud_image"):
        sufficiency = "usable"
        sufficiency_reason = f"Usable for single hero sheets ({family}); multi-view works best via 2-stage stitching."
    elif family == "zimage_charsheet":
        sufficiency = "limited"
        sufficiency_reason = (
            "6B distilled turnaround model (~CFG 1.0): fast turnarounds, but can drift outfits/colors across views."
        )
    else:
        sufficiency = "insufficient"
        if family == "blueprint":
            sufficiency_reason = (
                "Blueprint Layout Engine only draws diagnostic grids — connect Draw Things, Tiiny NPU, "
                "or an OpenAI-compatible Cloud Image engine (e.g. RunPod) to render real character sheets."
            )
        elif available_models:
            sufficiency_reason = (
                f"Model {raw or '(unset)'} is not recognized as a reliable character-sheet model. "
                "Select a NoobAI/Illustrious SDXL, Qwen-Image, FLUX, or Z-Image model, or override to proceed anyway."
            )
        else:
            sufficiency_reason = (
                "No recognized character-sheet image model was detected on this engine. "
                "Install/select Qwen-Image, FLUX Kontext/Klein, NoobAI/Illustrious SDXL, or enable override to test anyway."
            )

    return {
        "family": family,
        "is_turbo": is_turbo,
        "supports_reference": supports_reference,
        "supports_pose_controlnet": supports_pose_controlnet,
        "pose_controlnet_file": pose_controlnet_file,
        "sufficiency": sufficiency,
        "sufficiency_reason": sufficiency_reason,
    }


def detect_charsheet_warnings(
    *,
    capabilities: dict[str, Any],
    adapter: str,
    model_name: str | None,
    art_style: str = "",
    canonical_hair_lock: str = "",
    default_wardrobe: str = "",
    accessories: str = "",
    sheet_layout: str = "auto",
    has_reference: bool = False,
) -> list[str]:
    """Return actionable steering warnings for the current Cast Bible + model configuration."""
    warnings: list[str] = []
    family = str(capabilities.get("family") or "unknown")
    sufficiency = str(capabilities.get("sufficiency") or "usable")
    reason = str(capabilities.get("sufficiency_reason") or "").strip()

    if sufficiency == "insufficient" and reason:
        warnings.append(f"Insufficient model for character sheets: {reason}")

    style_low = str(art_style or "").strip().lower()
    if style_low and any(tok in style_low for tok in _MONOCHROME_STYLE_TOKENS):
        trait_blob = " ".join(
            p for p in (canonical_hair_lock, default_wardrobe, accessories) if p
        )
        color_hits = sorted({m.group(0).lower() for m in _COLOR_WORD_RE.finditer(trait_blob)})
        if color_hits:
            warnings.append(
                f"Style conflict: Art Style asks for monochrome ({art_style}), while Identity/Wardrobe "
                f"lists explicit colors ({', '.join(color_hits[:5])}). This causes selective-color / chalk-white skin artifacts."
            )

    if capabilities.get("is_turbo"):
        warnings.append(
            "Turbo / 8-step model (~CFG 1.0): Negative Bans have minimal effect. "
            "Use a CFG-steerable model (NoobAI/Illustrious SDXL, non-turbo Qwen 2.1, or Chroma) for strict negative steering."
        )

    if family == "zimage_charsheet" and sheet_layout in ("auto", "turnaround"):
        warnings.append(
            "Z-Image-Turbo-CharacterDesignSheet can drift outfit colors across views; for complex outfits, "
            "lock a Hero Portrait first and use 'Build 3-View Sheet' on a reference-capable model."
        )

    if str(adapter or "").strip().lower() == "tiiny_ai" and "qwen" in str(model_name or "").lower():
        warnings.append(
            "Uses Tiiny Art Mode (~52% NPU, temporarily swaps writer LLM; expect ~2–3 min per render)."
        )

    if has_reference and not capabilities.get("supports_reference"):
        warnings.append(
            "Selected model does not consume reference images; switch to Qwen Image 2.1, FLUX Kontext/Klein, "
            "or a reference-capable Cloud Image endpoint to steer from an existing sheet."
        )

    return warnings


def _infer_danbooru_subject_tag(canonical_hair_lock: str, name: str, wardrobe: str = "") -> str:
    if is_non_human_subject(name, canonical_hair_lock):
        return "solo, no humans"
    blob = f"{name} {canonical_hair_lock} {wardrobe}".strip()
    if _MALE_RE.search(blob) and not _FEMALE_RE.search(blob):
        return "1boy, solo"
    if _FEMALE_RE.search(blob) and not _MALE_RE.search(blob):
        return "1girl, solo"
    return "solo"


def _join_nonempty(*parts: str, sep: str = ", ") -> str:
    return sep.join(p.strip() for p in parts if p and p.strip())


def _sheet_negative_base() -> str:
    """Strip background-banning tags so studio white/simple background requests never contradict negative tags."""
    drop = {"simple background", "transparent background"}
    tokens = [t.strip() for t in UNIVERSAL_NEGATIVE.split(",") if t.strip()]
    return ", ".join(t for t in tokens if t.lower() not in drop)


def craft_charsheet_prompts(
    *,
    name: str,
    canonical_hair_lock: str = "",
    default_wardrobe: str = "",
    accessories: str = "",
    palette_locks: list[str] | tuple[str, ...] = (),
    negative_hair_bans: list[str] | tuple[str, ...] = (),
    art_style: str = "",
    sheet_notes: str = "",
    family: str = "qwen_image",
    sheet_layout: str = "auto",
    pose_preset: str = "a_pose",
    view_angle: str = "sheet",
    has_reference: bool = False,
    is_wardrobe_override: bool = False,
) -> tuple[str, str]:
    """
    Craft model-family-native positive and negative prompts for character sheets
    (Danbooru tag hierarchy for NoobAI/Illustrious vs structured layout prose for Qwen/FLUX/Cloud).
    """
    clean_name = (name or "the character").strip()
    hair_lock = (canonical_hair_lock or "").strip()
    wardrobe = (default_wardrobe or "").strip()
    acc = (accessories or "").strip()
    style = (art_style or "").strip()
    notes = (sheet_notes or "").strip()
    layout = (sheet_layout or "auto").strip().lower()
    pose = (pose_preset or "a_pose").strip().lower()
    angle = (view_angle or "sheet").strip().lower()
    bans = ", ".join(str(b).strip() for b in (negative_hair_bans or []) if str(b).strip())
    pal_tokens = [str(p).strip() for p in (palette_locks or []) if str(p or "").strip()]
    pal_str = ", ".join(pal_tokens)

    # 1. Danbooru-tag-native SDXL checkpoints (NoobAI / Illustrious)
    non_human = is_non_human_subject(clean_name, hair_lock)
    has_footwear = bool(re.search(r"\b(?:boot|boots|shoe|shoes|sandal|sneaker|heel|slipper)\b", wardrobe, re.IGNORECASE))
    if family in ("noobai", "illustrious"):
        quality = (
            "very awa, masterpiece, best quality, newest, absurdres"
            if family == "noobai"
            else "masterpiece, best quality, very aesthetic, absurdres, newest"
        )
        subj_tag = _infer_danbooru_subject_tag(hair_lock, clean_name, wardrobe)
        if non_human:
            foot_tag = "feet visible, boots visible" if has_footwear else "full body visible, paws visible"
            pose_tags = f"full body, neutral standing pose, {foot_tag}, head to toe, flat studio lighting"
        elif pose == "relaxed_standing":
            pose_tags = (
                "full body, standing, relaxed pose, arms at sides, feet visible, shoes visible, "
                "head to toe, even studio lighting"
            )
        elif pose == "dynamic":
            pose_tags = "full body, standing, expressive pose, feet visible, even studio lighting"
        else:
            pose_tags = (
                "full body, standing, straight-on, neutral pose, a-pose, arms slightly away from sides, "
                "feet visible, shoes visible, head to toe, flat studio lighting"
            )

        if angle == "side":
            view_tags = "side view, profile, facing left, simple background, white background"
        elif angle == "back":
            view_tags = "from behind, back view, rear view, simple background, white background"
        elif layout == "turnaround":
            view_tags = (
                "character sheet, reference sheet, model sheet, turnaround, multiple views, 3views, "
                "front view, side view, back view, same character, identical outfit, "
                "consistent proportions, simple background, white background"
            )
        else:
            view_tags = (
                "character reference, front view, facing viewer, looking at viewer, "
                "simple background, white background"
            )

        existing_danbooru = f"{hair_lock} {wardrobe} {acc} {notes}".lower()
        extra_pal = ", ".join(p for p in pal_tokens if p.lower() not in existing_danbooru)
        pos = _join_nonempty(
            quality,
            subj_tag,
            clean_name,
            hair_lock,
            wardrobe,
            acc,
            extra_pal,
            style,
            notes,
            pose_tags,
            view_tags,
        )

        neg_extras = [
            _sheet_negative_base(),
            bans,
            "cowboy shot, upper body, bust, close-up, cropped legs, cut off feet, kneeling, sitting, lying",
            "dramatic shadows, dark background, text, watermark, signature",
        ]
        if pose in ("a_pose", "relaxed_standing"):
            neg_extras.append("dynamic pose, arm behind head, hand on hip, leaning")
        if layout == "turnaround" and angle == "sheet":
            neg_extras.append(
                "different outfits, outfit change, mismatched clothing, floating heads, "
                "expression sheet, headshot grid, color palette, color swatches, 2girls, multiple characters"
            )
        else:
            neg_extras.append("split screen, multiple views, turnaround, collage")
        neg = _join_nonempty(*neg_extras)
        return pos, neg

    # 2. Dedicated CharacterDesignIZT (Z-Image-Turbo-CharacterDesignSheet)
    details = _join_nonempty(hair_lock, wardrobe, acc, notes) or "distinctive character design"
    palette_clause = f" Locked color palette: {pal_str}." if pal_str else ""
    clean_style = style or "crisp full-color anime illustration"
    if non_human:
        foot_clause = "boots/feet clearly visible" if has_footwear else "full body and paws/base clearly visible"
        pose_prose = f"neutral relaxed standing character reference posture with {foot_clause}"
    elif pose == "relaxed_standing":
        pose_prose = (
            "natural relaxed editorial standing posture with subtle weight shift on one hip, "
            "relaxed shoulders and hands resting naturally or holding at most one single prop "
            "(never duplicating the same prop in both hands, NOT a rigid arms-out A-pose or T-pose), "
            "and feet/shoes clearly visible"
        )
    elif pose == "dynamic":
        pose_prose = "full-body standing character pose holding at most one single prop (never duplicating the same prop in both hands) with feet/shoes visible"
    else:
        pose_prose = (
            "neutral standing A-pose with arms slightly away from the hips, relaxed empty hands or holding at most one single prop "
            "(never duplicating the same prop in both hands), and feet/shoes clearly visible"
        )

    if family == "zimage_charsheet":
        if layout in ("portrait", "square") and angle == "sheet":
            pos = (
                f"CharacterDesignIZT, full-body character reference portrait of {clean_name}, {clean_style}, "
                f"clean solid pure white studio background. Appearance and outfit: {details}.{palette_clause} "
                f"Single centered head-to-toe front view in a {pose_prose}, flat even studio lighting, "
                f"no floating heads, no color swatches, no text, no watermarks."
            )
            neg = _join_nonempty(
                _sheet_negative_base(),
                bans,
                "cropped legs, cowboy shot, upper body, split screen, multiple views, turnaround, collage, text, watermark",
            )
        else:
            pos = (
                f"CharacterDesignIZT, character reference turnaround sheet of {clean_name}, {clean_style}, "
                f"clean solid pure white studio background. Appearance and outfit: {details}.{palette_clause} "
                f"Strictly 3 consistent full-body views arranged horizontally in ONE single clean row at identical height: "
                f"(1) front view, (2) 90-degree side profile view, (3) back view, all in a {pose_prose}, "
                f"100% identical outfit, colors, hair, and proportions across all 3 views. "
                f"SINGLE ROW ONLY — NO second row, NO 2x3 grid, NO duplicate rows, NO floating heads, "
                f"NO expression inset grid, NO color palette swatches, NO outfit variations, no text, no watermarks."
            )
            neg = _join_nonempty(
                _sheet_negative_base(),
                bans,
                "two rows, second row, 2x3 grid, 6 views, duplicate row, floating heads, expression sheet, "
                "headshot grid, color palette, color swatches, outfit change, different outfits, "
                "cropped legs, text, watermark, blurry",
            )
        return pos, neg

    # 3. Natural-language prose models (Qwen 2.1, FLUX Kontext/Klein, Z-Image Base, Cloud Image, SDXL General)
    style_clause = f"Style: {style}." if style else ""
    feet_phrase = (
        ("feet and boots" if has_footwear else "feet and paws")
        if non_human
        else "feet and shoes"
    )

    if has_reference and angle == "side":
        if is_wardrobe_override:
            pos = (
                f"Character costume-variant turnaround view of {clean_name} based on Reference Image 1, clean solid pure white studio background. "
                f"Render a single centered full-body 90-degree side profile view facing left, head-to-toe with {feet_phrase} clearly visible, "
                f"in a {pose_prose}. Preserve identical face, hairstyle, build, proportions, height, and art style from Reference Image 1, "
                f"while COMPLETELY REPLACING the clothing, outfit, and accessories from Reference Image 1 with: {details}.{palette_clause} {style_clause} "
                f"Do NOT copy the old outfit from Reference Image 1. Flat even studio lighting, no cropped limbs, no extra views, no text, no watermarks."
            ).strip()
        else:
            pos = (
                f"Character turnaround view of {clean_name} based on Reference Image 1, clean solid pure white studio background. "
                f"Render a single centered full-body 90-degree side profile view facing left, head-to-toe with {feet_phrase} clearly visible, "
                f"in a {pose_prose}. Maintain 100% identical face, hair, outfit, accessories, colors, proportions, height, and art style "
                f"from Reference Image 1. Details: {details}.{palette_clause} {style_clause} "
                f"Flat even studio lighting, no cropped limbs, no extra views, no text, no watermarks."
            ).strip()
    elif has_reference and angle == "back":
        if is_wardrobe_override:
            pos = (
                f"Character costume-variant turnaround view of {clean_name} based on Reference Image 1, clean solid pure white studio background. "
                f"Render a single centered full-body 180-degree rear back view facing straight away from the camera, head-to-toe with {feet_phrase} clearly visible, "
                f"in a {pose_prose}. Preserve identical hair length and back silhouette, build, proportions, height, and art style from Reference Image 1, "
                f"while COMPLETELY REPLACING the clothing, outfit, and accessories from Reference Image 1 with: {details}.{palette_clause} {style_clause} "
                f"Do NOT copy the old outfit from Reference Image 1. Flat even studio lighting, no cropped limbs, no extra views, no text, no watermarks."
            ).strip()
        else:
            pos = (
                f"Character turnaround view of {clean_name} based on Reference Image 1, clean solid pure white studio background. "
                f"Render a single centered full-body 180-degree rear back view facing straight away from the camera, head-to-toe with {feet_phrase} clearly visible, "
                f"in a {pose_prose}. Maintain 100% identical hair length and back silhouette, outfit back, accessories, colors, proportions, height, and art style "
                f"from Reference Image 1. Details: {details}.{palette_clause} {style_clause} "
                f"Flat even studio lighting, no cropped limbs, no extra views, no text, no watermarks."
            ).strip()
    elif has_reference and layout == "turnaround":
        if is_wardrobe_override:
            pos = (
                f"Character costume-variant turnaround reference sheet of the exact same character {clean_name} from Reference Image 1, "
                f"clean solid pure white studio background. {style_clause} "
                f"Display strictly 3 full-body views arranged horizontally in a single clean row at identical height: "
                f"1) front view, 2) 90-degree side profile view, 3) back view, all in a {pose_prose}. "
                f"Preserve identical face, hairstyle, build, proportions, and art style from Reference Image 1, "
                f"while COMPLETELY REPLACING the clothing, outfit, and accessories from Reference Image 1 with: {details}.{palette_clause} "
                f"Do NOT copy the old outfit from Reference Image 1. NO floating heads, NO expression grid, NO color swatches, no text, no watermarks."
            ).strip()
        else:
            pos = (
                f"Character turnaround reference sheet of the exact same character {clean_name} from Reference Image 1, "
                f"clean solid pure white studio background. {style_clause} "
                f"Display strictly 3 full-body views arranged horizontally in a single clean row at identical height: "
                f"1) front view, 2) 90-degree side profile view, 3) back view, all in a {pose_prose}. "
                f"Keep 100% identical face, hairstyle, outfit, accessories, colors, and proportions across all 3 views. "
                f"Details: {details}.{palette_clause} NO floating heads, NO expression grid, NO color swatches, no text, no watermarks."
            ).strip()
    elif has_reference:
        if is_wardrobe_override:
            pos = (
                f"Full-body character costume-variant portrait of the exact same character {clean_name} from Reference Image 1, "
                f"clean solid pure white studio background. {style_clause} "
                f"Single centered head-to-toe front view in a {pose_prose}, preserving identical face, hairstyle, build, proportions, and art style "
                f"from Reference Image 1, while COMPLETELY REPLACING the clothing, outfit, and accessories from Reference Image 1 with: "
                f"{details}.{palette_clause} Do NOT copy the old outfit from Reference Image 1. Flat even studio lighting, no text, no watermarks."
            ).strip()
        else:
            pos = (
                f"Full-body character reference portrait of the exact same character {clean_name} from Reference Image 1, "
                f"clean solid pure white studio background. {style_clause} "
                f"Single centered head-to-toe front view in a {pose_prose}, preserving identical face, hair, outfit, and style "
                f"from Reference Image 1. Details: {details}.{palette_clause} Flat even studio lighting, no text, no watermarks."
            ).strip()
    elif layout == "turnaround":
        pos = (
            f"Professional character turnaround model sheet of {clean_name}, clean solid pure white studio background. "
            f"{style_clause} Appearance and outfit: {details}.{palette_clause} "
            f"Display strictly 3 full-body views arranged horizontally in a clean row at identical height: "
            f"1) front view, 2) 90-degree side profile view, 3) back view, all in a {pose_prose} with generous margin above head and below {feet_phrase}. "
            f"100% identical face, hair, outfit, accessories, colors, and proportions across every view. "
            f"Flat even studio lighting, NO floating heads, NO expression insets, NO color swatches, no text, no watermarks."
        ).strip()
    else:
        pos = (
            f"Full-body character reference sheet portrait of {clean_name}, clean solid pure white studio background. "
            f"{style_clause} Appearance and outfit: {details}.{palette_clause} "
            f"Single centered head-to-toe front view facing straight toward the camera in a {pose_prose}, "
            f"with full legs and {feet_phrase} completely visible inside the frame and clean white margin above the head and below the feet. "
            f"Flat even studio lighting, no cropped limbs, no dark shadows, no text, no watermarks."
        ).strip()

    neg_parts = [
        _sheet_negative_base(),
        bans,
        "cropped legs, cut off feet, upper body only, close-up, cowboy shot, kneeling, sitting, dark background, heavy shadows, duplicate prop, two identical props held in both hands, text, watermark, signature",
    ]
    if pose in ("a_pose", "relaxed_standing"):
        neg_parts.append("dynamic pose, arm behind head, hand on hip, pinup pose")
    if layout == "turnaround" and angle == "sheet":
        neg_parts.append(
            "different outfits, outfit change, floating heads, expression sheet, headshot grid, color palette, color swatches"
        )
    else:
        neg_parts.append("split screen, multiple views, turnaround, collage")
    return pos, _join_nonempty(*neg_parts)


def _draw_pose_skeleton(
    draw: ImageDraw.ImageDraw,
    pts: dict[int, tuple[float, float]],
    *,
    width: int,
    height: int,
    limb_w: int,
    kp_r: int,
) -> None:
    px = {k: (x * width, y * height) for k, (x, y) in pts.items()}
    for a, b, color in _OPENPOSE_LIMBS:
        if a in px and b in px:
            draw.line([px[a], px[b]], fill=color, width=limb_w)
    for idx, (x, y) in px.items():
        color = _OPENPOSE_KP_COLORS[idx % len(_OPENPOSE_KP_COLORS)]
        draw.ellipse([x - kp_r, y - kp_r, x + kp_r, y + kp_r], fill=color)


def _front_or_back_keypoints(
    cx: float,
    *,
    scale_x: float,
    pose_preset: str,
    include_face: bool,
) -> dict[int, tuple[float, float]]:
    arm_spread = 0.085 * scale_x if pose_preset == "a_pose" else 0.048 * scale_x
    wrist_spread = 0.125 * scale_x if pose_preset == "a_pose" else 0.062 * scale_x
    sh_w = 0.072 * scale_x
    hip_w = 0.045 * scale_x

    pts: dict[int, tuple[float, float]] = {
        1: (cx, 0.21),
        2: (cx - sh_w, 0.23),
        3: (cx - sh_w - arm_spread * 0.55, 0.36),
        4: (cx - sh_w - wrist_spread, 0.49),
        5: (cx + sh_w, 0.23),
        6: (cx + sh_w + arm_spread * 0.55, 0.36),
        7: (cx + sh_w + wrist_spread, 0.49),
        8: (cx - hip_w, 0.50),
        9: (cx - hip_w * 0.95, 0.69),
        10: (cx - hip_w * 0.95, 0.88),
        11: (cx + hip_w, 0.50),
        12: (cx + hip_w * 0.95, 0.69),
        13: (cx + hip_w * 0.95, 0.88),
    }
    if include_face:
        pts.update(
            {
                0: (cx, 0.145),
                14: (cx - 0.016 * scale_x, 0.132),
                15: (cx + 0.016 * scale_x, 0.132),
                16: (cx - 0.032 * scale_x, 0.142),
                17: (cx + 0.032 * scale_x, 0.142),
            }
        )
    else:
        pts.update(
            {
                16: (cx - 0.032 * scale_x, 0.142),
                17: (cx + 0.032 * scale_x, 0.142),
            }
        )
    return pts


def _side_profile_keypoints(cx: float, *, scale_x: float) -> dict[int, tuple[float, float]]:
    return {
        0: (cx - 0.028 * scale_x, 0.145),
        14: (cx - 0.022 * scale_x, 0.132),
        16: (cx + 0.005 * scale_x, 0.142),
        1: (cx, 0.21),
        2: (cx, 0.23),
        3: (cx + 0.008 * scale_x, 0.36),
        4: (cx - 0.012 * scale_x, 0.49),
        5: (cx + 0.004 * scale_x, 0.23),
        6: (cx + 0.012 * scale_x, 0.36),
        7: (cx - 0.008 * scale_x, 0.49),
        8: (cx, 0.50),
        9: (cx - 0.004 * scale_x, 0.69),
        10: (cx, 0.88),
        11: (cx + 0.006 * scale_x, 0.50),
        12: (cx + 0.002 * scale_x, 0.69),
        13: (cx + 0.006 * scale_x, 0.88),
    }


def render_openpose_sheet_guide(
    out_path: Path,
    *,
    width: int,
    height: int,
    layout: str = "portrait",
    pose_preset: str = "a_pose",
) -> Path:
    """
    Generate a deterministic COCO-18 OpenPose skeleton image for ControlNet Pose conditioning
    (either a single centered full-body pose or 3 equal-height Front / Side / Back skeletons).
    """
    im = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(im)
    limb_w = max(4, min(width, height) // 130)
    kp_r = max(4, limb_w + 1)

    layout_low = str(layout or "portrait").strip().lower()
    pose_low = str(pose_preset or "a_pose").strip().lower()

    if layout_low == "turnaround":
        _draw_pose_skeleton(
            draw,
            _front_or_back_keypoints(0.18, scale_x=0.68, pose_preset=pose_low, include_face=True),
            width=width,
            height=height,
            limb_w=limb_w,
            kp_r=kp_r,
        )
        _draw_pose_skeleton(
            draw,
            _side_profile_keypoints(0.50, scale_x=0.72),
            width=width,
            height=height,
            limb_w=limb_w,
            kp_r=kp_r,
        )
        _draw_pose_skeleton(
            draw,
            _front_or_back_keypoints(0.82, scale_x=0.68, pose_preset=pose_low, include_face=False),
            width=width,
            height=height,
            limb_w=limb_w,
            kp_r=kp_r,
        )
    else:
        aspect_scale = max(0.65, min(1.35, float(height) / float(max(1, width))))
        _draw_pose_skeleton(
            draw,
            _front_or_back_keypoints(
                0.50,
                scale_x=aspect_scale,
                pose_preset=pose_low,
                include_face=True,
            ),
            width=width,
            height=height,
            limb_w=limb_w,
            kp_r=kp_r,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path


def _normalize_studio_white_border(
    rgb: Image.Image,
    *,
    threshold: int = 240,
    max_chroma: int = 16,
) -> Image.Image:
    """Flood-normalize border-connected near-white background pixels to pure #ffffff."""
    arr = np.array(rgb.convert("RGB"), dtype=np.uint8, copy=True)
    if arr.size == 0:
        return rgb
    c_min = arr.min(axis=2)
    c_max = arr.max(axis=2)
    near_white = ((c_min >= threshold) & ((c_max - c_min) <= max_chroma)).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(near_white, connectivity=4)
    if num_labels <= 1:
        return rgb
    border_labels = np.unique(
        np.concatenate(
            [
                labels[0, :],
                labels[-1, :],
                labels[:, 0],
                labels[:, -1],
            ]
        )
    )
    border_labels = border_labels[border_labels > 0]
    if border_labels.size == 0:
        return rgb
    mask = np.isin(labels, border_labels)
    arr[mask] = 255
    return Image.fromarray(arr, mode="RGB")


def stitch_turnaround_sheet(
    front_path: Path,
    side_path: Path,
    back_path: Path,
    out_path: Path,
    *,
    character_name: str = "",
    canvas_size: tuple[int, int] = (1920, 1024),
) -> Path:
    """
    Deterministically stitch Front, Side, and Back character views into a single
    clean white-studio 3-view turnaround sheet (`1920x1024` 64px-aligned RGB PNG).
    """
    cw, ch = int(canvas_size[0]), int(canvas_size[1])
    sheet = Image.new("RGB", (cw, ch), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    top_margin = 44 if character_name.strip() else 24
    bottom_margin = 44
    slot_w = cw // 3
    pad_x = 16
    target_w = max(64, slot_w - pad_x * 2)
    target_h = max(64, ch - top_margin - bottom_margin)

    if character_name.strip():
        draw.text((24, 14), f"{character_name.strip().upper()}  -  MODEL TURNAROUND", fill=(45, 50, 60))

    labels = ("FRONT", "SIDE", "BACK")
    for idx, (view_path, label) in enumerate(zip((front_path, side_path, back_path), labels, strict=True)):
        col_x0 = idx * slot_w
        if idx > 0:
            draw.line([(col_x0, top_margin), (col_x0, ch - bottom_margin)], fill=(230, 232, 236), width=2)
        with Image.open(view_path) as raw_im:
            rgb = _normalize_studio_white_border(raw_im.convert("RGB"))
            fitted = ImageOps.contain(rgb, (target_w, target_h), method=Image.Resampling.LANCZOS)
        paste_x = col_x0 + (slot_w - fitted.width) // 2
        paste_y = top_margin + (target_h - fitted.height) // 2
        sheet.paste(fitted, (paste_x, paste_y))
        draw.text((col_x0 + slot_w // 2 - 18, ch - 28), label, fill=(90, 96, 110))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")
    return out_path
