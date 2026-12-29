"""Canonical comic/manga SFX lexicon, mood blacklist, spellfix map, and normalizer."""

from __future__ import annotations

import re

_SFX_PAREN_QUALIFIER_RE = re.compile(r"\s*\([^)]{1,40}\)")
_MD_BOLD_RE = re.compile(r"(?<!\*)\*\*(?!\s)([^\s*](?:[^*\n]*?[^\s*])?)\*\*(?!\*)")
_MD_ITALIC_STAR_RE = re.compile(r"(?<![\w*])\*(?!\s)([^\s*](?:[^*\n]*?[^\s*])?)\*(?![\w*])")
_MD_BOLD_UNDER_RE = re.compile(r"(?<![\w_])__(?!\s)([^\s_](?:[^_\n]*?[^\s_])?)__(?![\w_])")
_MD_ITALIC_UNDER_RE = re.compile(r"(?<![\w_])_(?!\s)([^\s_](?:[^_\n]*?[^\s_])?)_(?![\w_])")
_TRAILING_PUNCT_RE = re.compile(r"[!?.~…\"']+$")
_LEADING_PUNCT_RE = re.compile(r"^[!?.~…\"']+")

CANONICAL_SFX_LEXICON: frozenset[str] = frozenset(
    {
        # Impacts, hits, collisions
        "BAM",
        "BANG",
        "BASH",
        "BLAM",
        "BONK",
        "CLACK",
        "CLANK",
        "CLAP",
        "CLANG",
        "CLASH",
        "CLATTER",
        "CLINK",
        "CLONK",
        "CLUNK",
        "CRACK",
        "CRACKLE",
        "CRASH",
        "CRUNCH",
        "KA-BOOM",
        "KABOOM",
        "KRA-KOOM",
        "KRAKOOM",
        "KNOCK",
        "POW",
        "SLAM",
        "SLAP",
        "SMACK",
        "SMASH",
        "SNAP",
        "SPLAT",
        "THOCK",
        "THUD",
        "THUMP",
        "THWACK",
        "WHACK",
        "WHAM",
        "ZAP",
        "BIFF",
        "BLAST",
        "KICK",
        "PUNCH",
        "STOMP",
        "ZOK",
        # Motion, wind, speed
        "DASH",
        "FLAP",
        "FLICK",
        "FLUTTER",
        "FSHH",
        "FWOOSH",
        "GUST",
        "PARRY",
        "SLASH",
        "SLICE",
        "SWING",
        "SWISH",
        "SWOOSH",
        "VROOM",
        "WHEE",
        "WHIR",
        "WHIRR",
        "WHISH",
        "WHIZ",
        "WHIZZ",
        "WHOOSH",
        "ZING",
        "ZIP",
        "ZOOM",
        # Destruction, breaking
        "BOOM",
        "BREAK",
        "CRUMPLE",
        "POP",
        "RIP",
        "SHATTER",
        "SHRED",
        "SPLINTER",
        "SPLIT",
        "TEAR",
        # Doors, mechanisms, objects
        "BEEP",
        "BUZZ",
        "CLICK",
        "CREAK",
        "DING",
        "DONG",
        "GROAN",
        "GRIND",
        "HUM",
        "JANGLE",
        "JINGLE",
        "LOCK",
        "MARCH",
        "RATTLE",
        "RING",
        "SCRAPE",
        "SCRATCH",
        "SCREECH",
        "SHRIEK",
        "SHUFFLE",
        "SQUEAK",
        "SQUEAL",
        "STEP",
        "TICK",
        "TINK",
        "TOCK",
        "TRUDGE",
        "TWANG",
        "CLOP",
        # Liquids, fire, weather, nature
        "BUBBLE",
        "DRIP",
        "DROP",
        "FIZZ",
        "FIZZLE",
        "GUSH",
        "HISS",
        "PATTER",
        "PLOP",
        "POUR",
        "ROAR",
        "RUMBLE",
        "RUSTLE",
        "SCORCH",
        "SIZZLE",
        "SPLASH",
        "SPLISH",
        "SPLOSH",
        "SQUELCH",
        "SQUISH",
        "THUNDER",
        # Vocals, reactions, sharp breath
        "AARGH",
        "ACK",
        "AGH",
        "AHH",
        "BARK",
        "CHOMP",
        "COUGH",
        "GASP",
        "GROWL",
        "GRUNT",
        "GULP",
        "HACK",
        "HEH",
        "HMPH",
        "HUFF",
        "MUNCH",
        "PANT",
        "PEEP",
        "PUFF",
        "SHH",
        "SHHH",
        "SIGH",
        "SNARL",
        "SNICKER",
        "SNIFF",
        "SNORT",
        "SOB",
        "TCH",
        "TSK",
        "UGH",
        "WHOA",
        "YAWN",
        "YELP",
        # Tech, energy, chimes, magic, crowd
        "APPLAUSE",
        "ARCANE",
        "BLIP",
        "BRAVO",
        "CHANT",
        "CHEER",
        "CHIME",
        "CONJURE",
        "CROWD",
        "GLINT",
        "GONG",
        "KZZZT",
        "MYSTIC",
        "OVATION",
        "PING",
        "PORTAL",
        "PULSE",
        "RADAR",
        "SHIMMER",
        "SHING",
        "SONAR",
        "SPARKLE",
        "SPELL",
        "SURGE",
        "TELEPORT",
        "VWOOOM",
        "WARP",
        "ZZZT",
    }
)

SFX_MOOD_BLACKLIST: frozenset[str] = frozenset(
    {
        "WARMTH",
        "SILENCE",
        "FEAR",
        "GLOW",
        "BIRDS",
        "FLASH",
        "TENSION",
        "LOVE",
        "SORROW",
        "ANGER",
        "HOPE",
        "DREAD",
        "PEACE",
        "GLOOM",
        "MYSTERY",
        "AURA",
        "BLUSH",
        "STARE",
    }
)

SFX_SPELLFIX_MAP: dict[str, str] = {
    "KRAKCK": "CRACK",
    "KRACK": "CRACK",
    "CRACKK": "CRACK",
    "CREEEK": "CREAK",
    "CREEEAK": "CREAK",
    "CREEAK": "CREAK",
    "CREAKK": "CREAK",
    "WHOOOOSH": "WHOOSH",
    "WHOOOSH": "WHOOSH",
    "WHSOSH": "WHOOSH",
    "WHOSH": "WHOOSH",
    "WHOOSHH": "WHOOSH",
    "THUDD": "THUD",
    "THUDDD": "THUD",
    "SHATER": "SHATTER",
    "SHATERR": "SHATTER",
    "SHATTERR": "SHATTER",
    "BOOOOM": "BOOM",
    "BOOOM": "BOOM",
    "BOOMM": "BOOM",
    "KABOOOM": "KABOOM",
    "BZZZT": "BUZZ",
    "BZZT": "BUZZ",
    "KRASH": "CRASH",
    "CRASSH": "CRASH",
    "CRASHH": "CRASH",
    "SPLSH": "SPLASH",
    "SPLASHH": "SPLASH",
    "CLANKK": "CLANK",
    "SNAPP": "SNAP",
    "CRUNCHH": "CRUNCH",
    "WHAMMM": "WHAM",
    "WHAMM": "WHAM",
    "SLAMM": "SLAM",
    "BANGG": "BANG",
    "SWOOOSH": "SWOOSH",
    "SWISSH": "SWISH",
    "SWISHH": "SWISH",
    "CLIK": "CLICK",
    "CLICKK": "CLICK",
    "FIZZZ": "FIZZ",
    "HISSS": "HISS",
    "ZAPP": "ZAP",
    "ZAPPP": "ZAP",
    "ROARR": "ROAR",
    "RUMBLEE": "RUMBLE",
    "SCRATCHH": "SCRATCH",
    "SCREECHH": "SCREECH",
    "THUMPP": "THUMP",
    "CLATTERR": "CLATTER",
    "SIZZLEE": "SIZZLE",
}


def _sanitize_sfx_chars(text: str) -> str:
    cleaned = (
        str(text or "")
        .replace("♥", "!")
        .replace("♡", "!")
        .replace("—", " -- ")
        .replace("–", "-")
        .replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
        .replace("…", "...")
    )
    cleaned = _MD_BOLD_RE.sub(r"\1", cleaned)
    cleaned = _MD_ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _MD_BOLD_UNDER_RE.sub(r"\1", cleaned)
    cleaned = _MD_ITALIC_UNDER_RE.sub(r"\1", cleaned)
    return cleaned


def normalize_sfx_text(text: str) -> str:
    """Strip parenthetical descriptors like '(wind)' and markdown, returning uppercase SFX."""
    cleaned = _SFX_PAREN_QUALIFIER_RE.sub("", _sanitize_sfx_chars(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip("*").strip().upper()
    return cleaned


def _strip_edge_punct(token: str) -> str:
    return _TRAILING_PUNCT_RE.sub("", _LEADING_PUNCT_RE.sub("", token)).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _repetition_candidates(core: str) -> list[str]:
    """Generate deterministic collapsed-letter candidates for elongated SFX spellings."""
    cands: list[str] = []
    for cand in (
        re.sub(r"(.)\1{2,}", r"\1\1", core),
        re.sub(r"(.)\1{2,}", r"\1", core),
        re.sub(r"(.)\1+$", r"\1", core),
        re.sub(r"(.)\1+", r"\1", core),
    ):
        if cand and cand not in cands:
            cands.append(cand)

    # Also expand each multi-letter run into {1, 2} choices (capped at 4 runs -> 16 variants)
    runs = list(re.finditer(r"(.)\1+", core))
    if 1 <= len(runs) <= 4:
        variants = [""]
        pos = 0
        for m in runs:
            prefix = core[pos : m.start()]
            ch = m.group(1)
            next_variants: list[str] = []
            for base in variants:
                next_variants.append(base + prefix + ch * 2)
                next_variants.append(base + prefix + ch)
            variants = next_variants
            pos = m.end()
        tail = core[pos:]
        for base in variants:
            cand = base + tail
            if cand and cand not in cands:
                cands.append(cand)
    return cands


def _suggest_single_token(core: str) -> str | None:
    if not core or not core.isascii():
        return None
    if core in SFX_MOOD_BLACKLIST:
        return None
    if core in CANONICAL_SFX_LEXICON:
        return core
    if core in SFX_SPELLFIX_MAP:
        mapped = SFX_SPELLFIX_MAP[core]
        return None if mapped in SFX_MOOD_BLACKLIST else mapped

    for cand in _repetition_candidates(core):
        if cand in SFX_MOOD_BLACKLIST:
            return None
        if cand in CANONICAL_SFX_LEXICON:
            return cand
        if cand in SFX_SPELLFIX_MAP:
            mapped = SFX_SPELLFIX_MAP[cand]
            return None if mapped in SFX_MOOD_BLACKLIST else mapped

    # Edit-distance fallback for genuine single-word SFX typos
    if len(core) >= 4 and core.isalpha():
        max_dist = 1 if len(core) <= 5 else 2
        best_word: str | None = None
        best_rank: tuple[int, int, int, str] | None = None
        for lex in CANONICAL_SFX_LEXICON:
            if not lex.isalpha():
                continue
            if abs(len(lex) - len(core)) > max_dist:
                continue
            dist = _levenshtein(core, lex)
            if dist <= max_dist:
                same_first = 0 if lex[0] == core[0] else 1
                rank = (dist, same_first, abs(len(lex) - len(core)), lex)
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_word = lex
        if best_word is not None:
            return best_word
    return None


def is_canonical_sfx(text: str) -> bool:
    """Return True iff `text` normalizes to one or more canonical comic SFX tokens."""
    norm = normalize_sfx_text(text)
    core = _strip_edge_punct(norm)
    if not core or not core.isascii():
        return False
    if core in SFX_MOOD_BLACKLIST:
        return False
    if core in CANONICAL_SFX_LEXICON:
        return True
    parts = [_strip_edge_punct(p) for p in re.split(r"[\s/]+", core) if _strip_edge_punct(p)]
    if not parts:
        return False
    return all(part not in SFX_MOOD_BLACKLIST and part in CANONICAL_SFX_LEXICON for part in parts)


def suggest_canonical_sfx(text: str) -> str | None:
    """Return the canonical SFX spelling for `text` (fixing typos/elongations), or None."""
    norm = normalize_sfx_text(text)
    core = _strip_edge_punct(norm)
    if not core or not core.isascii():
        return None
    if core in SFX_MOOD_BLACKLIST:
        return None
    direct = _suggest_single_token(core)
    if direct is not None:
        return direct
    parts = [_strip_edge_punct(p) for p in re.split(r"[\s/]+", core) if _strip_edge_punct(p)]
    if len(parts) > 1:
        fixed_parts: list[str] = []
        for part in parts:
            fixed = _suggest_single_token(part)
            if fixed is None:
                return None
            fixed_parts.append(fixed)
        return " ".join(fixed_parts)
    return None
