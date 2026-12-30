"""Deterministic pre-render script & prompt lint gate (R4)."""

from __future__ import annotations

import re
import statistics
from typing import Any, Literal

from panelpress.charsheet_kit import extract_hair_and_palette_locks
from panelpress.models import (
    ProjectState,
    ScriptLintIssue,
    ScriptLintReport,
    Slot,
    WaivedScriptLintIssue,
)
from panelpress.sfx_lexicon import (
    CANONICAL_SFX_LEXICON,
    SFX_MOOD_BLACKLIST,
    SFX_SPELLFIX_MAP,
    is_canonical_sfx,
    normalize_sfx_text,
    suggest_canonical_sfx,
)
from panelpress.waivers import NON_WAIVABLE_LINT_CODES, find_waiver

__all__ = [
    "CANONICAL_SFX_LEXICON",
    "SFX_MOOD_BLACKLIST",
    "SFX_SPELLFIX_MAP",
    "SLOP_LINT_CODES",
    "ScriptLintError",
    "audit_dialogue_slop",
    "is_canonical_sfx",
    "lint_project_script",
    "normalize_sfx_text",
    "suggest_canonical_sfx",
]


class ScriptLintError(ValueError):
    """Raised when strict pre-render script lint finds blocking issues (maps to HTTP 422)."""

    def __init__(self, message: str, *, report: ScriptLintReport | None = None) -> None:
        super().__init__(message)
        self.report = report


_ASCII_PUNCT_MAP: dict[str, str] = {
    "\u2014": " -- ",  # em-dash —
    "\u2013": "-",     # en-dash –
    "\u2015": "--",    # horizontal bar ―
    "\u201c": '"',     # left double curly quote “
    "\u201d": '"',     # right double curly quote ”
    "\u201e": '"',     # double low-9 quote „
    "\u2018": "'",     # left single curly quote ‘
    "\u2019": "'",     # right single curly quote ’
    "\u201a": "'",     # single low-9 quote ‚
    "\u2026": "...",   # ellipsis …
    "\u2665": "!",     # black heart ♥
    "\u2661": "!",     # white heart ♡
    "\u2764": "!",     # heavy black heart ❤
    "\u2765": "!",     # rotated heart ❥
    "\u00a0": " ",     # non-breaking space
    "\u200b": "",      # zero-width space
    "\u200c": "",      # zero-width non-joiner
    "\u200d": "",      # zero-width joiner
    "\ufeff": "",      # BOM
    "\u2022": "*",     # bullet •
    "\u00b7": "-",     # middle dot ·
    "\u2032": "'",     # prime ′
    "\u2033": '"',     # double prime ″
    "\u00d7": "x",     # multiplication ×
}

_BENIGN_TYPOGRAPHY_CHARS: frozenset[str] = frozenset(
    {
        "\u2014",
        "\u2013",
        "\u2015",
        "\u201c",
        "\u201d",
        "\u201e",
        "\u2018",
        "\u2019",
        "\u201a",
        "\u2026",
        "\u00a0",
        "\u200b",
        "\u200c",
        "\u200d",
        "\ufeff",
        "\u2022",
        "\u00b7",
        "\u2032",
        "\u2033",
        "\u00d7",
    }
)

_STRAY_DECORATIVE_SYMBOLS_RE = re.compile(r"[★☆♪♫♬✦✧➜→←↑↓◆◇■□●○※]+")

_ACTION_CUE_RE = re.compile(
    r"\b(?:slash|punch|kick|crash|slam|dash|jump|run|explode|shatter|strike|hit|dodge|"
    r"blast|swing|leap|fall|break|shoot|fire|impact|collision|smash|roar|thunder|spark)\b",
    re.IGNORECASE,
)

# Visual-metaphor literalism traps & layout meta-words in image prompt chunks
_VISUAL_METAPHOR_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"\bespresso\s+spill\b", re.IGNORECASE),
        "knocked-over dark coffee cup stain",
        "espresso spill",
    ),
    (
        re.compile(r"\bbutterflies\s+in\s+(?:(?:her|his|their|my|the)\s+)?stomach\b", re.IGNORECASE),
        "nervous tense expression",
        "butterflies in stomach",
    ),
    (
        re.compile(r"\bheart\s+in\s+(?:(?:her|his|their|my|the)\s+)?throat\b", re.IGNORECASE),
        "startled breathless expression",
        "heart in throat",
    ),
    (
        re.compile(r"\bsheepish(?:ly)?\b", re.IGNORECASE),
        "shy embarrassed expression",
        "sheepish",
    ),
    (
        re.compile(r"\bcold\s+feet\b", re.IGNORECASE),
        "hesitant nervous posture",
        "cold feet",
    ),
    (
        re.compile(r"\braining\s+cats\s+and\s+dogs\b", re.IGNORECASE),
        "torrential heavy downpour",
        "raining cats and dogs",
    ),
    (
        re.compile(r"\bcrocodile\s+tears\b", re.IGNORECASE),
        "insincere fake crying",
        "crocodile tears",
    ),
    (
        re.compile(r"\bspill(?:ing)?\s+the\s+beans\b", re.IGNORECASE),
        "blurting out a secret",
        "spill the beans",
    ),
    (
        re.compile(r"\bpiece\s+of\s+cake\b", re.IGNORECASE),
        "effortless confident smile",
        "piece of cake",
    ),
    (
        re.compile(r"\b(?:on\s+)?cloud\s+nine\b", re.IGNORECASE),
        "overjoyed radiant smile",
        "cloud nine",
    ),
)

_LAYOUT_META_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bstacked\s+close[- ]?up\s+insets?\b", re.IGNORECASE), "stacked close-up inset"),
    (re.compile(r"\bpanel\s+insets?\b", re.IGNORECASE), "panel inset"),
    (re.compile(r"\bspeech\s+bubbles?\b", re.IGNORECASE), "speech bubble"),
    (re.compile(r"\bthought[- ]balloons?\b", re.IGNORECASE), "thought-balloon"),
    (re.compile(r"\bdiptychs?\b", re.IGNORECASE), "diptych"),
    (re.compile(r"\bsplit[- ]screens?\b", re.IGNORECASE), "split-screen"),
)


def _clean_punctuation_to_ascii(text: str) -> str:
    out = str(text or "")
    for src, dst in _ASCII_PUNCT_MAP.items():
        if src in out:
            out = out.replace(src, dst)
    out = _STRAY_DECORATIVE_SYMBOLS_RE.sub(" ", out)
    out = re.sub(r" {2,}", " ", out).strip()
    return out


def _tidy_cleaned_chunk(text: str) -> str:
    cleaned = re.sub(r"\s*,\s*,+", ", ", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip(" ,")


def _lint_ascii_field(
    value: str,
    *,
    location: str,
    auto_clean: bool,
    require_nonempty: bool,
    issues: list[ScriptLintIssue],
) -> str:
    raw = str(value or "")
    if not raw or raw.isascii():
        return raw

    if not auto_clean:
        non_ascii_chars = [ch for ch in raw if ord(ch) > 127]
        only_benign_punct = bool(non_ascii_chars) and all(
            ch in _BENIGN_TYPOGRAPHY_CHARS for ch in non_ascii_chars
        )
        issues.append(
            ScriptLintIssue(
                code="non_ascii_leak",
                severity="warning" if only_benign_punct else "blocking",
                location=location,
                message=(
                    f"Typographic non-ASCII punctuation detected at {location}."
                    if only_benign_punct
                    else f"Non-ASCII characters detected at {location}."
                ),
                auto_cleaned=False,
                before=raw,
                after=None,
            )
        )
        return raw

    cleaned = _clean_punctuation_to_ascii(raw)
    if cleaned.isascii() and (not require_nonempty or bool(cleaned.strip())):
        issues.append(
            ScriptLintIssue(
                code="non_ascii_leak",
                severity="cleaned",
                location=location,
                message=f"Normalized non-ASCII punctuation/symbols to ASCII at {location}.",
                auto_cleaned=True,
                before=raw,
                after=cleaned,
            )
        )
        return cleaned

    issues.append(
        ScriptLintIssue(
            code="non_ascii_leak",
            severity="blocking",
            location=location,
            message=f"Unrecoverable non-ASCII character run detected at {location}.",
            auto_cleaned=False,
            before=raw,
            after=None,
        )
    )
    return raw


def _slot_sfx_priority(slot_order: int, slot: Slot) -> tuple[int, int, int, int]:
    chunks_text = " ".join(c for c in (slot.chunks or []) if c).strip()
    has_action = 1 if _ACTION_CUE_RE.search(chunks_text) else 0
    has_chunks = 1 if chunks_text else 0
    has_content = 1 if (slot.renders or slot.balloons or slot.captions) else 0
    return (has_action, has_chunks, has_content, -slot_order)


_CRAFT_CAMERA_LIGHT_CUE_RE = re.compile(
    r"\b(?:low[- ]angle|high[- ]angle|bird'?s[- ]eye|worm'?s[- ]eye|overhead|over[- ]the[- ]shoulder|"
    r"foreground|silhouette|rim[- ]?lit|backlit|chiaroscuro|shadow|negative space|wide|horizon|"
    r"close[- ]?up|ecu|dutch angle|tilt|aperture|doorway|rain|glow|neon|amber|warm|cool|"
    r"contrast|spotlight|sunlit|dusk|moonlight|candlelight|reflection|depth|blur|framing|profile)\b",
    re.IGNORECASE,
)


def _append_craft_advisories(
    page_number: int,
    ordered_slot_ids: list[str],
    slots_map: dict[str, Slot],
    issues: list[ScriptLintIssue],
) -> None:
    """Append non-blocking craft advisories (shot variety, balloon punchiness, camera/light cues)."""
    consec_scale: str | None = None
    consec_count = 0
    flagged_monotonous = False

    for sid in ordered_slot_ids:
        slot = slots_map[sid]
        panel_loc = slot.panel_id or f"p{page_number}_{sid}"

        # Advisory 1: Overwordy speech balloons (> 22 words)
        for b_idx, bal in enumerate(slot.balloons):
            words = [w for w in str(bal.text or "").split() if w.strip()]
            if len(words) > 22:
                issues.append(
                    ScriptLintIssue(
                        code="overwordy_balloon",
                        severity="warning",
                        location=f"{panel_loc}.balloons[{b_idx}]",
                        message=(
                            f"Speech balloon has {len(words)} words (modern comic median is 6, "
                            f"90th percentile is 13; consider tightening or splitting into subtext beats)."
                        ),
                        auto_cleaned=False,
                        before=bal.text,
                        after=None,
                    )
                )

        # Advisory 2: 3+ consecutive character slots with identical shot_scale
        if slot.panel_type == "character":
            sc = str(slot.shot_scale or "").strip().lower()
            if sc and sc == consec_scale:
                consec_count += 1
                if consec_count >= 3 and not flagged_monotonous:
                    flagged_monotonous = True
                    issues.append(
                        ScriptLintIssue(
                            code="monotonous_shot_scale",
                            severity="warning",
                            location=panel_loc,
                            message=(
                                f"Three or more consecutive character panels on page {page_number} "
                                f"reuse shot_scale={sc!r}. Vary framing (wide / ECU / OTS / low-angle)."
                            ),
                            auto_cleaned=False,
                            before=sc,
                            after=None,
                        )
                    )
            else:
                consec_scale = sc
                consec_count = 1
        else:
            consec_scale = None
            consec_count = 0

        # Advisory 3: Non-inset primary panel lacking camera/depth/lighting cues
        chunks_joined = " ".join(c for c in (slot.chunks or []) if c).strip()
        if (
            chunks_joined
            and "inset" not in str(sid).lower()
            and not _CRAFT_CAMERA_LIGHT_CUE_RE.search(chunks_joined)
        ):
            issues.append(
                ScriptLintIssue(
                    code="flat_visual_direction",
                    severity="warning",
                    location=panel_loc,
                    message=(
                        f"Panel {panel_loc} lacks explicit camera angle, depth plane, or lighting cues "
                        f"(add foreground/background framing or temperature contrast)."
                    ),
                    auto_cleaned=False,
                    before=chunks_joined[:120],
                    after=None,
                )
            )


SLOP_LINT_CODES: frozenset[str] = frozenset(
    {
        "ai_slop_antithesis",
        "ai_slop_cliche",
        "ellipsis_split_balloon",
        "overlong_balloon",
        "narrator_dialogue_leak",
        "redundant_narrator_caption",
        "never_says_violation",
        "low_silent_panel_ratio",
        "voice_homogeneity",
    }
)

_AI_SLOP_ANTITHESIS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"^\s*not\s+[A-Za-z0-9'\- ]{2,28},\s*[A-Z][A-Za-z0-9\-]{1,20}\s*(?:--|\u2014|[.!])",
            re.IGNORECASE,
        ),
        "Not X, [Name] -- Y antithesis crutch",
    ),
    (
        re.compile(
            r"\b(?:it'?s|that'?s|this\s+is)\s+not\s+[^,.!?;]{2,36}\s*(?:--|\u2014|,)\s*(?:it'?s|that'?s)\s+",
            re.IGNORECASE,
        ),
        "It's not X -- it's Y antithesis crutch",
    ),
    (
        re.compile(
            r"\byou\s+think\s+[^,.!?;]{3,40},?\s+but\s+",
            re.IGNORECASE,
        ),
        "You think X, but Y exposition crutch",
    ),
)

_AI_SLOP_CLICHE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\byou\s+dare\b", re.IGNORECASE), "you dare"),
    (re.compile(r"\btoo\s+late,\s*(?:miss|mr|mister|dr|doctor|agent|detective|[A-Z][a-z]+)", re.IGNORECASE), "too late, [name]"),
    (re.compile(r"\benjoy\s+the\s+dark\b", re.IGNORECASE), "enjoy the dark"),
    (re.compile(r"\btime'?s\s+up,\s*[A-Z][a-z]+", re.IGNORECASE), "time's up, [name]"),
    (re.compile(r"\bimpossible(?:\.\.\.|\u2026|!|\s+--|\s+\u2014)", re.IGNORECASE), "impossible...!"),
    (re.compile(r"\blittle\s+did\s+(?:he|she|they)\s+know\b", re.IGNORECASE), "little did they know"),
    (re.compile(r"\bat\s+what\s+cost\b", re.IGNORECASE), "at what cost"),
    (re.compile(r"\bit'?s\s+quiet(?:\.\.\.|\u2026)\s*too\s+quiet\b", re.IGNORECASE), "it's quiet... too quiet"),
    (re.compile(r"\bwe'?ve\s+got\s+company\b", re.IGNORECASE), "we've got company"),
    (re.compile(r"\bnot\s+on\s+my\s+watch\b", re.IGNORECASE), "not on my watch"),
    (re.compile(r"\bthis\s+changes\s+everything\b", re.IGNORECASE), "this changes everything"),
    (re.compile(r"\bthe\s+calm\s+before\s+the\s+storm\b", re.IGNORECASE), "the calm before the storm"),
    (re.compile(r"\bpays?\s+empires?\s+for\b", re.IGNORECASE), "pays empires for"),
    (re.compile(r"\ball\s+according\s+to\s+plan\b", re.IGNORECASE), "all according to plan"),
    (re.compile(r"\bend\s+of\s+the\s+line\b", re.IGNORECASE), "end of the line"),
    (re.compile(r"\byou\s+haven'?t\s+seen\s+anything\s+yet\b", re.IGNORECASE), "you haven't seen anything yet"),
)

_NARRATOR_SPEAKER_PREFIX_RE = re.compile(
    r"^\s*([A-Z][A-Z0-9\-]{1,18}(?:\s+[A-Z][A-Z0-9\-]{1,18})?)\s*:\s+\S"
)


def _match_cast_for_speaker(project: ProjectState, speaker: str) -> Any | None:
    spk = str(speaker or "").strip().lower()
    if not spk:
        return None
    for cid, member in project.cast.items():
        if spk == cid.lower() or spk == (member.name or "").strip().lower():
            return member
    for _cid, member in project.cast.items():
        first = (member.name or "").strip().lower().split(" ", 1)[0]
        if first and spk == first:
            return member
    return None


_SLOP_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "that", "this", "with", "from", "have", "were", "been", "into",
        "your", "their", "they", "them", "then", "than", "when", "what", "where", "here",
        "there", "will", "would", "could", "should", "just", "only", "over", "under",
        "about", "after", "before", "while", "still", "never", "always",
    }
)


def _content_word_set(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9']+", str(text or "").lower())
        if len(w) >= 3 and w not in _SLOP_STOPWORDS
    }


def _append_dialogue_slop_issues(
    project: ProjectState,
    issues: list[ScriptLintIssue],
    *,
    strict_slop_gate: bool = False,
    include_extreme_length: bool = True,
) -> None:
    """Detect AI dialogue slop, ellipsis-split balloons, narrator leaks/bloat, and voice homogeneity."""
    from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

    sev: Literal["warning", "blocking"] = "blocking" if strict_slop_gate else "warning"
    interior_total = 0
    interior_silent = 0
    interior_pages = 0
    interior_captions = 0
    speaker_lines: dict[str, list[str]] = {}

    for page in project.pages:
        tpl_id = resolve_template_id(page.template_id)
        is_cover = bool(KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False))
        if not is_cover:
            interior_pages += 1
        ordered_slot_ids = [
            sid for sid in KOMA_TEMPLATES.get(tpl_id, {}).get("slot_ids", []) if sid in page.slots
        ] or sorted(page.slots.keys())

        for sid in ordered_slot_ids:
            slot = page.slots[sid]
            panel_loc = slot.panel_id or f"p{page.page_number}_{sid}"

            if not is_cover:
                interior_total += 1
                if not slot.balloons and not slot.captions:
                    interior_silent += 1
                interior_captions += len(slot.captions)

            slot_balloon_words: set[str] = set()
            for bal_w in slot.balloons:
                slot_balloon_words.update(_content_word_set(bal_w.text))

            # 1. Narrator/caption leaking spoken dialogue ("SPEAKER: ...") or redundant commentary
            for c_idx, cap in enumerate(slot.captions):
                cap_txt = str(cap.text or "").strip()
                m_spk = _NARRATOR_SPEAKER_PREFIX_RE.match(cap_txt)
                if m_spk:
                    prefix_tok = m_spk.group(1).strip().lower()
                    # Ignore legitimate timestamps/labels like "12:00 AM", "ACT I", "NOTE", "LOG"
                    if prefix_tok not in {
                        "log", "note", "file", "case", "date", "time", "loc", "day", "act", "scene", "chapter", "entry",
                    }:
                        issues.append(
                            ScriptLintIssue(
                                code="narrator_dialogue_leak",
                                severity=sev,
                                location=f"{panel_loc}.captions[{c_idx}]",
                                message=(
                                    f"Caption at {panel_loc}.captions[{c_idx}] uses speaker prefix "
                                    f"{m_spk.group(1)!r}; put spoken dialogue in speech balloons, not captions."
                                ),
                                auto_cleaned=False,
                                before=cap_txt,
                                after=None,
                            )
                        )
                        continue

                if not is_cover and cap_txt:
                    cap_words_all = [w for w in cap_txt.split() if w.strip()]
                    cap_content = _content_word_set(cap_txt)
                    overlap = cap_content & slot_balloon_words
                    if len(cap_words_all) > 18:
                        issues.append(
                            ScriptLintIssue(
                                code="redundant_narrator_caption",
                                severity=sev,
                                location=f"{panel_loc}.captions[{c_idx}]",
                                message=(
                                    f"Narrator caption at {panel_loc}.captions[{c_idx}] has {len(cap_words_all)} words "
                                    "(exposition dump); cut or compress to a terse time/place or counterpoint anchor."
                                ),
                                auto_cleaned=False,
                                before=cap_txt,
                                after=None,
                            )
                        )
                    elif (
                        len(overlap) >= 3
                        and cap_content
                        and (len(overlap) / float(len(cap_content))) >= 0.60
                    ):
                        issues.append(
                            ScriptLintIssue(
                                code="redundant_narrator_caption",
                                severity=sev,
                                location=f"{panel_loc}.captions[{c_idx}]",
                                message=(
                                    f"Narrator caption at {panel_loc}.captions[{c_idx}] repeats spoken dialogue in the same panel; "
                                    "delete redundant commentary and let the speech + art carry the beat."
                                ),
                                auto_cleaned=False,
                                before=cap_txt,
                                after=None,
                            )
                        )

            # 2. Speech balloon slop checks
            for b_idx, bal in enumerate(slot.balloons):
                txt = str(bal.text or "").strip()
                if not txt:
                    continue
                loc = f"{panel_loc}.balloons[{b_idx}]"
                spk_key = str(bal.speaker or "Character").strip().lower()
                speaker_lines.setdefault(spk_key, []).append(txt)

                # 2a. Antithesis crutch
                for pat, label in _AI_SLOP_ANTITHESIS_PATTERNS:
                    if pat.search(txt):
                        issues.append(
                            ScriptLintIssue(
                                code="ai_slop_antithesis",
                                severity=sev,
                                location=loc,
                                message=f"Detected AI antithesis crutch ({label}) at {loc}; rewrite with direct subtext.",
                                auto_cleaned=False,
                                before=txt,
                                after=None,
                            )
                        )
                        break

                # 2b. Cartoon / AI cliché
                for pat, label in _AI_SLOP_CLICHE_PATTERNS:
                    if pat.search(txt):
                        issues.append(
                            ScriptLintIssue(
                                code="ai_slop_cliche",
                                severity=sev,
                                location=loc,
                                message=f"Detected stock cartoon/AI cliche ({label!r}) at {loc}; replace with grounded character-specific phrasing.",
                                auto_cleaned=False,
                                before=txt,
                                after=None,
                            )
                        )
                        break

                # 2c. Overlong balloon (>= 15 words; avoid duplicating >22 in non-strict lint_project_script)
                words = [w for w in txt.split() if w.strip()]
                if len(words) >= 15 and (include_extreme_length or strict_slop_gate or len(words) <= 22):
                    issues.append(
                        ScriptLintIssue(
                            code="overlong_balloon",
                            severity=sev,
                            location=loc,
                            message=(
                                f"Speech balloon has {len(words)} words (real comic p90 is 13, median is 6); "
                                "trim exposition or let facial acting carry the subtext."
                            ),
                            auto_cleaned=False,
                            before=txt,
                            after=None,
                        )
                    )

                # 2d. Ellipsis-split double balloon by same speaker in same slot
                if b_idx > 0:
                    prev_bal = slot.balloons[b_idx - 1]
                    prev_txt = str(prev_bal.text or "").strip()
                    same_spk = (
                        str(prev_bal.speaker or "").strip().lower()
                        == str(bal.speaker or "").strip().lower()
                    )
                    if (
                        same_spk
                        and (prev_txt.endswith("...") or prev_txt.endswith("\u2026"))
                        and (txt.startswith("...") or txt.startswith("\u2026"))
                    ):
                        issues.append(
                            ScriptLintIssue(
                                code="ellipsis_split_balloon",
                                severity=sev,
                                location=loc,
                                message=(
                                    f"Consecutive balloons by {bal.speaker!r} split a single sentence with '...' at {loc}; "
                                    "tighten into one crisp line or move the turn to the next panel."
                                ),
                                auto_cleaned=False,
                                before=f"{prev_txt} / {txt}",
                                after=None,
                            )
                        )

                # 2e. Cast Voice Fingerprint never_says enforcement
                member = _match_cast_for_speaker(project, bal.speaker)
                if member is not None and getattr(member, "never_says", None):
                    low_txt = txt.lower()
                    for banned in member.never_says:
                        b_clean = str(banned or "").strip().lower()
                        if b_clean and b_clean in low_txt:
                            issues.append(
                                ScriptLintIssue(
                                    code="never_says_violation",
                                    severity=sev,
                                    location=loc,
                                    message=(
                                        f"{member.name} used forbidden phrase {banned!r} (in cast never_says) at {loc}."
                                    ),
                                    auto_cleaned=False,
                                    before=txt,
                                    after=None,
                                )
                            )
                            break

    # 3. Project-wide silent panel pacing & narrator caption density (multi-page scripts >= 8 interior panels)
    if interior_total >= 8:
        silent_ratio = interior_silent / float(interior_total)
        if silent_ratio < 0.25:
            issues.append(
                ScriptLintIssue(
                    code="low_silent_panel_ratio",
                    severity=sev,
                    location="project",
                    message=(
                        f"Only {interior_silent}/{interior_total} ({silent_ratio * 100:.0f}%) interior panels are wordless "
                        "(target 30-40% silent panels so artwork and reactions breathe)."
                    ),
                    auto_cleaned=False,
                    before=f"{silent_ratio * 100:.1f}%",
                    after=">=30%",
                )
            )
        caption_ratio = interior_captions / float(interior_total)
        if interior_captions > max(3, interior_pages) and caption_ratio > 0.35:
            issues.append(
                ScriptLintIssue(
                    code="redundant_narrator_caption",
                    severity=sev,
                    location="project",
                    message=(
                        f"Issue has {interior_captions} narrator captions across {interior_total} interior panels "
                        f"({caption_ratio * 100:.0f}%); cut redundant voiceover and let visual storytelling breathe."
                    ),
                    auto_cleaned=False,
                    before=f"{interior_captions} captions",
                    after="<=3 concise anchors",
                )
            )

    # 4. Cross-character voice homogeneity check
    active_speakers = {k: v for k, v in speaker_lines.items() if len(v) >= 3}
    if len(active_speakers) >= 2:
        avgs = {
            spk: sum(len(line.split()) for line in lines) / float(len(lines))
            for spk, lines in active_speakers.items()
        }
        q_rates = {
            spk: sum(1 for line in lines if "?" in line) / float(len(lines))
            for spk, lines in active_speakers.items()
        }
        spread_words = max(avgs.values()) - min(avgs.values())
        spread_q = max(q_rates.values()) - min(q_rates.values())
        # Flag only when every speaking character converges to nearly identical long-sentence rhythm
        if spread_words < 1.2 and spread_q < 0.12 and min(avgs.values()) >= 8.5:
            issues.append(
                ScriptLintIssue(
                    code="voice_homogeneity",
                    severity="warning",
                    location="project",
                    message=(
                        f"All {len(active_speakers)} main speakers converge to nearly identical sentence length "
                        f"({min(avgs.values()):.1f}-{max(avgs.values()):.1f} words/balloon); differentiate cast cadences."
                    ),
                    auto_cleaned=False,
                    before=str({k: round(v, 1) for k, v in avgs.items()}),
                    after=None,
                )
            )


def audit_dialogue_slop(project: ProjectState) -> dict[str, Any]:
    """Run the Anti-Slop Dialogue Gate and return structured metrics + flagged issues."""
    from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

    issues: list[ScriptLintIssue] = []
    _append_dialogue_slop_issues(project, issues, strict_slop_gate=False)

    word_counts: list[int] = []
    interior_slots = 0
    silent_slots = 0
    balloon_count = 0
    caption_count = 0
    for page in project.pages:
        tpl_id = resolve_template_id(page.template_id)
        is_cover = bool(KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False))
        for slot in page.slots.values():
            if not is_cover:
                interior_slots += 1
                if not slot.balloons and not slot.captions:
                    silent_slots += 1
            for bal in slot.balloons:
                words = [w for w in str(bal.text or "").split() if w.strip()]
                if words:
                    word_counts.append(len(words))
                    balloon_count += 1
            caption_count += len(slot.captions)

    median_words = float(statistics.median(word_counts)) if word_counts else 0.0
    mean_words = (sum(word_counts) / float(len(word_counts))) if word_counts else 0.0
    silent_pct = (silent_slots * 100.0 / float(interior_slots)) if interior_slots else 0.0

    return {
        "passed": len(issues) == 0,
        "slop_issue_count": len(issues),
        "balloon_count": balloon_count,
        "caption_count": caption_count,
        "interior_slot_count": interior_slots,
        "silent_slot_count": silent_slots,
        "silent_panel_pct": round(silent_pct, 1),
        "median_words_per_balloon": round(median_words, 1),
        "mean_words_per_balloon": round(mean_words, 1),
        "issues": [iss.model_dump(mode="json") for iss in issues],
    }


def lint_project_script(
    project: ProjectState,
    *,
    auto_clean: bool = True,
    strict_slop_gate: bool = False,
) -> ScriptLintReport:
    """
    Run the 5 deterministic R4 pre-render script lint checks across `project`:
      1. Non-ASCII leaks in scene headers, chunks, balloons, captions, and SFX.
      2. Non-canonical / mood-blacklisted SFX normalization or removal.
      3. Per-page SFX cap (<= 2).
      4. Empty `canonical_hair_lock` on `CastMember`s (auto-extract or block).
      5. Literal visual-metaphor hazards & layout meta-words in `slot.chunks[0..3]`.
    """
    issues: list[ScriptLintIssue] = []
    waived: list[WaivedScriptLintIssue] = []
    lint_waivers = [
        w
        for w in project.waivers
        if w.scope == "lint" and w.code not in NON_WAIVABLE_LINT_CODES
    ]

    def _waive(
        code: str,
        *,
        location: str,
        message: str,
        before: str | None,
        after: str | None = None,
        severity: Literal["blocking", "warning", "cleaned"] = "blocking",
        page_number: int | None = None,
        slot_ids: tuple[str, ...] = (),
        texts: tuple[str, ...] = (),
    ) -> bool:
        """Record a waived finding (and return True) when a lint waiver covers it."""
        if not lint_waivers:
            return False
        hit = find_waiver(
            lint_waivers,
            scope="lint",
            code=code,
            page_number=page_number,
            slot_ids=slot_ids,
            texts=(location, message, before, after, *texts),
        )
        if hit is None:
            return False
        waived.append(
            WaivedScriptLintIssue(
                code=code,
                severity=severity,
                location=location,
                message=message,
                auto_cleaned=False,
                before=before,
                after=after,
                waiver_id=hit.id,
            )
        )
        return True

    # 4. Cast canonical_hair_lock check (run early so cast locks are ready)
    for cid, member in project.cast.items():
        if not str(member.canonical_hair_lock or "").strip():
            loc = f"cast.{cid}"
            if _waive(
                "empty_canonical_hair_lock",
                location=loc,
                message=f"Cast member {member.name!r} ({cid}) has no canonical_hair_lock (waived).",
                before="",
                texts=(member.name, cid),
            ):
                continue
            if auto_clean:
                extracted_hair, extracted_pal = extract_hair_and_palette_locks(
                    name=member.name,
                    canonical_hair_lock=member.canonical_hair_lock,
                    default_wardrobe=member.default_wardrobe,
                    accessories=member.accessories,
                    sheet_notes=member.sheet_notes,
                    palette_locks=member.palette_locks,
                    render_mode=project.render_mode,
                    art_style=member.art_style,
                )
                if extracted_hair.strip():
                    member.canonical_hair_lock = extracted_hair.strip()
                    if not member.palette_locks and extracted_pal:
                        member.palette_locks = extracted_pal
                    issues.append(
                        ScriptLintIssue(
                            code="empty_canonical_hair_lock",
                            severity="cleaned",
                            location=loc,
                            message=f"Auto-extracted canonical_hair_lock for cast member {member.name!r}.",
                            auto_cleaned=True,
                            before="",
                            after=member.canonical_hair_lock,
                        )
                    )
                    continue
            issues.append(
                ScriptLintIssue(
                    code="empty_canonical_hair_lock",
                    severity="blocking",
                    location=loc,
                    message=f"Cast member {member.name!r} ({cid}) is missing canonical_hair_lock.",
                    auto_cleaned=False,
                    before="",
                    after=None,
                )
            )

    # Page & Slot checks (1, 2, 3, 5)
    for page in project.pages:
        if page.scene_header:
            page.scene_header = _lint_ascii_field(
                page.scene_header,
                location=f"p{page.page_number}.scene_header",
                auto_clean=auto_clean,
                require_nonempty=False,
                issues=issues,
            )

        ordered_slot_ids = sorted(
            page.slots.keys(),
            key=lambda sid: (0, int(sid[1:])) if len(sid) == 2 and sid[0] == "s" and sid[1:].isdigit() else (1, sid),
        )

        for sid in ordered_slot_ids:
            slot = page.slots[sid]
            panel_loc = slot.panel_id or f"p{page.page_number}_{sid}"

            # 1a & 5: slot.chunks[0..3]
            for idx in range(len(slot.chunks)):
                chunk_loc = f"{panel_loc}.chunks[{idx}]"
                slot.chunks[idx] = _lint_ascii_field(
                    slot.chunks[idx],
                    location=chunk_loc,
                    auto_clean=auto_clean,
                    require_nonempty=False,
                    issues=issues,
                )

                raw_chunk = slot.chunks[idx]
                if raw_chunk.strip():
                    matched_labels: list[str] = []
                    cleaned_chunk = raw_chunk
                    for pat, replacement, label in _VISUAL_METAPHOR_RULES:
                        if pat.search(cleaned_chunk):
                            matched_labels.append(label)
                            if auto_clean:
                                cleaned_chunk = pat.sub(replacement, cleaned_chunk)
                    for pat, label in _LAYOUT_META_RULES:
                        if pat.search(cleaned_chunk):
                            matched_labels.append(label)
                            if auto_clean:
                                cleaned_chunk = pat.sub("", cleaned_chunk)

                    if matched_labels and not _waive(
                        "visual_metaphor_hazard",
                        location=chunk_loc,
                        message=(
                            f"Visual-metaphor/layout hazard(s) ({', '.join(matched_labels)}) "
                            f"at {chunk_loc} (waived)."
                        ),
                        before=raw_chunk,
                        page_number=page.page_number,
                        slot_ids=(sid, panel_loc),
                        texts=tuple(matched_labels),
                    ):
                        if auto_clean:
                            cleaned_chunk = _tidy_cleaned_chunk(cleaned_chunk)
                            slot.chunks[idx] = cleaned_chunk
                            issues.append(
                                ScriptLintIssue(
                                    code="visual_metaphor_hazard",
                                    severity="cleaned",
                                    location=chunk_loc,
                                    message=(
                                        f"Cleaned visual-metaphor/layout hazard(s) "
                                        f"({', '.join(matched_labels)}) at {chunk_loc}."
                                    ),
                                    auto_cleaned=True,
                                    before=raw_chunk,
                                    after=cleaned_chunk,
                                )
                            )
                        else:
                            issues.append(
                                ScriptLintIssue(
                                    code="visual_metaphor_hazard",
                                    severity="blocking",
                                    location=chunk_loc,
                                    message=(
                                        f"Visual-metaphor/layout hazard(s) detected "
                                        f"({', '.join(matched_labels)}) at {chunk_loc}."
                                    ),
                                    auto_cleaned=False,
                                    before=raw_chunk,
                                    after=None,
                                )
                            )

            # 1b: balloons[].text
            for b_idx, bal in enumerate(slot.balloons):
                bal.text = _lint_ascii_field(
                    bal.text,
                    location=f"{panel_loc}.balloons[{b_idx}].text",
                    auto_clean=auto_clean,
                    require_nonempty=True,
                    issues=issues,
                )

            # 1c: captions[].text
            for c_idx, cap in enumerate(slot.captions):
                cap.text = _lint_ascii_field(
                    cap.text,
                    location=f"{panel_loc}.captions[{c_idx}].text",
                    auto_clean=auto_clean,
                    require_nonempty=True,
                    issues=issues,
                )

            # 1d & 2: sfx[].text
            kept_sfx = []
            for s_idx, sfx_item in enumerate(slot.sfx):
                sfx_loc = f"{panel_loc}.sfx[{s_idx}]"
                sfx_item.text = _lint_ascii_field(
                    sfx_item.text,
                    location=sfx_loc,
                    auto_clean=auto_clean,
                    require_nonempty=True,
                    issues=issues,
                )
                orig_sfx = sfx_item.text
                norm = normalize_sfx_text(orig_sfx)
                core = norm.strip("!?.~…\"' ")
                tokens = [t.strip("!?.~…\"' ") for t in re.split(r"[\s/]+", core) if t.strip("!?.~…\"' ")]
                is_mood = bool(core in SFX_MOOD_BLACKLIST or (tokens and all(t in SFX_MOOD_BLACKLIST for t in tokens)))

                sfx_would_flag = is_mood or not (
                    is_canonical_sfx(orig_sfx)
                    and not any(ch in orig_sfx for ch in ("(", ")", "*", "_"))
                )
                if sfx_would_flag and _waive(
                    "non_canonical_sfx",
                    location=sfx_loc,
                    message=f"Non-canonical SFX {orig_sfx!r} at {sfx_loc} (waived; text left untouched).",
                    before=orig_sfx,
                    page_number=page.page_number,
                    slot_ids=(sid, panel_loc),
                ):
                    kept_sfx.append(sfx_item)
                    continue

                if is_mood:
                    if auto_clean:
                        issues.append(
                            ScriptLintIssue(
                                code="non_canonical_sfx",
                                severity="cleaned",
                                location=sfx_loc,
                                message=f"Removed mood-blacklisted SFX {orig_sfx!r} at {sfx_loc}.",
                                auto_cleaned=True,
                                before=orig_sfx,
                                after="",
                            )
                        )
                        continue
                    issues.append(
                        ScriptLintIssue(
                            code="non_canonical_sfx",
                            severity="blocking",
                            location=sfx_loc,
                            message=f"Mood-blacklisted non-sound SFX {orig_sfx!r} at {sfx_loc}.",
                            auto_cleaned=False,
                            before=orig_sfx,
                            after=None,
                        )
                    )
                    kept_sfx.append(sfx_item)
                    continue

                if is_canonical_sfx(orig_sfx):
                    has_wrapper = any(ch in orig_sfx for ch in ("(", ")", "*", "_"))
                    if has_wrapper:
                        fixed = suggest_canonical_sfx(orig_sfx) or norm
                        if auto_clean and fixed:
                            sfx_item.text = fixed
                            issues.append(
                                ScriptLintIssue(
                                    code="non_canonical_sfx",
                                    severity="cleaned",
                                    location=sfx_loc,
                                    message=f"Normalized SFX {orig_sfx!r} -> {fixed!r} at {sfx_loc}.",
                                    auto_cleaned=True,
                                    before=orig_sfx,
                                    after=fixed,
                                )
                            )
                        elif not auto_clean:
                            issues.append(
                                ScriptLintIssue(
                                    code="non_canonical_sfx",
                                    severity="blocking",
                                    location=sfx_loc,
                                    message=f"SFX {orig_sfx!r} contains wrapper/qualifier markup at {sfx_loc}.",
                                    auto_cleaned=False,
                                    before=orig_sfx,
                                    after=None,
                                )
                            )
                    kept_sfx.append(sfx_item)
                    continue

                suggested = suggest_canonical_sfx(orig_sfx)
                if suggested is not None:
                    if auto_clean:
                        sfx_item.text = suggested
                        issues.append(
                            ScriptLintIssue(
                                code="non_canonical_sfx",
                                severity="cleaned",
                                location=sfx_loc,
                                message=f"Spell-fixed SFX {orig_sfx!r} -> {suggested!r} at {sfx_loc}.",
                                auto_cleaned=True,
                                before=orig_sfx,
                                after=suggested,
                            )
                        )
                    else:
                        issues.append(
                            ScriptLintIssue(
                                code="non_canonical_sfx",
                                severity="blocking",
                                location=sfx_loc,
                                message=f"Non-canonical SFX spelling {orig_sfx!r} (suggested {suggested!r}) at {sfx_loc}.",
                                auto_cleaned=False,
                                before=orig_sfx,
                                after=None,
                            )
                        )
                    kept_sfx.append(sfx_item)
                    continue

                issues.append(
                    ScriptLintIssue(
                        code="non_canonical_sfx",
                        severity="blocking",
                        location=sfx_loc,
                        message=f"Non-canonical SFX {orig_sfx!r} has no canonical match at {sfx_loc}.",
                        auto_cleaned=False,
                        before=orig_sfx,
                        after=None,
                    )
                )
                kept_sfx.append(sfx_item)

            if auto_clean:
                slot.sfx = kept_sfx

        # 3. Per-page SFX cap (<= 2)
        all_sfx_entries: list[tuple[tuple[int, int, int, int], int, str, int, object]] = []
        seq = 0
        for slot_order, sid in enumerate(ordered_slot_ids):
            slot = page.slots[sid]
            prio = _slot_sfx_priority(slot_order, slot)
            for s_idx, item in enumerate(slot.sfx):
                all_sfx_entries.append((prio, -seq, sid, s_idx, item))
                seq += 1

        if len(all_sfx_entries) > 2:
            if auto_clean:
                ranked = sorted(
                    all_sfx_entries,
                    key=lambda row: (row[0], row[1]),
                    reverse=True,
                )
                keep_ids = {id(row[4]) for row in ranked[:2]}
                for sid in ordered_slot_ids:
                    slot = page.slots[sid]
                    panel_loc = slot.panel_id or f"p{page.page_number}_{sid}"
                    retained = []
                    for s_idx, item in enumerate(slot.sfx):
                        if id(item) in keep_ids:
                            retained.append(item)
                        elif _waive(
                            "sfx_per_page_cap",
                            location=f"{panel_loc}.sfx[{s_idx}]",
                            message=(
                                f"Excess SFX {item.text!r} on page {page.page_number} "
                                "kept (waived)."
                            ),
                            before=item.text,
                            page_number=page.page_number,
                            slot_ids=(sid, panel_loc),
                        ):
                            retained.append(item)
                        else:
                            issues.append(
                                ScriptLintIssue(
                                    code="sfx_per_page_cap",
                                    severity="cleaned",
                                    location=f"{panel_loc}.sfx[{s_idx}]",
                                    message=(
                                        f"Trimmed excess SFX {item.text!r} on page {page.page_number} "
                                        f"(max 2 SFX per page)."
                                    ),
                                    auto_cleaned=True,
                                    before=item.text,
                                    after="",
                                )
                            )
                    slot.sfx = retained
            else:
                cap_msg = (
                    f"Page {page.page_number} has {len(all_sfx_entries)} SFX items "
                    f"(maximum 2 per page allowed)."
                )
                if not _waive(
                    "sfx_per_page_cap",
                    location=f"p{page.page_number}",
                    message=f"{cap_msg} (waived)",
                    before=str(len(all_sfx_entries)),
                    after="2",
                    page_number=page.page_number,
                    texts=tuple(str(getattr(row[4], "text", "")) for row in all_sfx_entries),
                ):
                    issues.append(
                        ScriptLintIssue(
                            code="sfx_per_page_cap",
                            severity="blocking",
                            location=f"p{page.page_number}",
                            message=cap_msg,
                            auto_cleaned=False,
                            before=str(len(all_sfx_entries)),
                            after="2",
                        )
                    )

        # 4. Non-blocking modern comic craft advisories
        advisory_start = len(issues)
        _append_craft_advisories(page.page_number, ordered_slot_ids, page.slots, issues)
        if lint_waivers and len(issues) > advisory_start:
            panel_to_sid = {
                (page.slots[sid].panel_id or f"p{page.page_number}_{sid}"): sid
                for sid in ordered_slot_ids
            }
            kept_advisories: list[ScriptLintIssue] = []
            for adv in issues[advisory_start:]:
                adv_panel = adv.location.split(".", 1)[0].split("[", 1)[0]
                adv_sid = panel_to_sid.get(adv_panel, "")
                if adv.severity != "cleaned" and _waive(
                    adv.code,
                    location=adv.location,
                    message=adv.message,
                    before=adv.before,
                    after=adv.after,
                    severity=adv.severity,
                    page_number=page.page_number,
                    slot_ids=(adv_sid, adv_panel),
                ):
                    continue
                kept_advisories.append(adv)
            issues[advisory_start:] = kept_advisories

    # 5. Anti-Slop Dialogue Gate across the full project
    slop_start = len(issues)
    _append_dialogue_slop_issues(
        project,
        issues,
        strict_slop_gate=strict_slop_gate,
        include_extreme_length=strict_slop_gate,
    )
    if lint_waivers and len(issues) > slop_start:
        kept_slop: list[ScriptLintIssue] = []
        for s_iss in issues[slop_start:]:
            s_panel = s_iss.location.split(".", 1)[0].split("[", 1)[0]
            if _waive(
                s_iss.code,
                location=s_iss.location,
                message=s_iss.message,
                before=s_iss.before,
                after=s_iss.after,
                severity=s_iss.severity,
                slot_ids=(s_panel,),
            ):
                continue
            kept_slop.append(s_iss)
        issues[slop_start:] = kept_slop

    auto_cleaned_count = sum(1 for item in issues if item.severity == "cleaned" or item.auto_cleaned)
    blocking_count = sum(1 for item in issues if item.severity == "blocking")
    warning_count = sum(1 for item in issues if item.severity == "warning")
    return ScriptLintReport(
        passed=(blocking_count == 0),
        auto_cleaned_count=auto_cleaned_count,
        blocking_count=blocking_count,
        warning_count=warning_count,
        issues=issues,
        waived_issues=waived,
        waived_count=len(waived),
    )
