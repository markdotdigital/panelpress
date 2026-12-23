"""Deterministic pre-render script & prompt lint gate (R4)."""

from __future__ import annotations

import re

from panelpress.charsheet_kit import extract_hair_and_palette_locks
from panelpress.models import ProjectState, ScriptLintIssue, ScriptLintReport, Slot
from panelpress.sfx_lexicon import (
    CANONICAL_SFX_LEXICON,
    SFX_MOOD_BLACKLIST,
    SFX_SPELLFIX_MAP,
    is_canonical_sfx,
    normalize_sfx_text,
    suggest_canonical_sfx,
)

__all__ = [
    "CANONICAL_SFX_LEXICON",
    "SFX_MOOD_BLACKLIST",
    "SFX_SPELLFIX_MAP",
    "ScriptLintError",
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


def lint_project_script(project: ProjectState, *, auto_clean: bool = True) -> ScriptLintReport:
    """
    Run the 5 deterministic R4 pre-render script lint checks across `project`:
      1. Non-ASCII leaks in scene headers, chunks, balloons, captions, and SFX.
      2. Non-canonical / mood-blacklisted SFX normalization or removal.
      3. Per-page SFX cap (<= 2).
      4. Empty `canonical_hair_lock` on `CastMember`s (auto-extract or block).
      5. Literal visual-metaphor hazards & layout meta-words in `slot.chunks[0..3]`.
    """
    issues: list[ScriptLintIssue] = []

    # 4. Cast canonical_hair_lock check (run early so cast locks are ready)
    for cid, member in project.cast.items():
        if not str(member.canonical_hair_lock or "").strip():
            loc = f"cast.{cid}"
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

                    if matched_labels:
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
                issues.append(
                    ScriptLintIssue(
                        code="sfx_per_page_cap",
                        severity="blocking",
                        location=f"p{page.page_number}",
                        message=(
                            f"Page {page.page_number} has {len(all_sfx_entries)} SFX items "
                            f"(maximum 2 per page allowed)."
                        ),
                        auto_cleaned=False,
                        before=str(len(all_sfx_entries)),
                        after="2",
                    )
                )

        # 4. Non-blocking modern comic craft advisories
        _append_craft_advisories(page.page_number, ordered_slot_ids, page.slots, issues)

    auto_cleaned_count = sum(1 for item in issues if item.severity == "cleaned" or item.auto_cleaned)
    blocking_count = sum(1 for item in issues if item.severity == "blocking")
    warning_count = sum(1 for item in issues if item.severity == "warning")
    return ScriptLintReport(
        passed=(blocking_count == 0),
        auto_cleaned_count=auto_cleaned_count,
        blocking_count=blocking_count,
        warning_count=warning_count,
        issues=issues,
    )
