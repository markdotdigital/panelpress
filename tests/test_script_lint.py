"""Deterministic unit tests for R4 pre-render script & prompt lint gate."""

from __future__ import annotations

from panelpress.models import Balloon, Caption, CastMember, Page, ProjectState, SfxItem, Slot
from panelpress.script_lint import (
    CANONICAL_SFX_LEXICON,
    SFX_MOOD_BLACKLIST,
    SFX_SPELLFIX_MAP,
    ScriptLintError,
    is_canonical_sfx,
    lint_project_script,
    normalize_sfx_text,
    suggest_canonical_sfx,
)


def _make_project_with_slot(slot: Slot, *, cast: dict[str, CastMember] | None = None) -> ProjectState:
    page = Page(page_number=1, template_id="turning_point_4panel")
    page.slots["s1"] = slot
    return ProjectState(
        slug="lint-test",
        title="Lint Test",
        cast=cast or {"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="spiky black hair")},
        pages=[page],
    )


def test_script_lint_reexports_and_error_carries_report() -> None:
    assert "CRASH" in CANONICAL_SFX_LEXICON
    assert "WARMTH" in SFX_MOOD_BLACKLIST
    assert SFX_SPELLFIX_MAP["KRAKCK"] == "CRACK"
    assert normalize_sfx_text("*crash* (loud)") == "CRASH"
    assert is_canonical_sfx("WHOOSH!") is True
    assert is_canonical_sfx("KRA-KOOM") is True
    assert suggest_canonical_sfx("WHSOSH") == "WHOOSH"

    proj = _make_project_with_slot(
        Slot(slot_id="s1", panel_id="p1_s1", chunks=["Hero", "coat", "standing", "alley"]),
        cast={"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="")},
    )
    rep = lint_project_script(proj, auto_clean=True)
    err = ScriptLintError("blocking lint issues", report=rep)
    assert err.report is rep
    assert err.report.passed is False
    assert err.report.blocking_count == 1


def test_lint_non_ascii_auto_clean_and_unrecoverable_blocking() -> None:
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=[
            "Hero\u2019s sharp gaze\u2014steady",
            "dark jacket \u201cclassic\u201d",
            "waiting\u2026",
            "neon street \u2665",
        ],
        balloons=[Balloon(speaker="Hero", text="Wait\u2014don\u2019t move\u2026 \u2661")],
        captions=[Caption(text="\u201cMidnight\u201d \u2013 Sector 4")],
        sfx=[SfxItem(text="BANG\u2665")],
    )
    proj = _make_project_with_slot(slot)
    proj.pages[0].scene_header = "ACT I \u2014 THE DOCKS"

    # With auto_clean=False, pure typographic punctuation emits warnings while hearts/symbols remain blocking
    rep_strict = lint_project_script(proj.model_copy(deep=True), auto_clean=False)
    assert rep_strict.passed is False
    assert rep_strict.warning_count >= 4
    assert rep_strict.blocking_count == 3  # 1 chunk heart + 1 balloon heart + 1 SFX heart
    non_ascii_issues = [i for i in rep_strict.issues if i.code == "non_ascii_leak"]
    assert len(non_ascii_issues) >= 7
    assert all(i.code in {"non_ascii_leak", "flat_visual_direction", "monotonous_shot_scale", "overwordy_balloon"} for i in rep_strict.issues)
    assert any(
        i.location == "p1.scene_header" and i.severity == "warning"
        for i in rep_strict.issues
    )

    # Pure typographic em-dashes and curly quotes with auto_clean=False pass with 0 blocking issues
    proj_punct = _make_project_with_slot(
        Slot(
            slot_id="s1",
            panel_id="p1_s1",
            chunks=["Hero\u2019s steady gaze\u2014rain", "dark coat", "looking back", "docks"],
            balloons=[Balloon(speaker="Hero", text="Wait\u2014hold on\u2026")],
            captions=[Caption(text="\u201cMidnight\u201d \u2013 Pier 4")],
        )
    )
    proj_punct.pages[0].scene_header = "Act 1 \u2014 The Docks"
    rep_punct = lint_project_script(proj_punct, auto_clean=False)
    assert rep_punct.passed is True
    assert rep_punct.blocking_count == 0
    assert rep_punct.warning_count >= 4

    # With auto_clean=True, known punctuation/hearts convert to pure ASCII
    rep_clean = lint_project_script(proj, auto_clean=True)
    assert rep_clean.passed is True
    assert rep_clean.blocking_count == 0
    assert rep_clean.auto_cleaned_count >= 6
    assert proj.pages[0].scene_header.isascii()
    assert "--" in proj.pages[0].scene_header
    assert proj.pages[0].slots["s1"].balloons[0].text == "Wait -- don't move... !"
    assert proj.pages[0].slots["s1"].captions[0].text == '"Midnight" - Sector 4'

    # Unrecoverable CJK / mojibake run in English script remains blocking
    proj_cjk = _make_project_with_slot(
        Slot(
            slot_id="s1",
            panel_id="p1_s1",
            chunks=["Hero", "coat", "standing", "alley"],
            balloons=[Balloon(speaker="Hero", text="Hold on 世界!")],
        )
    )
    rep_cjk = lint_project_script(proj_cjk, auto_clean=True)
    assert rep_cjk.passed is False
    assert rep_cjk.blocking_count == 1
    assert rep_cjk.issues[0].code == "non_ascii_leak"
    assert rep_cjk.issues[0].severity == "blocking"


def test_lint_sfx_normalization_spellfix_mood_removal_and_unknown() -> None:
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=["Hero leaping across alley", "dark coat", "dynamic kick", "rain"],
        sfx=[
            SfxItem(text="*KRAKCK!* (impact)"),
            SfxItem(text="WARMTH"),
            SfxItem(text="CREEEEAK"),
        ],
    )
    proj = _make_project_with_slot(slot)

    # Note: 3 SFX items initially, 1 mood item gets removed so remaining 2 pass per-page cap
    rep = lint_project_script(proj, auto_clean=True)
    assert rep.passed is True
    assert rep.blocking_count == 0
    texts = [item.text for item in proj.pages[0].slots["s1"].sfx]
    assert texts == ["CRACK", "CREAK"]
    assert any(i.code == "non_canonical_sfx" and i.severity == "cleaned" for i in rep.issues)

    # Unrecognized non-SFX token remains blocking even with auto_clean=True
    proj_bad = _make_project_with_slot(
        Slot(
            slot_id="s1",
            panel_id="p1_s1",
            chunks=["Hero", "coat", "standing", "alley"],
            sfx=[SfxItem(text="BLORPXYZ")],
        )
    )
    rep_bad = lint_project_script(proj_bad, auto_clean=True)
    assert rep_bad.passed is False
    assert rep_bad.blocking_count == 1
    assert rep_bad.issues[0].code == "non_canonical_sfx"
    assert rep_bad.issues[0].severity == "blocking"


def test_lint_sfx_per_page_cap_prioritizes_action_and_nonempty_slots() -> None:
    page = Page(page_number=1, template_id="turning_point_4panel")
    # s1: empty chunks, has 2 SFX
    page.slots["s1"].sfx = [SfxItem(text="THUD"), SfxItem(text="CLICK")]
    # s2: action chunks, has 1 SFX
    page.slots["s2"].chunks = ["Hero punches drone", "coat", "mid-swing", "alley"]
    page.slots["s2"].sfx = [SfxItem(text="CRASH")]
    # s3: action chunks, has 1 SFX
    page.slots["s3"].chunks = ["Drone shatters", "sparks", "explosion", "alley"]
    page.slots["s3"].sfx = [SfxItem(text="BOOM")]

    proj = ProjectState(
        slug="sfx-cap",
        title="SFX Cap",
        cast={"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="black hair")},
        pages=[page],
    )

    rep_no_clean = lint_project_script(proj.model_copy(deep=True), auto_clean=False)
    assert rep_no_clean.passed is False
    assert any(i.code == "sfx_per_page_cap" for i in rep_no_clean.issues)

    rep_clean = lint_project_script(proj, auto_clean=True)
    assert rep_clean.passed is True
    total_after = sum(len(s.sfx) for s in proj.pages[0].slots.values())
    assert total_after == 2
    # Action slots s2 & s3 retain their SFX while empty slot s1 was trimmed
    assert [s.text for s in proj.pages[0].slots["s2"].sfx] == ["CRASH"]
    assert [s.text for s in proj.pages[0].slots["s3"].sfx] == ["BOOM"]
    assert proj.pages[0].slots["s1"].sfx == []
    assert sum(1 for i in rep_clean.issues if i.code == "sfx_per_page_cap" and i.auto_cleaned) == 2


def test_lint_empty_canonical_hair_lock_auto_extract_or_block() -> None:
    proj = _make_project_with_slot(
        Slot(slot_id="s1", panel_id="p1_s1", chunks=["Hero", "coat", "standing", "alley"]),
        cast={
            "rue": CastMember(
                id="rue",
                name="Rue",
                canonical_hair_lock="",
                sheet_notes="silver bob with crimson hair streak",
                default_wardrobe="navy trenchcoat",
            ),
            "blank": CastMember(id="blank", name="Blank", canonical_hair_lock=""),
        },
    )
    rep = lint_project_script(proj, auto_clean=True)
    assert proj.cast["rue"].canonical_hair_lock != ""
    assert "silver bob" in proj.cast["rue"].canonical_hair_lock.lower()
    assert rep.passed is False
    assert rep.blocking_count == 1
    assert any(
        i.code == "empty_canonical_hair_lock" and i.severity == "cleaned" and i.location == "cast.rue"
        for i in rep.issues
    )
    assert any(
        i.code == "empty_canonical_hair_lock" and i.severity == "blocking" and i.location == "cast.blank"
        for i in rep.issues
    )


def test_lint_visual_metaphor_and_layout_meta_hazards() -> None:
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=[
            "Hero looking sheepish with butterflies in her stomach and a speech bubble",
            "dark jacket, cold feet",
            "heart in throat, thought-balloon, diptych, split-screen",
            "raining cats and dogs outside, espresso spill on table, stacked close-up inset, panel inset",
        ],
    )
    proj = _make_project_with_slot(slot)

    rep_flag = lint_project_script(proj.model_copy(deep=True), auto_clean=False)
    assert rep_flag.passed is False
    assert sum(1 for i in rep_flag.issues if i.code == "visual_metaphor_hazard") == 4

    rep_clean = lint_project_script(proj, auto_clean=True)
    assert rep_clean.passed is True
    assert rep_clean.blocking_count == 0
    joined = " | ".join(proj.pages[0].slots["s1"].chunks).lower()
    for banned in (
        "sheepish",
        "butterflies in her stomach",
        "speech bubble",
        "cold feet",
        "heart in throat",
        "thought-balloon",
        "diptych",
        "split-screen",
        "raining cats and dogs",
        "espresso spill",
        "stacked close-up inset",
        "panel inset",
    ):
        assert banned not in joined
    assert "shy embarrassed expression" in joined
    assert "torrential heavy downpour" in joined
