"""Tests for M2D: R5 style preset persistence and R7 chapter cloning & series continuity."""

from __future__ import annotations

from pathlib import Path

import pytest

from panelpress.models import (
    ActionPlan,
    Balloon,
    CastMember,
    CastSheetQaReport,
    ChapterSceneBeat,
    ChatTurn,
    CloneNextChapterRequest,
    ContinuityState,
    LocationProfile,
    PageChromeConfig,
    PanelRender,
    ProjectCreateRequest,
    ProjectPatchRequest,
)
from panelpress.project_store import (
    ProjectExistsError,
    ProjectNotFoundError,
    ProjectStore,
)


def _create_store(tmp_path: Path) -> ProjectStore:
    return ProjectStore(tmp_path / "projects")


# ---------------------------------------------------------------------------
# R5: Style Preset Persistence & Page Chrome Merging
# ---------------------------------------------------------------------------


def test_create_project_applies_style_preset_and_respects_overrides(
    tmp_path: Path,
) -> None:
    store = _create_store(tmp_path)

    # 1. Preset defaults applied when font/mode/chrome fields are omitted
    noir = store.create_project(
        slug="noir-ch1",
        title="Midnight Dossier",
        style_preset="bw_noir_manga",
        include_covers=True,
    )
    assert noir.style_preset == "bw_noir_manga"
    assert noir.dialogue_font == "walter_turncoat"
    assert noir.sfx_font == "acme"
    assert noir.title_font == "patrick_hand_sc"
    assert noir.render_mode == "bw_manga"
    assert noir.reading_direction == "rtl"
    assert noir.page_chrome.border_style == "noir_heavy"
    assert noir.page_chrome.header_accent_color == "#B8B8B8"
    assert noir.page_chrome.border_width == 5
    assert noir.tone_harmonization is True
    assert noir.pages[0].cover_meta is not None
    assert noir.pages[0].cover_meta.accent_color == "#B8B8B8"

    # 2. Alias resolution + explicit overrides win over preset defaults
    custom = store.create_project(
        slug="horror-custom",
        title="Crypt Gate",
        style_preset="horror",
        dialogue_font="comic_neue",
        reading_direction="rtl",
        page_chrome=PageChromeConfig(header_accent_color="#123456"),
        tone_harmonization=False,
    )
    assert custom.style_preset == "horror_occult"
    assert custom.dialogue_font == "comic_neue"  # explicit override
    assert custom.sfx_font == "creepster"  # from preset
    assert custom.title_font == "creepster"  # from preset
    assert custom.render_mode == "color"  # from preset
    assert custom.reading_direction == "rtl"  # explicit override
    assert custom.page_chrome.header_accent_color == "#123456"  # merged override
    assert custom.page_chrome.border_style == "rough_heavy"  # preserved from preset
    assert custom.page_chrome.border_width == 6
    assert custom.tone_harmonization is False

    # 3. ProjectCreateRequest explicit_fields honors unset defaults vs explicit fields
    req = ProjectCreateRequest(
        slug="cyber-req",
        title="Orbital Zero",
        style_preset="cyberpunk_hyperreal",
        dialogue_font="bangers",
    )
    cyber = store.create_project(
        slug=req.slug,
        title=req.title,
        render_mode=req.render_mode,
        reading_direction=req.reading_direction,
        dialogue_font=req.dialogue_font,
        sfx_font=req.sfx_font,
        title_font=req.title_font,
        style_preset=req.style_preset,
        page_chrome=req.page_chrome,
        tone_harmonization=req.tone_harmonization,
        explicit_fields=req.model_fields_set,
    )
    assert cyber.style_preset == "cyberpunk_hyperreal"
    assert cyber.dialogue_font == "bangers"  # in model_fields_set
    assert cyber.sfx_font == "bangers"  # from preset (not in model_fields_set)
    assert cyber.title_font == "acme"  # from preset
    assert cyber.page_chrome.border_style == "neon_tech"
    assert cyber.page_chrome.header_accent_color == "#00D2D3"


def test_patch_project_style_preset_and_partial_page_chrome_merge(
    tmp_path: Path,
) -> None:
    store = _create_store(tmp_path)
    store.create_project(slug="patch-style", title="Patch Style")

    # Apply preset via ProjectPatchRequest with one explicit font override
    patched = store.patch_project(
        "patch-style",
        ProjectPatchRequest(
            style_preset="whimsical_fantasy",
            sfx_font="bangers",
            tone_harmonization=False,
        ),
    )
    assert patched.style_preset == "whimsical_fantasy"
    assert patched.dialogue_font == "bubblegum_sans"
    assert patched.sfx_font == "bangers"
    assert patched.title_font == "mystery_quest"
    assert patched.page_chrome.border_style == "storybook_frame"
    assert patched.page_chrome.header_accent_color == "#F59E0B"
    assert patched.tone_harmonization is False

    # Partial page_chrome merge preserves existing page_chrome fields
    merged = store.patch_project(
        "patch-style",
        ProjectPatchRequest(
            page_chrome={"header_accent_color": "#ABCDEF", "border_width": 9}
        ),
    )
    assert merged.page_chrome.header_accent_color == "#ABCDEF"
    assert merged.page_chrome.border_width == 9
    assert merged.page_chrome.border_style == "storybook_frame"
    assert merged.page_chrome.header_bg_color == "#1C1A2E"

    # Dict patch also merges partial page_chrome and clears nullable style_preset
    cleared = store.patch_project(
        "patch-style",
        {"style_preset": None, "page_chrome": {"gutter_color": "#EAECEF"}},
    )
    assert cleared.style_preset is None
    assert cleared.page_chrome.gutter_color == "#EAECEF"
    assert cleared.page_chrome.header_accent_color == "#ABCDEF"

    # Non-nullable fields reject None
    for bad_field in ("page_chrome", "tone_harmonization"):
        with pytest.raises(ValueError, match="cannot be null"):
            store.patch_project("patch-style", {bad_field: None})


# ---------------------------------------------------------------------------
# R7: Chapter Cloning & Series Continuity
# ---------------------------------------------------------------------------


def test_clone_next_chapter_full_continuity_and_reset(tmp_path: Path) -> None:
    store = _create_store(tmp_path)
    ch1 = store.create_project(
        slug="neon-blade",
        title="Neon Blade",
        subtitle="Prologue",
        issue_badge="ISSUE #01",
        synopsis="Chapter 1 synopsis",
        style_preset="cyberpunk_hyperreal",
        default_image_engine_id="gpu-main",
        default_writer_engine_id="writer-main",
        narrator_voice_description="gravelly noir narrator",
        autonomy_level=3,
        tone_harmonization=True,
    )
    src_dir = store.project_dir("neon-blade")

    # Create real cast sheets, variant sheet, pinned panel sheet, and location plates
    (src_dir / "cast" / "hero_sheet.png").write_bytes(b"HERO_SHEET_BYTES")
    (src_dir / "cast" / "hero_rain.png").write_bytes(b"HERO_RAIN_BYTES")
    (src_dir / "panels" / "p1_s1_pinned.png").write_bytes(b"PINNED_PANEL_BYTES")
    (src_dir / "locations" / "dock_plate.png").write_bytes(b"DOCK_PLATE_BYTES")
    (src_dir / "panels" / "loc_pinned.png").write_bytes(b"LOC_PINNED_BYTES")

    ch1.director_notes = "Keep rain reflections sharp."
    ch1.cast = {
        "hero": CastMember(
            id="hero",
            name="Kai",
            canonical_hair_lock="spiky black hair with cyan streak",
            palette_locks=["cyan hair streak", "charcoal trenchcoat"],
            default_wardrobe="charcoal trenchcoat",
            sheet_notes="Tall athletic build",
            sheet_paths=["cast/hero_sheet.png", "panels/p1_s1_pinned.png"],
            variant_sheets={"rain": ["cast/hero_rain.png"]},
            latest_sheet_qa=CastSheetQaReport(
                passed=True,
                score=96,
                sheet_path="cast/hero_sheet.png",
            ),
        ),
        "ally": CastMember(
            id="ally",
            name="Mina",
            canonical_hair_lock="short silver bob",
            default_wardrobe="pilot jumpsuit",
            sheet_paths=[],
        ),
    }
    ch1.locations = {
        "dock": LocationProfile(
            id="dock",
            name="Neon Dock 7",
            visual_description="Wet concrete pier under flickering neon cranes",
            lighting_mood="cyan and magenta fog",
            ambient_mood="rainy neon dock",
            sheet_paths=["locations/dock_plate.png", "panels/loc_pinned.png"],
        )
    }
    ch1.continuity = ContinuityState(
        current_time_of_day="midnight",
        weather="heavy rain",
        active_location_id="dock",
        character_states={
            "hero": "left sleeve torn, holding encrypted drive",
            "ally": "wrist communicator cracked",
        },
        plot_facts=["Kai recovered the orbital key", "Dock 7 flooded"],
        last_updated_page=12,
    )
    ch1.chapter_outline = [
        ChapterSceneBeat(
            title="Ambush at Pier",
            page_start=1,
            page_end=2,
            location_id="dock",
            character_ids=["hero"],
        )
    ]
    ch1.action_plans = [
        ActionPlan(
            plan_id="plan_ch1",
            summary="Old plan",
            autonomy_level=3,
        )
    ]
    ch1.chat_history = [ChatTurn(role="user", content="Render page 1")]
    ch1.pdf_path = "exports/ch1.pdf"
    ch1.continuity_sheet_path = "exports/continuity.png"
    ch1.pages[0].composite_path = "pages/page_001.png"
    ch1.pages[0].slots["s1"].renders = [
        PanelRender(
            render_id="ren_1",
            image_path="panels/p1_s1.png",
            width=768,
            height=768,
            seed=42,
            engine_id="gpu-main",
        )
    ]
    ch1.pages[0].slots["s1"].active_render_id = "ren_1"
    ch1.pages[0].slots["s1"].balloons = [Balloon(speaker="Kai", text="Stay back!")]
    store.save_project(ch1)

    ch2 = store.clone_next_chapter(
        "neon-blade",
        CloneNextChapterRequest(
            subtitle="The Extraction",
            synopsis="Kai flees across the skyline.",
            page_count=3,
            include_covers=True,
            initial_template="turning_point_4panel",
            carry_character_states=True,
            wardrobe_updates={"hero": "armored rain poncho over torn trenchcoat"},
        ),
    )

    # Lineage, slug, chapter numbering, badge
    assert ch2.slug == "neon-blade-ch2"
    assert ch2.parent_project_slug == "neon-blade"
    assert ch2.series_chapter_number == 2
    assert ch2.title == "Neon Blade"
    assert ch2.subtitle == "The Extraction"
    assert ch2.issue_badge == "ISSUE #02"
    assert ch2.synopsis == "Kai flees across the skyline."

    # Style, chrome, typography, and engine defaults preserved
    assert ch2.style_preset == "cyberpunk_hyperreal"
    assert ch2.page_chrome == ch1.page_chrome
    assert ch2.dialogue_font == ch1.dialogue_font
    assert ch2.sfx_font == ch1.sfx_font
    assert ch2.title_font == ch1.title_font
    assert ch2.render_mode == ch1.render_mode
    assert ch2.reading_direction == ch1.reading_direction
    assert ch2.narrator_voice_description == "gravelly noir narrator"
    assert ch2.director_notes == "Keep rain reflections sharp."
    assert ch2.tone_harmonization is True
    assert ch2.default_image_engine_id == "gpu-main"
    assert ch2.default_writer_engine_id == "writer-main"
    assert ch2.autonomy_level == 3

    # Cast sheets copied & rebased into new_project/cast/
    dst_dir = store.project_dir("neon-blade-ch2")
    hero2 = ch2.cast["hero"]
    assert hero2.sheet_paths == ["cast/hero_sheet.png", "cast/p1_s1_pinned.png"]
    assert (dst_dir / "cast" / "hero_sheet.png").read_bytes() == b"HERO_SHEET_BYTES"
    assert (dst_dir / "cast" / "p1_s1_pinned.png").read_bytes() == b"PINNED_PANEL_BYTES"
    assert not (dst_dir / "panels" / "p1_s1_pinned.png").exists()
    assert hero2.variant_sheets == {"rain": ["cast/hero_rain.png"]}
    assert (dst_dir / "cast" / "hero_rain.png").read_bytes() == b"HERO_RAIN_BYTES"
    assert hero2.latest_sheet_qa is not None
    assert hero2.latest_sheet_qa.sheet_path == "cast/hero_sheet.png"

    # Wardrobe update + character state carryover
    assert hero2.default_wardrobe == "armored rain poncho over torn trenchcoat"
    assert "Tall athletic build" in hero2.sheet_notes
    assert "left sleeve torn, holding encrypted drive" in hero2.sheet_notes
    assert ch2.cast["ally"].default_wardrobe == "pilot jumpsuit"
    assert "wrist communicator cracked" in ch2.cast["ally"].sheet_notes

    # Locations copied & rebased into new_project/locations/
    dock2 = ch2.locations["dock"]
    assert dock2.sheet_paths == ["locations/dock_plate.png", "locations/loc_pinned.png"]
    assert (dst_dir / "locations" / "dock_plate.png").read_bytes() == b"DOCK_PLATE_BYTES"
    assert (dst_dir / "locations" / "loc_pinned.png").read_bytes() == b"LOC_PINNED_BYTES"
    assert dock2.ambient_mood == "rainy neon dock"

    # Continuity cloned with last_updated_page reset to 1
    assert ch2.continuity.plot_facts == ["Kai recovered the orbital key", "Dock 7 flooded"]
    assert ch2.continuity.character_states == {
        "hero": "left sleeve torn, holding encrypted drive",
        "ally": "wrist communicator cracked",
    }
    assert ch2.continuity.active_location_id == "dock"
    assert ch2.continuity.current_time_of_day == "midnight"
    assert ch2.continuity.weather == "heavy rain"
    assert ch2.continuity.last_updated_page == 1

    # Chapter-specific state reset + fresh pages (front cover + 3 interior + back cover)
    assert ch2.chapter_outline == []
    assert ch2.action_plans == []
    assert ch2.chat_history == []
    assert len(ch2.chat_threads) == 1
    assert ch2.chat_threads[0].messages == []
    assert ch2.pdf_path is None
    assert ch2.continuity_sheet_path is None
    assert len(ch2.pages) == 5
    assert ch2.pages[0].template_id == "front_cover_hero"
    assert ch2.pages[0].cover_meta is not None
    assert ch2.pages[0].cover_meta.issue_badge == "ISSUE #02"
    assert ch2.pages[0].cover_meta.accent_color == ch1.page_chrome.header_accent_color
    assert ch2.pages[1].template_id == "turning_point_4panel"
    assert ch2.pages[4].template_id == "back_cover_dossier"
    for page in ch2.pages:
        assert page.composite_path is None
        for slot in page.slots.values():
            assert slot.renders == []
            assert slot.active_render_id is None


def test_clone_next_chapter_auto_slug_increment_and_conflict(tmp_path: Path) -> None:
    store = _create_store(tmp_path)
    store.create_project(slug="saga", title="Saga")

    ch2 = store.clone_next_chapter("saga")
    assert ch2.slug == "saga-ch2"
    assert ch2.series_chapter_number == 2
    assert ch2.issue_badge == "ISSUE #02"

    # Cloning from saga-ch2 strips trailing -ch2 and creates saga-ch3
    ch3 = store.clone_next_chapter("saga-ch2")
    assert ch3.slug == "saga-ch3"
    assert ch3.parent_project_slug == "saga-ch2"
    assert ch3.series_chapter_number == 3
    assert ch3.issue_badge == "ISSUE #03"

    # Cloning again from ch1 skips existing -ch2 and -ch3 -> saga-ch4
    ch_alt = store.clone_next_chapter("saga")
    assert ch_alt.slug == "saga-ch4"

    # Explicit new_slug matching an existing project raises ProjectExistsError (409)
    with pytest.raises(ProjectExistsError):
        store.clone_next_chapter("saga", CloneNextChapterRequest(new_slug="saga-ch2"))

    # Missing source project raises ProjectNotFoundError (404)
    with pytest.raises(ProjectNotFoundError):
        store.clone_next_chapter("does-not-exist")


def test_clone_next_chapter_rejects_path_traversal_and_symlinks(
    tmp_path: Path,
) -> None:
    store = _create_store(tmp_path)
    proj = store.create_project(slug="sec-src", title="Security Source")
    src_dir = store.project_dir("sec-src")

    outside_file = tmp_path / "outside_secret.png"
    outside_file.write_bytes(b"TOP_SECRET_PNG")

    valid_cast = src_dir / "cast" / "safe.png"
    valid_cast.write_bytes(b"SAFE_CAST")
    symlink_cast = src_dir / "cast" / "evil_link.png"
    symlink_cast.symlink_to(outside_file)

    valid_loc = src_dir / "locations" / "safe_loc.png"
    valid_loc.write_bytes(b"SAFE_LOC")
    symlink_loc = src_dir / "locations" / "evil_loc_link.png"
    symlink_loc.symlink_to(outside_file)

    proj.cast = {
        "hero": CastMember(
            id="hero",
            name="Hero",
            sheet_paths=[
                "../outside_secret.png",
                str(outside_file),
                "cast/evil_link.png",
                "cast/safe.png",
            ],
            variant_sheets={
                "sneak": ["../../outside_secret.png", "cast/evil_link.png"],
                "ok": ["cast/safe.png"],
            },
            latest_sheet_qa=CastSheetQaReport(
                passed=True,
                sheet_path="../outside_secret.png",
            ),
        )
    }
    proj.locations = {
        "alley": LocationProfile(
            id="alley",
            name="Alley",
            sheet_paths=[
                "../outside_secret.png",
                str(outside_file),
                "locations/evil_loc_link.png",
                "locations/safe_loc.png",
            ],
        )
    }
    store.save_project(proj)

    cloned = store.clone_next_chapter(
        "sec-src",
        CloneNextChapterRequest(new_slug="sec-ch2"),
    )
    dst_dir = store.project_dir("sec-ch2")

    assert cloned.cast["hero"].sheet_paths == ["cast/safe.png"]
    assert cloned.cast["hero"].variant_sheets == {"ok": ["cast/safe.png"]}
    assert cloned.cast["hero"].latest_sheet_qa is None
    assert cloned.locations["alley"].sheet_paths == ["locations/safe_loc.png"]

    assert (dst_dir / "cast" / "safe.png").read_bytes() == b"SAFE_CAST"
    assert (dst_dir / "locations" / "safe_loc.png").read_bytes() == b"SAFE_LOC"
    assert not (dst_dir / "cast" / "outside_secret.png").exists()
    assert not (dst_dir / "cast" / "evil_link.png").exists()
    assert not (dst_dir / "locations" / "outside_secret.png").exists()
    assert not (dst_dir / "locations" / "evil_loc_link.png").exists()


def test_clone_next_chapter_carry_character_states_false(tmp_path: Path) -> None:
    store = _create_store(tmp_path)
    proj = store.create_project(slug="no-carry", title="Fresh Start")
    proj.cast = {
        "hero": CastMember(
            id="hero",
            name="Hero",
            default_wardrobe="blue blazer",
            sheet_notes="Clean blazer",
        )
    }
    proj.continuity = ContinuityState(
        character_states={"hero": "soaked and muddy"},
        plot_facts=["Act 1 ended"],
    )
    store.save_project(proj)

    cloned = store.clone_next_chapter(
        "no-carry",
        CloneNextChapterRequest(
            carry_character_states=False,
            wardrobe_updates={"hero": "should_not_apply"},
        ),
    )
    assert cloned.continuity.character_states == {}
    assert cloned.continuity.plot_facts == ["Act 1 ended"]
    assert cloned.cast["hero"].default_wardrobe == "blue blazer"
    assert cloned.cast["hero"].sheet_notes == "Clean blazer"
