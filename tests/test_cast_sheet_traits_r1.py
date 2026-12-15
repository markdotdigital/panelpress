"""Deterministic tests for R1 Cast Profile Locks, Qwen 2.1 model constant, and Trait-Checklist QA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult
from panelpress.charsheet_kit import (
    QWEN_21_CHARSHEET_MODEL,
    craft_charsheet_prompts,
    extract_hair_and_palette_locks,
    stitch_turnaround_sheet,
    upsert_character_profile,
)
from panelpress.config import ConfigManager
from panelpress.models import CastMember, EngineConfig, Page, ProjectState
from panelpress.qa_service import audit_cast_sheet_image, build_cast_sheet_vlm_messages


def _draw_two_region_portrait(
    path: Path,
    *,
    hair_rgb: tuple[int, int, int],
    coat_rgb: tuple[int, int, int],
    size: tuple[int, int] = (768, 1024),
    blotch_box: tuple[int, int, int, int] | None = None,
    blotch_rgb: tuple[int, int, int] = (20, 20, 20),
) -> Path:
    w, h = size
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    # Hair/head zone
    draw.rectangle([int(w * 0.36), int(h * 0.12), int(w * 0.64), int(h * 0.28)], fill=hair_rgb)
    # Skin/face detail so foreground has multiple realistic tones
    draw.rectangle([int(w * 0.42), int(h * 0.18), int(w * 0.58), int(h * 0.27)], fill=(235, 205, 185))
    # Coat/costume torso + legs
    draw.rectangle([int(w * 0.32), int(h * 0.28), int(w * 0.68), int(h * 0.78)], fill=coat_rgb)
    if blotch_box is not None:
        draw.rectangle(list(blotch_box), fill=blotch_rgb)
    im.save(path, format="PNG")
    return path


def test_qwen21_model_constant_and_extract_hair_and_palette_locks() -> None:
    assert QWEN_21_CHARSHEET_MODEL == "qwen_image_2.1_q8p.ckpt"

    hair, palette = extract_hair_and_palette_locks(
        name="Kira",
        chunk1_identity="22yo courier with spiky black hair and a crimson hair streak, emerald eyes",
        default_wardrobe="navy trenchcoat, dark boots",
        accessories="gold hoop earrings",
    )
    assert "spiky black hair" in hair.lower()
    assert "crimson hair streak" in hair.lower()
    pal_low = [p.lower() for p in palette]
    assert any("black" in p for p in pal_low)
    assert any("crimson" in p for p in pal_low)
    assert any("navy" in p for p in pal_low)
    assert any("gold" in p for p in pal_low)

    # Non-human species extraction & monochrome palette lock fallback
    wolf_hair, wolf_pal = extract_hair_and_palette_locks(
        name="Wolf",
        default_wardrobe="nightcap and apron",
        render_mode="bw_manga",
        art_style="black and white manga ink",
    )
    assert "wolf" in wolf_hair.lower()
    assert wolf_pal == ["monochrome black and white ink"]

    # Character names containing hairstyle/headgear words (Bob, Hood, Crown) must NOT satisfy hair lock
    bob_hair, bob_pal = extract_hair_and_palette_locks(
        name="Bob",
        default_wardrobe="black leather jacket",
    )
    assert bob_hair == ""
    assert [p.lower() for p in bob_pal] == ["black leather jacket"]

    hood_hair, _ = extract_hair_and_palette_locks(name="Robin Hood", default_wardrobe="green tunic")
    assert hood_hair == ""


def test_upsert_character_profile_enforces_locks_and_injects_into_prompts() -> None:
    proj = ProjectState(slug="cast-r1", title="Cast R1", pages=[Page(page_number=1)])

    # Missing hair/species cues fails when require_hair_lock=True (even if name is "Bob")
    with pytest.raises(ValueError, match="canonical_hair_lock is required"):
        upsert_character_profile(
            proj,
            {"id": "bob", "name": "Bob", "default_wardrobe": "black leather jacket"},
            require_hair_lock=True,
        )

    with pytest.raises(ValueError, match="canonical_hair_lock is required"):
        upsert_character_profile(
            proj,
            {"id": "mystery", "name": "Mystery", "default_wardrobe": "navy trenchcoat"},
            require_hair_lock=True,
        )

    # Missing palette cues fails in color mode when require_palette_locks=True
    with pytest.raises(ValueError, match="palette_locks are required"):
        upsert_character_profile(
            proj,
            {"id": "plain", "name": "Plain", "canonical_hair_lock": "ponytail", "default_wardrobe": "jacket"},
            require_hair_lock=True,
            require_palette_locks=True,
        )

    # Monochrome project allows monochrome palette fallback when allow_monochrome_palette=True
    bw_proj = ProjectState(
        slug="cast-bw",
        title="Cast BW",
        render_mode="bw_manga",
        pages=[Page(page_number=1)],
    )
    bw_member = upsert_character_profile(
        bw_proj,
        {"id": "mono", "name": "Mono", "canonical_hair_lock": "short messy hair", "default_wardrobe": "school uniform"},
    )
    assert bw_member.palette_locks == ["monochrome black and white ink"]

    # Successful color upsert auto-extracts locks & persists into project.cast
    kira = upsert_character_profile(
        proj,
        {
            "id": "kira",
            "name": "Kira",
            "chunk1_identity": "sleek silver bob with crimson hair streak",
            "default_wardrobe": "navy trenchcoat",
            "accessories": "gold compass pendant",
        },
    )
    assert "silver bob" in kira.canonical_hair_lock.lower()
    assert any("navy" in p.lower() for p in kira.palette_locks)

    # Palette locks inject cleanly into both prose and Danbooru prompts
    qwen_pos, _ = craft_charsheet_prompts(
        name=kira.name,
        canonical_hair_lock=kira.canonical_hair_lock,
        default_wardrobe=kira.default_wardrobe,
        accessories=kira.accessories,
        palette_locks=kira.palette_locks,
        family="qwen_image",
        sheet_layout="portrait",
    )
    assert "Locked color palette:" in qwen_pos
    assert "navy trenchcoat" in qwen_pos

    noob_pos, _ = craft_charsheet_prompts(
        name=kira.name,
        canonical_hair_lock="short hair",
        default_wardrobe="trenchcoat",
        palette_locks=["crimson hair streak", "navy trenchcoat"],
        family="noobai",
        sheet_layout="portrait",
    )
    assert "crimson hair streak" in noob_pos
    assert "navy trenchcoat" in noob_pos


def test_audit_cast_sheet_cv_blotch_and_palette_lock_checks(tmp_path: Path) -> None:
    member = CastMember(
        id="kira",
        name="Kira",
        canonical_hair_lock="crimson red hair",
        palette_locks=["crimson hair", "navy trenchcoat"],
        default_wardrobe="navy trenchcoat",
        sheet_layout="portrait",
    )

    # 1. Matching crimson hair + navy coat + clean studio background -> PASS
    good_path = _draw_two_region_portrait(
        tmp_path / "kira_good.png",
        hair_rgb=(205, 30, 45),
        coat_rgb=(24, 42, 110),
    )
    rep_good = audit_cast_sheet_image(sheet_path=good_path, member=member, use_vlm=False)
    assert rep_good["passed"] is True
    assert rep_good["hair_lock_ok"] is True
    assert rep_good["palette_lock_ok"] is True
    assert rep_good["artifact_blotch_free_ok"] is True
    assert rep_good["trait_adherence_ok"] is True
    assert rep_good["trait_checklist"] == {
        "hair_color_streak_ok": True,
        "costume_palette_ok": True,
        "artifact_blotches_free_ok": True,
    }

    # 2. Stray isolated blotch (>=48px) in outer margin -> FAIL
    blotch_path = _draw_two_region_portrait(
        tmp_path / "kira_blotch.png",
        hair_rgb=(205, 30, 45),
        coat_rgb=(24, 42, 110),
        blotch_box=(36, 36, 56, 56),  # 20x20 = 400px isolated swatch/blotch in margin
        blotch_rgb=(220, 40, 180),
    )
    rep_blotch = audit_cast_sheet_image(sheet_path=blotch_path, member=member, use_vlm=False)
    assert rep_blotch["passed"] is False
    assert rep_blotch["reroll_recommended"] is True
    assert rep_blotch["artifact_blotch_free_ok"] is False
    assert rep_blotch["trait_adherence_ok"] is False
    assert rep_blotch["trait_checklist"]["artifact_blotches_free_ok"] is False
    assert "stray_artifact_blotches_cv" in rep_blotch["defects"]

    # 3. Wrong hair color (bright green hair instead of crimson) -> FAIL
    wrong_hair = _draw_two_region_portrait(
        tmp_path / "kira_wrong_hair.png",
        hair_rgb=(35, 195, 70),
        coat_rgb=(24, 42, 110),
    )
    rep_wh = audit_cast_sheet_image(sheet_path=wrong_hair, member=member, use_vlm=False)
    assert rep_wh["passed"] is False
    assert rep_wh["reroll_recommended"] is True
    assert rep_wh["hair_lock_ok"] is False
    assert rep_wh["trait_adherence_ok"] is False
    assert rep_wh["trait_checklist"]["hair_color_streak_ok"] is False
    assert "hair_lock_color_mismatch_cv" in rep_wh["defects"]

    # 4. Wrong costume color (green coat instead of navy) -> FAIL
    wrong_coat = _draw_two_region_portrait(
        tmp_path / "kira_wrong_coat.png",
        hair_rgb=(205, 30, 45),
        coat_rgb=(35, 195, 70),
    )
    rep_wc = audit_cast_sheet_image(sheet_path=wrong_coat, member=member, use_vlm=False)
    assert rep_wc["passed"] is False
    assert rep_wc["palette_lock_ok"] is False
    assert rep_wc["trait_adherence_ok"] is False
    assert rep_wc["trait_checklist"]["costume_palette_ok"] is False
    assert "palette_lock_color_mismatch_cv" in rep_wc["defects"]

    # 5. bw_manga render_mode skips chromatic hue checks cleanly
    bw_proj = ProjectState(
        slug="bw-qa",
        title="BW QA",
        render_mode="bw_manga",
        pages=[Page(page_number=1)],
    )
    grey_portrait = _draw_two_region_portrait(
        tmp_path / "kira_bw.png",
        hair_rgb=(45, 45, 45),
        coat_rgb=(90, 90, 90),
    )
    rep_bw = audit_cast_sheet_image(
        sheet_path=grey_portrait,
        member=member,
        use_vlm=False,
        project=bw_proj,
    )
    assert rep_bw["passed"] is True
    assert rep_bw["hair_lock_ok"] is True
    assert rep_bw["palette_lock_ok"] is True
    assert rep_bw["artifact_blotch_free_ok"] is True

    # 6. Stitched 3-view turnaround stays clean of false blotch alarms
    v_front = _draw_two_region_portrait(
        tmp_path / "vf.png", hair_rgb=(205, 30, 45), coat_rgb=(24, 42, 110), size=(640, 960)
    )
    v_side = _draw_two_region_portrait(
        tmp_path / "vs.png", hair_rgb=(205, 30, 45), coat_rgb=(24, 42, 110), size=(640, 960)
    )
    v_back = _draw_two_region_portrait(
        tmp_path / "vb.png", hair_rgb=(205, 30, 45), coat_rgb=(24, 42, 110), size=(640, 960)
    )
    stitched = stitch_turnaround_sheet(
        v_front, v_side, v_back, tmp_path / "kira_turnaround.png", character_name="Kira"
    )
    rep_stitched = audit_cast_sheet_image(sheet_path=stitched, member=member, use_vlm=False)
    assert rep_stitched["artifact_blotch_free_ok"] is True
    assert rep_stitched["hair_lock_ok"] is True
    assert rep_stitched["palette_lock_ok"] is True
    assert rep_stitched["passed"] is True

    # 7. Synthetic 4-quadrant flat-color test image (non-studio background, <= 8 unique RGB colors) skips palette check
    quad_path = tmp_path / "quad_synth.png"
    quad = Image.new("RGB", (1024, 512), (24, 42, 110))
    qd = ImageDraw.Draw(quad)
    qd.rectangle([0, 0, 512, 256], fill=(35, 195, 70))
    qd.rectangle([512, 0, 1024, 256], fill=(220, 180, 40))
    qd.rectangle([0, 256, 512, 512], fill=(120, 40, 180))
    quad.save(quad_path, format="PNG")
    rep_quad = audit_cast_sheet_image(sheet_path=quad_path, member=member, use_vlm=False)
    assert rep_quad["hair_lock_ok"] is True
    assert rep_quad["palette_lock_ok"] is True


def test_cast_sheet_vlm_messages_and_trait_checklist_fail_triggers_reroll(tmp_path: Path) -> None:
    member = CastMember(
        id="kira",
        name="Kira",
        canonical_hair_lock="crimson red hair with silver clip",
        palette_locks=["crimson hair", "navy trenchcoat"],
        default_wardrobe="navy trenchcoat",
        sheet_layout="portrait",
    )
    good_path = _draw_two_region_portrait(
        tmp_path / "kira_vlm.png",
        hair_rgb=(205, 30, 45),
        coat_rgb=(24, 42, 110),
    )

    msgs = build_cast_sheet_vlm_messages(good_path, member, expected_layout="portrait")
    sys_msg = msgs[0]["content"]
    user_msg = msgs[1]["content"][0]["text"]
    assert "hair_color_streak_ok" in sys_msg
    assert "costume_palette_ok" in sys_msg
    assert "artifact_blotches_free_ok" in sys_msg
    assert "crimson red hair with silver clip" in user_msg
    assert "crimson hair, navy trenchcoat" in user_msg

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\n"
        "engines:\n"
        "  - id: vlm-local\n"
        "    name: VLM Local\n"
        "    role: writer\n"
        "    adapter: ollama\n"
        "    endpoint: http://127.0.0.1:11434\n"
        "    default_model: qwen2.5vl:7b\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(cfg_path, tmp_path / "studio.local.yaml")

    class _FakeWriterAdapter:
        def __init__(self, reply_payload: dict[str, Any]) -> None:
            self.payload = reply_payload

        def chat(self, eng: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del eng, messages, kwargs
            return {"content": json.dumps(self.payload), "model": "qwen2.5vl:7b"}

    class _FakeRegistry:
        def __init__(self, adapter: Any) -> None:
            self._adapter = adapter

        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id,
                adapter=eng.adapter,
                status="online",
                online=True,
                models=["qwen2.5vl:7b"],
                vlm_models=["qwen2.5vl:7b"],
                loaded_models=["qwen2.5vl:7b"],
            )

        def get_writer_adapter(self, adapter_type: str) -> Any:
            return self._adapter if adapter_type == "ollama" else None

    # VLM reports pass=true in raw JSON, but fails hair_color_streak_ok -> must fail & recommend reroll
    failing_vlm = _FakeWriterAdapter(
        {
            "pass": True,
            "score": 91,
            "figure_count": 1,
            "row_count": 1,
            "layout_ok": True,
            "studio_background_ok": True,
            "full_body_ok": True,
            "trait_adherence_ok": True,
            "hair_color_streak_ok": False,
            "costume_palette_ok": True,
            "artifact_blotches_free_ok": True,
            "view_consistency_ok": True,
            "art_quality_ok": True,
            "defects": [],
            "reroll_recommended": False,
            "notes": "Hair streak missing.",
        }
    )
    rep = audit_cast_sheet_image(
        sheet_path=good_path,
        member=member,
        config_manager=cfg_mgr,
        engine_registry=_FakeRegistry(failing_vlm),  # type: ignore[arg-type]
        use_vlm=True,
        expected_layout="portrait",
    )
    assert rep["hair_lock_ok"] is False
    assert rep["palette_lock_ok"] is True
    assert rep["artifact_blotch_free_ok"] is True
    assert rep["trait_adherence_ok"] is False
    assert rep["trait_checklist"] == {
        "hair_color_streak_ok": False,
        "costume_palette_ok": True,
        "artifact_blotches_free_ok": True,
    }
    assert rep["passed"] is False
    assert rep["reroll_recommended"] is True
    assert "hair_color_streak_mismatch_vlm" in rep["defects"]
