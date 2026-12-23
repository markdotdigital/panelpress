"""Unit tests for Wave 2 clean-room craft library, new templates, style presets, and lint advisories."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
from panelpress.compositor.koma import render_koma_page
from panelpress.craft_library import (
    format_craft_guide_for_prompt,
    load_craft_library,
    recommend_craft_bundle,
)
from panelpress.models import Balloon, Page, PanelRender, ProjectState, Slot
from panelpress.script_lint import lint_project_script
from panelpress.style_presets import resolve_style_preset
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W, recommend_template_for_beat

NEW_TEMPLATES = (
    "widescreen_3tier_cinema",
    "splash_hero_2beat",
    "asymmetric_6panel_grid",
    "vertical_drop_3panel",
    "silent_decompression_4panel",
    "inset_bleed_reveal_3panel",
)


def test_six_new_templates_render_canonical_b5_pages(tmp_path: Path) -> None:
    panel_img = tmp_path / "panel.png"
    Image.new("RGB", (1024, 768), (52, 84, 128)).save(panel_img)
    for tpl_id in NEW_TEMPLATES:
        assert tpl_id in KOMA_TEMPLATES
        meta = KOMA_TEMPLATES[tpl_id]
        slots = {}
        for spec in meta["slots"]:
            nw, nh = spec["native_size"]
            assert nw % 64 == 0 and nh % 64 == 0
            slots[spec["slot_id"]] = Slot(
                slot_id=spec["slot_id"],
                panel_id=f"p1_{spec['slot_id']}",
                chunks=["wide establishing framing", "warm rim light", "quiet pause", "inked comic"],
                panel_type="environment",
                active_render_id="ren_1",
                renders=[
                    PanelRender(
                        render_id="ren_1",
                        image_path="panel.png",
                        width=1024,
                        height=768,
                        seed=1,
                        engine_id="blueprint-local",
                    )
                ],
            )
        page = Page(
            page_number=1,
            template_id=tpl_id,
            scene_header="Test Beat",
            slots=slots,
        )
        out = render_koma_page(
            page,
            tmp_path / f"{tpl_id}.png",
            project_root=tmp_path,
        )
        with Image.open(out) as im:
            assert im.size == (PAGE_W, PAGE_H)
            assert im.mode == "RGB"

    assert recommend_template_for_beat(scene_header="Quiet widescreen horizon drive") == "widescreen_3tier_cinema"
    assert recommend_template_for_beat(scene_header="Scale-dwarfing arrival splash") == "splash_hero_2beat"
    assert recommend_template_for_beat(scene_header="Tower vertical drop fall") == "vertical_drop_3panel"


def test_style_presets_fix_cyberpunk_2d_and_modern_anime() -> None:
    p_2d = resolve_style_preset("cyberpunk_neon")
    assert p_2d is not None
    assert p_2d["id"] == "cyberpunk_2d_comic"
    assert "not photorealistic" in p_2d["visual_dna"].lower()

    p_hyper = resolve_style_preset("cyberpunk_hyperreal")
    assert p_hyper is not None
    assert p_hyper["id"] == "cyberpunk_hyperreal"

    p_anime = resolve_style_preset("modern_anime")
    assert p_anime is not None
    assert p_anime["id"] == "modern_anime"

    for extra_id in (
        "indie_widescreen_scifi",
        "graphic_noir_chiaroscuro",
        "kinetic_ink_action",
        "watercolor_fable",
    ):
        pr = resolve_style_preset(extra_id)
        assert pr is not None and pr["id"] == extra_id


def test_craft_library_loads_merges_local_and_serves_api(tmp_path: Path) -> None:
    lib = load_craft_library()
    assert len(lib["camera_composition_recipes"]) >= 12
    assert len(lib["lighting_color_recipes"]) >= 10
    assert len(lib["dialogue_pacing_rules"]) >= 5
    assert len(lib["page_rhythm_patterns"]) >= 4

    bundle = recommend_craft_bundle(style_preset="graphic_noir_chiaroscuro", beat_type="reveal", library=lib)
    assert bundle["camera_composition"]
    assert bundle["lighting_color"]

    prompt_txt = format_craft_guide_for_prompt(style_preset="indie_widescreen_scifi", library=lib)
    assert "Modern Comic Cinematography" in prompt_txt
    assert len(prompt_txt) < 2800

    # Local override merge
    local_yaml = tmp_path / "craft_recipes.local.yaml"
    local_yaml.write_text(
        yaml.safe_dump(
            {
                "camera_composition_recipes": [
                    {
                        "id": "custom_local_shot",
                        "label": "Custom Local Shot",
                        "directive": "Keep horizon at bottom sixth.",
                        "styles": ["any"],
                        "beats": ["opening"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    merged = load_craft_library(local_path=local_yaml)
    assert merged["has_local_overrides"] is True
    assert any(r.get("id") == "custom_local_shot" for r in merged["camera_composition_recipes"])

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        f"server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n  - id: blueprint-local\n    name: BP\n    role: image\n    adapter: blueprint\n    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    client = TestClient(app)
    resp = client.get("/api/craft/recipes?style_preset=indie_widescreen_scifi&beat_type=opening")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["has_local_overrides"] is True
    assert body["counts"]["camera_composition"] >= 12
    assert "recommended" in body


def test_script_lint_emits_non_blocking_craft_advisories() -> None:
    slots = {
        "s1": Slot(
            slot_id="s1",
            panel_id="p1_s1",
            panel_type="character",
            shot_scale="medium_shot",
            chunks=["hero standing", "room", "talking", "comic style"],
            balloons=[
                Balloon(
                    speaker="Hero",
                    text=" ".join(["word"] * 32),
                )
            ],
        ),
        "s2": Slot(
            slot_id="s2",
            panel_id="p1_s2",
            panel_type="character",
            shot_scale="medium_shot",
            chunks=["sidekick wide horizon view", "warm amber glow", "nodding", "comic"],
        ),
        "s3": Slot(
            slot_id="s3",
            panel_id="p1_s3",
            panel_type="character",
            shot_scale="medium_shot",
            chunks=["hero low-angle silhouette", "cool shadows", "turning", "comic"],
        ),
    }
    proj = ProjectState(
        slug="craft-lint-test",
        title="Craft Lint Test",
        pages=[Page(page_number=1, template_id="widescreen_3tier_cinema", slots=slots)],
    )
    report = lint_project_script(proj, auto_clean=False)
    codes = {i.code for i in report.issues}
    assert report.passed is True  # All craft advisories are non-blocking warnings
    assert "overwordy_balloon" in codes
    assert "monotonous_shot_scale" in codes
    assert "flat_visual_direction" in codes
