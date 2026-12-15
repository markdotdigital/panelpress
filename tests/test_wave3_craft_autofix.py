"""Tests for Wave 3 expressive balloon styles, RTL lettering placement, monochrome SFX, and 1-click Auto-Fix."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
from panelpress.compositor.koma import render_koma_page
from panelpress.models import Balloon, CastMember, SfxItem
from panelpress.project_store import ProjectStore


def test_expressive_balloons_and_rtl_monochrome_sfx(tmp_path: Path) -> None:
    panel_img = tmp_path / "panel.png"
    Image.new("RGB", (896, 832), (28, 32, 42)).save(panel_img, "PNG")
    out_page = tmp_path / "rtl_styles.png"
    spec = {
        "page_number": 1,
        "template_id": "turning_point_4panel",
        "scene_header": "MANGA CRAFT",
        "panels": [
            {
                "panel_id": "p1_s1",
                "image_path": str(panel_img),
                "balloons": [
                    Balloon(speaker="Rue", text="Wait!", style="shout").model_dump(mode="python"),
                ],
                "captions": [],
                "sfx": [SfxItem(text="CRACK", color="#fd79a8").model_dump(mode="python")],
            },
            {
                "panel_id": "p1_s2",
                "image_path": str(panel_img),
                "balloons": [
                    Balloon(speaker="Rue", text="Is he bluffing?", style="thought").model_dump(mode="python"),
                ],
                "captions": [],
                "sfx": [],
            },
            {
                "panel_id": "p1_s3",
                "image_path": str(panel_img),
                "balloons": [
                    Balloon(speaker="Owl", text="Quietly now.", style="whisper").model_dump(mode="python"),
                ],
                "captions": [],
                "sfx": [],
            },
            {
                "panel_id": "p1_s4",
                "image_path": str(panel_img),
                "balloons": [],
                "captions": [],
                "sfx": [],
            },
        ],
    }
    meta: dict = {}
    render_koma_page(
        spec,
        out_page,
        comic_title="CRAFT TEST",
        metadata_out=meta,
        render_mode="bw_manga",
        reading_direction="rtl",
    )
    assert out_page.is_file()
    with Image.open(out_page) as im:
        assert im.size == (1280, 1816)


def test_autofix_endpoint_keeps_better_candidate_and_preserves_original_on_regression(
    monkeypatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(config_path=cfg_path, local_config_path=local_cfg, projects_dir=projects_dir)
    client = TestClient(app)

    res = client.post(
        "/api/projects",
        json={"slug": "autofix-test", "title": "Autofix Demo", "initial_template": "turning_point_4panel"},
    )
    assert res.status_code == 201

    store = ProjectStore(projects_dir)
    proj = store.get_project("autofix-test")
    proj.cast["mara"] = CastMember(
        id="mara",
        name="Mara",
        canonical_hair_lock="long silver braid, amber prosthetic eye",
        default_wardrobe="charcoal trenchcoat",
        negative_hair_bans=["short black hair"],
    )
    proj.pages[0].slots["s1"].character_profile_ids = ["mara"]
    proj.pages[0].slots["s1"].chunks = ["Mara standing", "trenchcoat", "holding key", "dark alley"]
    store.save_project(proj)

    r_init = client.post("/api/projects/autofix-test/slots/s1/render?page_number=1", json={"page_number": 1})
    assert r_init.status_code == 200
    init_rid = r_init.json()["render"]["render_id"]

    # Stamp failing initial qa_report (score=62) onto init_rid
    pjson_init = json.loads((projects_dir / "autofix-test" / "project.json").read_text(encoding="utf-8"))
    pjson_init["pages"][0]["slots"]["s1"]["renders"][0]["qa_report"] = {
        "passed": False,
        "score": 45,
        "finger_anatomy_ok": False,
        "facial_coherence_ok": True,
        "prompt_adherence_ok": False,
        "identity_match_ok": False,
        "defects": ["garbled baked text signage", "muddled finger grip"],
        "notes": "baked text on sign",
        "width": 896,
        "height": 832,
        "mean_luma": 120.0,
        "edge_energy": 14.0,
        "vlm_mode": "tiiny_vlm",
    }
    (projects_dir / "autofix-test" / "project.json").write_text(json.dumps(pjson_init), encoding="utf-8")

    # Mock run_slot_qa to return 90 on 1st autofix candidate, then 55 on 2nd autofix candidate
    qa_scores = iter([
        {
            "ok": True,
            "qa_report": {
                "passed": True,
                "score": 90,
                "finger_anatomy_ok": True,
                "facial_coherence_ok": True,
                "prompt_adherence_ok": True,
                "identity_match_ok": True,
                "defects": [],
                "notes": "Clean panel",
                "width": 896,
                "height": 832,
                "mean_luma": 120.0,
                "edge_energy": 14.0,
                "vlm_mode": "tiiny_vlm",
            },
        },
        # Second autofix regression test: existing 90 vs worse candidate 55
        {
            "ok": True,
            "qa_report": {
                "passed": False,
                "score": 55,
                "finger_anatomy_ok": False,
                "facial_coherence_ok": True,
                "prompt_adherence_ok": True,
                "identity_match_ok": True,
                "defects": ["worse hands"],
                "notes": "regression",
                "width": 896,
                "height": 832,
                "mean_luma": 120.0,
                "edge_energy": 14.0,
                "vlm_mode": "tiiny_vlm",
            },
        },
    ])

    def fake_run_qa(*_args, **_kwargs):
        return next(qa_scores)

    monkeypatch.setattr("panelpress.qa_service.run_slot_qa", fake_run_qa)

    fix1 = client.post("/api/projects/autofix-test/pages/1/slots/s1/autofix", json={"page_number": 1})
    assert fix1.status_code == 200
    d1 = fix1.json()
    assert d1["kept_candidate"] is True
    assert d1["previous_score"] == 45
    assert d1["new_score"] == 90
    assert d1["final_render_id"] != init_rid
    assert len(d1["applied_fixes"]) >= 3
    better_rid = d1["final_render_id"]

    # Stamp qa_report onto active render in project.json so 2nd autofix compares against score=90
    pjson = json.loads((projects_dir / "autofix-test" / "project.json").read_text(encoding="utf-8"))
    for r in pjson["pages"][0]["slots"]["s1"]["renders"]:
        if r["render_id"] == better_rid:
            r["qa_report"] = d1["qa_report"]
    (projects_dir / "autofix-test" / "project.json").write_text(json.dumps(pjson), encoding="utf-8")

    # Second autofix produces worse candidate (55 < 90) -> must revert active_render_id to better_rid!
    fix2 = client.post("/api/projects/autofix-test/pages/1/slots/s1/autofix", json={"page_number": 1})
    assert fix2.status_code == 200
    d2 = fix2.json()
    assert d2["kept_candidate"] is False
    assert d2["previous_score"] == 90
    assert d2["new_score"] == 55
    assert d2["final_render_id"] == better_rid


def test_sfx_avoids_centered_face_and_torso_and_honors_manual_coords(tmp_path: Path) -> None:
    panel_img = tmp_path / "portrait_panel.png"
    Image.new("RGB", (896, 832), (34, 38, 52)).save(panel_img, "PNG")
    out_page = tmp_path / "sfx_face_avoid.png"
    center_face = [0.38, 0.14, 0.62, 0.36]
    spec = {
        "page_number": 1,
        "template_id": "turning_point_4panel",
        "scene_header": "SFX GUARD",
        "panels": [
            {
                "panel_id": "p1_s1",
                "image_path": str(panel_img),
                "face_bbox": center_face,
                "face_bboxes": [center_face],
                "balloons": [],
                "captions": [],
                "sfx": [SfxItem(text="CRICKETS", position="center").model_dump(mode="python")],
            },
            {
                "panel_id": "p1_s2",
                "image_path": str(panel_img),
                "face_bbox": center_face,
                "face_bboxes": [center_face],
                "balloons": [],
                "captions": [],
                "sfx": [SfxItem(text="WHOOSH", position="auto").model_dump(mode="python")],
            },
            {
                "panel_id": "p1_s3",
                "image_path": str(panel_img),
                "face_bbox": center_face,
                "face_bboxes": [center_face],
                "balloons": [],
                "captions": [],
                "sfx": [
                    SfxItem(text="BAM", position="center", coords=[0.5, 0.5]).model_dump(mode="python")
                ],
            },
            {
                "panel_id": "p1_s4",
                "image_path": str(panel_img),
                "balloons": [],
                "captions": [],
                "sfx": [],
            },
        ],
    }
    meta: dict = {}
    render_koma_page(spec, out_page, comic_title="SFX GUARD", metadata_out=meta)
    assert out_page.is_file()

    by_id = {p["panel_id"]: p for p in meta["panel_lettering"]}
    corners = {"top_left", "top_right", "bottom_left", "bottom_right"}
    assert by_id["p1_s1"]["resolved_sfx"][0]["resolved_position"] in corners
    assert by_id["p1_s2"]["resolved_sfx"][0]["resolved_position"] in corners
    assert by_id["p1_s3"]["resolved_sfx"][0]["resolved_position"] == "coords"


def test_showrunner_system_prompt_prefers_flux3_and_prop_consistency() -> None:
    from panelpress.models import Page, ProjectState
    from panelpress.showrunner import _build_system_prompt

    proj = ProjectState(
        slug="prompt-check",
        title="Prompt Check",
        pages=[Page(page_number=1, template_id="turning_point_4panel", scene_header="OPEN")],
    )
    sys_prompt = _build_system_prompt(proj, 5, 1, None)
    assert "prefer `flux_3_klein_q8p.ckpt` when installed" in sys_prompt
    assert "sunglasses pushed up on hair" in sys_prompt

