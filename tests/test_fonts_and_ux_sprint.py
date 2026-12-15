"""Tests for the 14-font OSS typography catalog, take rollback endpoint, and dialogue-aware VLM QA."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.app import create_app
from panelpress.compositor.fonts import (
    FONT_CATALOG,
    FONT_CATALOG_BY_ID,
    get_comic_font,
    get_sfx_font,
    get_title_font,
)
from panelpress.models import Balloon, Caption, PanelRender, SfxItem, Slot, VlmQaReport
from panelpress.qa_service import build_vlm_critic_messages

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def _make_client(tmp_path: Path) -> tuple[TestClient, Path]:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    loc_path = tmp_path / "studio.local.yaml"
    proj_dir = tmp_path / "projects"
    app = create_app(
        config_path=cfg_path,
        local_config_path=loc_path,
        projects_dir=proj_dir,
    )
    return TestClient(app), proj_dir


def test_all_14_bundled_fonts_present_attributed_and_pillow_loadable() -> None:
    assert len(FONT_CATALOG) == 14
    expected_ids = {
        "comic_neue",
        "comic_relief",
        "bangers",
        "luckiest_guy",
        "mouse_memoirs",
        "acme",
        "creepster",
        "bubblegum_sans",
        "mystery_quest",
        "walter_turncoat",
        "mclaren",
        "patrick_hand_sc",
        "patrick_hand",
        "dekko",
    }
    assert set(FONT_CATALOG_BY_ID.keys()) == expected_ids

    repo_fonts = REPO_ROOT / "fonts"
    pkg_fonts = REPO_ROOT / "src" / "panelpress" / "fonts"
    repo_notice = (repo_fonts / "NOTICE").read_text(encoding="utf-8")
    pkg_notice = (pkg_fonts / "NOTICE").read_text(encoding="utf-8")
    assert repo_notice == pkg_notice

    for entry in FONT_CATALOG:
        reg = entry["regular_file"]
        assert (repo_fonts / reg).is_file(), f"Missing repo font {reg}"
        assert (pkg_fonts / reg).is_file(), f"Missing package font {reg}"
        assert reg in repo_notice, f"Missing {reg} in NOTICE"
        bold = entry.get("bold_file")
        if bold:
            assert (repo_fonts / bold).is_file(), f"Missing repo bold font {bold}"
            assert (pkg_fonts / bold).is_file(), f"Missing package bold font {bold}"
            assert bold in repo_notice, f"Missing {bold} in NOTICE"

        f_comic = get_comic_font(20, bold=True, font_id=entry["id"])
        f_sfx = get_sfx_font(32, font_id=entry["id"])
        f_title = get_title_font(36, font_id=entry["id"])
        assert f_comic is not None
        assert f_sfx is not None
        assert f_title is not None


def test_fonts_api_lists_all_fonts_and_serves_ttf_safely(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)

    resp = client.get("/api/fonts")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert len(data["fonts"]) == 14
    ids = {f["id"] for f in data["fonts"]}
    assert "creepster" in ids
    assert "walter_turncoat" in ids
    assert "comic_relief" in ids

    ttf_resp = client.get("/api/fonts/Creepster-Regular.ttf")
    assert ttf_resp.status_code == 200
    assert ttf_resp.content[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"true")

    missing_resp = client.get("/api/fonts/NotARealFont.ttf")
    assert missing_resp.status_code == 404

    trav_resp = client.get("/api/fonts/..%2Fpyproject.toml")
    assert trav_resp.status_code == 404


def test_project_font_persistence_validation_and_custom_composite(tmp_path: Path) -> None:
    client, proj_dir = _make_client(tmp_path)

    bad = client.post(
        "/api/projects",
        json={"title": "Bad Fonts", "dialogue_font": "comic_sans_ms"},
    )
    assert bad.status_code == 422

    created = client.post(
        "/api/projects",
        json={
            "title": "Horror Zine",
            "slug": "horror-zine",
            "dialogue_font": "comic_relief",
            "sfx_font": "creepster",
            "title_font": "walter_turncoat",
            "default_image_engine_id": "blueprint-local",
        },
    )
    assert created.status_code == 201
    proj = created.json()["project"]
    assert proj["dialogue_font"] == "comic_relief"
    assert proj["sfx_font"] == "creepster"
    assert proj["title_font"] == "walter_turncoat"

    bad_patch = client.patch(
        "/api/projects/horror-zine",
        json={"sfx_font": "unknown_font"},
    )
    assert bad_patch.status_code == 422

    # Populate s1 with blueprint render + dialogue/sfx and composite using custom project fonts
    patch_res = client.patch(
        "/api/projects/horror-zine/pages/1",
        json={
            "slots": {
                "s1": {
                    "chunks": ["detective", "raincoat", "closeup", "dark alley"],
                    "balloons": [{"id": "b1", "speaker": "KAI", "text": "Look out behind you!"}],
                    "sfx": [{"id": "x1", "text": "CREEEAK!"}],
                }
            }
        },
    )
    assert patch_res.status_code == 200
    ren_res = client.post(
        "/api/projects/horror-zine/slots/s1/render?page_number=1",
        json={"engine_id": "blueprint-local"},
    )
    assert ren_res.status_code == 200

    comp_res = client.post("/api/projects/horror-zine/pages/1/composite", json={})
    assert comp_res.status_code == 200
    comp_path = proj_dir / "horror-zine" / comp_res.json()["composite_path"]
    assert comp_path.is_file()
    with Image.open(comp_path) as im:
        assert im.size == (1280, 1816)
        assert im.mode == "RGB"


def test_active_render_rollback_endpoint_and_auto_recomposite(tmp_path: Path) -> None:
    client, proj_dir = _make_client(tmp_path)
    create_res = client.post(
        "/api/projects",
        json={
            "title": "Take Rollback Demo",
            "slug": "take-rollback",
            "default_image_engine_id": "blueprint-local",
        },
    )
    assert create_res.status_code == 201

    # Seed two distinct blueprint renders for slot s1
    r1 = client.post(
        "/api/projects/take-rollback/slots/s1/render?page_number=1",
        json={"engine_id": "blueprint-local", "seed": 101},
    ).json()
    r2 = client.post(
        "/api/projects/take-rollback/slots/s1/render?page_number=1",
        json={"engine_id": "blueprint-local", "seed": 202},
    ).json()
    r1_id = r1["render"]["render_id"]
    r2_id = r2["render"]["render_id"]
    assert r1_id != r2_id

    # Composite page first so take rollback triggers auto-recomposite
    comp = client.post("/api/projects/take-rollback/pages/1/composite", json={})
    assert comp.status_code == 200

    # Roll back to take 1
    sw = client.post(
        "/api/projects/take-rollback/slots/s1/active-render",
        json={"page_number": 1, "render_id": r1_id},
    )
    assert sw.status_code == 200
    sw_data = sw.json()
    assert sw_data["slot"]["active_render_id"] == r1_id
    assert sw_data["recomposited"] is True
    assert (proj_dir / "take-rollback" / "pages" / "page_001.png").is_file()

    # Telemetry logged the switch
    tel = client.get("/api/telemetry/recent?slug=take-rollback").json()
    assert any(e["event"] == "slot.active_render_switched" for e in tel["events"])

    # Unknown render_id -> 404
    nf = client.post(
        "/api/projects/take-rollback/slots/s1/active-render",
        json={"page_number": 1, "render_id": "ren_does_not_exist"},
    )
    assert nf.status_code == 404

    # Lock slot -> 409 unless override_locked=True
    lock_res = client.post(
        "/api/projects/take-rollback/slots/s1/lock",
        json={"page_number": 1, "locked": True},
    )
    assert lock_res.status_code == 200
    locked_sw = client.post(
        "/api/projects/take-rollback/slots/s1/active-render",
        json={"page_number": 1, "render_id": r2_id},
    )
    assert locked_sw.status_code == 409


def test_vlm_critic_messages_include_dialogue_captions_and_sfx(tmp_path: Path) -> None:
    panel_path = tmp_path / "panel.png"
    crop_path = tmp_path / "crop.png"
    im = Image.new("RGB", (640, 640), (32, 48, 64))
    draw = ImageDraw.Draw(im)
    draw.rectangle([120, 120, 520, 520], fill=(220, 180, 140))
    im.save(panel_path, "PNG")
    im.crop((0, 0, 512, 512)).save(crop_path, "PNG")

    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="character",
        shot_scale="medium_shot",
        chunks=["Kai", "coat", "looking left", "alley"],
        balloons=[Balloon(id="b1", speaker="Kai", text="Stay back!")],
        captions=[Caption(id="c1", text="Midnight in Sector 4")],
        sfx=[SfxItem(id="x1", text="KRASH!")],
        renders=[
            PanelRender(
                render_id="r1",
                engine_id="blueprint-local",
                image_path="panels/p1_s1.png",
                crop_512_path="crops/p1_s1.png",
                width=640,
                height=640,
                seed=1,
                qa_report=VlmQaReport(width=640, height=640),
            )
        ],
    )

    messages, count = build_vlm_critic_messages(panel_path, crop_path, slot)
    assert count == 2
    sys_msg = messages[0]["content"]
    user_text = messages[1]["content"][0]["text"]
    assert "dialogue/captions/SFX" in sys_msg
    assert 'Balloon (Kai): "Stay back!"' in user_text
    assert 'Caption: "Midnight in Sector 4"' in user_text
    assert 'SFX: "KRASH!"' in user_text
