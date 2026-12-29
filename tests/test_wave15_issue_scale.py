"""Wave 15 tests: Multi-page comic issue hardening — hidden cover inset handling,
cover-aware Page Critic, cover-safe Audio Drama script, Webtoon back-cover inclusion,
Issue-Wide Auto-Polish, Export-All-Formats bundle, and MCP parity."""

from __future__ import annotations

import asyncio
import io
import json
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
from panelpress.audio_service import build_playback_script
from panelpress.mcp_server import PanelPressMCPServer
from panelpress.models import (
    Balloon,
    CastMember,
    CoverMeta,
    LocationProfile,
    Page,
    PanelRender,
    ProjectState,
    SfxItem,
    Slot,
    VlmQaReport,
)
from panelpress.page_critic import audit_composited_page
from panelpress.templates_meta import is_cover_page, is_hidden_cover_inset_slot


def _seed_png(path: Path, color: tuple[int, int, int] = (48, 86, 132), size: tuple[int, int] = (768, 768)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


def _build_7page_issue(app: Any, slug: str = "wave15-issue-01", *, hide_cover_insets: bool = True) -> None:
    store = app.state.project_store
    proj = store.create_project(
        slug=slug,
        title="THE GLASS OBSERVATORY",
        subtitle="Issue #01 — Meridian Fracture",
        issue_badge="ISSUE #01",
        page_count=5,
        include_covers=True,
        reading_direction="ltr",
    )
    proj.synopsis = "When the orbital astrolabe stops mid-eclipse, archivist Lyra races across the clockwork dome."
    proj.cast["lyra"] = CastMember(
        id="lyra",
        name="Lyra Vance",
        canonical_hair_lock="short silver bob with brass hairpins",
        default_wardrobe="indigo surveyor coat with brass astrolabe satchel",
        sheet_paths=["cast/lyra_sheet.png"],
    )
    proj.locations["observatory"] = LocationProfile(
        id="observatory",
        name="Grand Brass Observatory",
        ambient_mood="clockwork_tower",
        sheet_paths=["locations/observatory_sheet.png"],
    )
    pdir = store.project_dir(slug)
    _seed_png(pdir / "cast" / "lyra_sheet.png", (70, 90, 140))
    _seed_png(pdir / "locations" / "observatory_sheet.png", (60, 75, 110))

    # Assign 5 distinct interior templates across Pages 2..6
    interior_templates = [
        "establishing_5panel",
        "dialogue_duel_5panel",
        "turning_point_4panel",
        "climax_resolution_spread",
        "widescreen_3tier_cinema",
    ]
    new_pages: list[Page] = []
    # Page 1: Front Cover
    fc = proj.pages[0]
    fc.cover_meta = CoverMeta(
        cover_title="THE GLASS OBSERVATORY",
        cover_subtitle="MERIDIAN FRACTURE",
        issue_badge="ISSUE #01",
        tagline="One eclipse. Zero seconds left.",
        hide_inset=hide_cover_insets,
    )
    new_pages.append(fc)

    for idx, tpl_id in enumerate(interior_templates, start=2):
        pg = Page(page_number=idx, template_id=tpl_id, scene_header=f"ACT {idx - 1}")
        for sid, sl in pg.slots.items():
            sl.chunks = [f"Lyra in observatory scene p{idx}_{sid}", "", "", ""]
            sl.character_profile_ids = ["lyra"]
            sl.location_id = "observatory"
        # Add sample dialogue & SFX on first slot of each story page
        first_sid = next(iter(pg.slots.keys()))
        pg.slots[first_sid].balloons = [
            Balloon(speaker="Lyra Vance", text=f"Act {idx - 1}: the meridian gear is slipping!")
        ]
        new_pages.append(pg)

    # Page 7: Back Cover Dossier
    bc = proj.pages[-1]
    bc.page_number = 7
    bc.cover_meta = CoverMeta(
        cover_title="THE GLASS OBSERVATORY",
        cover_subtitle="STORY SYNOPSIS",
        issue_badge="ISSUE #01",
        synopsis="Next issue: beneath the shattered glass dome lies the clockmaker's vault.",
        hide_inset=hide_cover_insets,
    )
    new_pages.append(bc)
    proj.pages = new_pages

    # Seed renders for every visible slot (deliberately leaving hidden cover inset s2 unrendered!)
    for pg in proj.pages:
        for sid, sl in pg.slots.items():
            if is_hidden_cover_inset_slot(pg, sid):
                continue
            rel = f"panels/p{pg.page_number}_{sid}.png"
            _seed_png(pdir / rel, (45 + pg.page_number * 10, 75, 115))
            ren = PanelRender(
                render_id=f"r_p{pg.page_number}_{sid}",
                engine_id="blueprint-local",
                model="test-model",
                seed=100 + pg.page_number,
                image_path=rel,
                width=768,
                height=768,
                qa_report=VlmQaReport(
                    passed=True,
                    score=92,
                    vlm_mode="vlm_hybrid",
                    vlm_model="test-vlm",
                    ocr_baked_text_detected=False,
                ),
            )
            sl.renders = [ren]
            sl.active_render_id = ren.render_id

    store.save_project(proj)


def test_wave15_hidden_cover_inset_diagnostics_ready_and_continuity(tmp_path: Path) -> None:
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["capabilities"]["issue_auto_polish"] is True
        assert health["capabilities"]["export_all_issue_formats"] is True
        assert health["capabilities"]["spread_reader_rtl"] is True

        _build_7page_issue(app, "wave15-issue-01", hide_cover_insets=True)

        # Verify helper accurately identifies cover pages and hidden inset s2 only
        proj = app.state.project_store.get_project("wave15-issue-01")
        assert is_cover_page(proj.pages[0]) is True
        assert is_cover_page(proj.pages[1]) is False
        assert is_cover_page(proj.pages[6]) is True
        assert is_hidden_cover_inset_slot(proj.pages[0], "s1") is False
        assert is_hidden_cover_inset_slot(proj.pages[0], "s2") is True
        assert is_hidden_cover_inset_slot(proj.pages[6], "s2") is True
        assert is_hidden_cover_inset_slot(proj.pages[1], "s2") is False

        # Composite all 7 pages
        for pn in range(1, 8):
            cr = client.post(f"/api/projects/wave15-issue-01/pages/{pn}/composite", json={})
            assert cr.status_code == 200

        # Diagnostics must exclude hidden cover insets s2 from total_slots and reach ready!
        diag = client.get("/api/projects/wave15-issue-01/diagnostics").json()
        assert diag["ok"] is True
        # Page 1: 1 visible, Pages 2..6: 5+5+4+4+3 = 21, Page 7: 1 visible => 23 total visible slots!
        assert diag["slots_rendered"] == "23/23"
        assert diag["slots_qa_passed"] == "23/23"
        assert diag["status"] == "ready"
        assert diag["readiness_score"] >= 90
        assert not any(
            it.get("code") == "slot_unrendered" for it in diag["issues"]
        )
        assert diag["pages"][0]["rendered"] == "1/1"
        assert diag["pages"][6]["rendered"] == "1/1"

        # Continuity progression sheet must report 23 visible panels (no blank hidden s2 tiles)
        cont = client.post("/api/projects/wave15-issue-01/export/continuity").json()
        assert cont["ok"] is True
        assert cont["panel_count"] == 23
        assert cont["rendered_panel_count"] == 23


def test_wave15_cover_aware_page_critic_no_cross_cover_drift(tmp_path: Path) -> None:
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        _build_7page_issue(app, "wave15-critic-cov", hide_cover_insets=True)
        store = app.state.project_store
        pdir = store.project_dir("wave15-critic-cov")
        proj = store.get_project("wave15-critic-cov")

        # Make Front Cover (Page 1) very bright (240, 240, 240) and Page 2 very dark (18, 22, 28)
        # sharing character "lyra" — must NOT trigger cross-panel tone drift across Cover/Interior boundary!
        proj.pages[0].slots["s1"].character_profile_ids = ["lyra"]
        proj.pages[0].slots["s1"].location_id = "observatory"
        _seed_png(pdir / "panels" / "p1_s1.png", (242, 242, 242))
        _seed_png(pdir / "panels" / "p2_s1.png", (18, 22, 28))
        for sid in proj.pages[1].slots:
            _seed_png(pdir / "panels" / f"p2_{sid}.png", (18, 22, 28))
        store.save_project(proj)

        for pn in (1, 2):
            r = client.post(f"/api/projects/wave15-critic-cov/pages/{pn}/composite", json={})
            assert r.status_code == 200
            rep = r.json()["critic_report"]
            assert rep["passed"] is True
            assert rep["cross_panel_consistency_ok"] is True
            assert not any(
                i["code"] == "cross_panel_consistency_drift" for i in rep["issues"]
            )

        # Direct call with adjacent cover page also skips cross-cover comparison
        fresh = store.get_project("wave15-critic-cov")
        rep2 = audit_composited_page(
            fresh.pages[1],
            pdir / "pages" / "page_002.png",
            {},
            adjacent_page=fresh.pages[0],
            project=fresh,
            project_dir=pdir,
            use_vlm=False,
        )
        assert rep2.cross_panel_consistency_ok is True
        # Adjacent page's own internal drift in a different scene bucket must NEVER blame target page!
        fresh.pages[2].slots["s1"].location_id = "observatory"
        fresh.pages[2].slots["s2"].location_id = "observatory"
        _seed_png(pdir / "panels" / "p3_s1.png", (20, 20, 20))
        _seed_png(pdir / "panels" / "p3_s2.png", (235, 235, 235))
        # Page 4 uses a different location/bucket, so Page 3's internal observatory drift cannot blame Page 4
        fresh.locations["vault"] = LocationProfile(
            id="vault", name="Vault", lighting_mood="cyan_vault", ambient_mood="storm_rooftop"
        )
        for sl in fresh.pages[3].slots.values():
            sl.location_id = "vault"
        rep4 = audit_composited_page(
            fresh.pages[3],
            pdir / "pages" / "page_002.png",
            {},
            adjacent_page=fresh.pages[2],
            project=fresh,
            project_dir=pdir,
            use_vlm=False,
        )
        assert rep4.cross_panel_consistency_ok is True
        assert not any(i.code == "cross_panel_consistency_drift" for i in rep4.issues)


def test_wave15_audio_script_none_cover_meta_and_blank_cover_fallback(tmp_path: Path) -> None:
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    store = app.state.project_store
    proj = store.create_project(
        slug="wave15-cover-audio",
        title="",
        subtitle="",
        page_count=1,
        include_covers=True,
    )
    pdir = store.project_dir("wave15-cover-audio")
    # Deliberately set cover_meta = None on both covers and empty title/synopsis
    proj.title = ""
    proj.subtitle = ""
    proj.synopsis = ""
    proj.pages[0].cover_meta = None
    proj.pages[0].composite_path = "pages/page_001.png"
    proj.pages[-1].cover_meta = None
    proj.pages[-1].composite_path = "pages/page_003.png"
    _seed_png(pdir / "pages" / "page_001.png")
    _seed_png(pdir / "pages" / "page_003.png")
    store.save_project(proj)

    # Must NOT raise AttributeError and must emit silent_panel hold beats for both covers
    script = build_playback_script(proj, pdir)
    cover_beats = [b for b in script["beats"] if b.get("is_cover")]
    assert len(cover_beats) == 2
    assert cover_beats[0]["cover_role"] == "front"
    assert cover_beats[0]["kind"] == "silent_panel"
    assert cover_beats[1]["cover_role"] == "back"
    assert cover_beats[1]["kind"] == "silent_panel"


def test_wave15_webtoon_includes_back_cover_and_export_all_and_auto_polish_issue(
    tmp_path: Path,
) -> None:
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        _build_7page_issue(app, "wave15-full-issue", hide_cover_insets=True)
        store = app.state.project_store
        proj = store.get_project("wave15-full-issue")
        # Inject non-canonical mood SFX on pages 2 and 4 so issue-wide auto-polish repairs both!
        proj.pages[1].slots["s1"].sfx = [SfxItem(text="TENSION")]
        proj.pages[3].slots["s1"].sfx = [SfxItem(text="MYSTERY")]
        store.save_project(proj)

        # Validation edge cases on issue-wide auto-polish
        assert client.post("/api/projects/wave15-full-issue/auto-polish", json={"page_numbers": []}).status_code == 400
        assert client.post("/api/projects/wave15-full-issue/auto-polish", json={"page_numbers": [99]}).status_code == 404

        # Sync Issue-Wide Auto-Polish across all 7 pages
        pol = client.post("/api/projects/wave15-full-issue/auto-polish", json={"use_vlm": False})
        assert pol.status_code == 200
        pdata = pol.json()
        assert pdata["ok"] is True
        assert pdata["pages_polished"] == 7
        assert pdata["total_fixes"] >= 2
        assert pdata["all_passed"] is True
        assert pdata["min_score"] >= 90

        # Async Issue-Wide Auto-Polish on subset of pages
        pol_async = client.post(
            "/api/projects/wave15-full-issue/auto-polish",
            json={"page_numbers": [1, 7], "async_mode": True},
        )
        assert pol_async.status_code == 202
        jid = pol_async.json()["job_id"]
        for _ in range(50):
            st = client.get(f"/api/jobs/{jid}").json()
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert st["status"] == "completed"
        assert st["result"]["pages_polished"] == 2

        # Webtoon with include_covers=True must be taller than include_covers=False (includes BOTH front & back cover!)
        wt_with = client.post(
            "/api/projects/wave15-full-issue/export/webtoon",
            json={"width": 800, "slice_height": 1280, "mode": "panels", "include_covers": True},
        ).json()
        wt_without = client.post(
            "/api/projects/wave15-full-issue/export/webtoon",
            json={"width": 800, "slice_height": 1280, "mode": "panels", "include_covers": False},
        ).json()
        # Two full B5 covers scaled to 800px wide add ~2 * 1135 = ~2270px of vertical height
        assert wt_with["total_height"] >= wt_without["total_height"] + 1800

        # Validation edge cases on export/all
        assert client.post("/api/projects/wave15-full-issue/export/all", json={"page_numbers": []}).status_code == 400
        assert client.post("/api/projects/wave15-full-issue/export/all", json={"page_numbers": [42]}).status_code == 404

        # Export-All-Formats bundle (PDF + CBZ + Webtoon + Continuity + Audio Drama WAV)
        exp = client.post(
            "/api/projects/wave15-full-issue/export/all",
            json={"include_covers": True, "include_audio_drama": True, "include_music": False},
        )
        assert exp.status_code == 200
        edata = exp.json()
        assert edata["ok"] is True
        assert edata["page_count"] == 7
        assert set(edata["formats_exported"]) == {"pdf", "cbz", "webtoon", "continuity", "audio_drama"}
        assert edata["pdf"]["page_count"] == 7
        assert edata["cbz"]["comic_info_xml_valid"] is True
        assert edata["webtoon"]["slice_count"] >= 4
        assert edata["continuity"]["rendered_panel_count"] == 23
        assert edata["audio_drama"]["path"].endswith(".wav")

        # Verify CBZ ComicInfo.xml has FrontCover + 5 Story + BackCover
        pdir = store.project_dir("wave15-full-issue")
        with zipfile.ZipFile(pdir / edata["cbz"]["path"], "r") as zf:
            root = ET.fromstring(zf.read("ComicInfo.xml"))
            types = [node.attrib["Type"] for node in root.findall("./Pages/Page")]
            assert types == ["FrontCover", "Story", "Story", "Story", "Story", "Story", "BackCover"]

        # Verify Webtoon ZIP manifest & slice bounds
        with zipfile.ZipFile(pdir / edata["webtoon"]["path"], "r") as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert manifest["width"] == 800
            for s in manifest["slices"]:
                with Image.open(io.BytesIO(zf.read(s["filename"]))) as im:
                    assert im.width == 800
                    assert im.height <= 1280

        # Diagnostics now exposes audio_drama_path alongside PDF/CBZ/Webtoon/Continuity
        diag = client.get("/api/projects/wave15-full-issue/diagnostics").json()
        assert diag["exports"]["pdf_path"] is not None
        assert diag["exports"]["cbz_path"] is not None
        assert diag["exports"]["webtoon_zip_path"] is not None
        assert diag["exports"]["continuity_sheet_path"] is not None
        assert diag["exports"]["audio_drama_path"] is not None

        # Async Export-All-Formats (2-page subset for fast deterministic poll)
        exp_async = client.post(
            "/api/projects/wave15-full-issue/export/all",
            json={"page_numbers": [1, 2], "async_mode": True},
        )
        assert exp_async.status_code == 202
        ejid = exp_async.json()["job_id"]
        for _ in range(200):
            est = client.get(f"/api/jobs/{ejid}").json()
            if est["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert est["status"] == "completed"
        assert "pdf" in est["result"]["formats_exported"]


def test_wave15_mcp_issue_tools_registered_and_executable(tmp_path: Path) -> None:
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    _build_7page_issue(app, "wave15-mcp-issue", hide_cover_insets=True)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        server = PanelPressMCPServer(
            lambda: httpx.AsyncClient(transport=transport, base_url="http://testserver")
        )
        try:
            tools = server.list_tools()
            names = {t["name"] for t in tools}
            assert "auto_polish_issue" in names
            assert "export_all_issue_formats" in names
            assert len(tools) >= 70

            pol_res = await server.call_tool(
                "auto_polish_issue",
                {"slug": "wave15-mcp-issue", "use_vlm": False},
            )
            assert pol_res.get("isError") is not True
            pol_json = json.loads(pol_res["content"][0]["text"])
            assert pol_json["pages_polished"] == 7

            exp_res = await server.call_tool(
                "export_all_issue_formats",
                {"slug": "wave15-mcp-issue", "include_covers": True},
            )
            assert exp_res.get("isError") is not True
            exp_json = json.loads(exp_res["content"][0]["text"])
            assert set(exp_json["formats_exported"]) >= {"pdf", "cbz", "webtoon", "continuity"}
        finally:
            await server.aclose()

    asyncio.run(_run())


def test_wave15_page_critic_vlm_reconciles_rgb_lighting_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When VLM spread inspection confirms character identity across dramatic lighting
    (e.g. backlit skylight vs shadowed closeup), crude RGB-patch heuristics should not
    override the VLM and fail the page; offline/deterministic mode remains strict.
    """
    from panelpress import page_critic

    pdir = tmp_path / "proj"
    dark_img = pdir / "panels" / "p2_s1.png"
    bright_img = pdir / "panels" / "p2_s2.png"
    page_img = pdir / "pages" / "page_002.png"
    _seed_png(dark_img, (20, 30, 60))
    _seed_png(bright_img, (240, 210, 120))
    _seed_png(page_img, (128, 128, 128))

    page = Page(
        page_number=2,
        template_id="establishing_5panel",
        composite_path="pages/page_002.png",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_id="p2_s1",
                panel_type="character",
                character_profile_ids=["lyra"],
                location_id="dome",
                active_render_id="r1",
                renders=[
                    PanelRender(
                        render_id="r1",
                        image_path="panels/p2_s1.png",
                        width=512,
                        height=512,
                        seed=1,
                        engine_id="sdxl",
                        model="test",
                    )
                ],
            ),
            "s2": Slot(
                slot_id="s2",
                panel_id="p2_s2",
                panel_type="character",
                character_profile_ids=["lyra"],
                location_id="dome",
                active_render_id="r2",
                renders=[
                    PanelRender(
                        render_id="r2",
                        image_path="panels/p2_s2.png",
                        width=512,
                        height=512,
                        seed=2,
                        engine_id="sdxl",
                        model="test",
                    )
                ],
            ),
            "s3": Slot(slot_id="s3", panel_id="p2_s3"),
            "s4": Slot(slot_id="s4", panel_id="p2_s4"),
            "s5": Slot(slot_id="s5", panel_id="p2_s5"),
        },
    )
    proj = ProjectState(
        slug="vlm-light-reconcile",
        cast={"lyra": CastMember(id="lyra", name="Lyra")},
        locations={"dome": LocationProfile(id="dome", name="Dome", lighting_mood="dramatic_dome")},
        pages=[page],
    )

    # Offline deterministic mode still strictly flags high RGB spread
    det_rep = audit_composited_page(
        page, page_img, {}, project=proj, project_dir=pdir, use_vlm=False
    )
    assert det_rep.cross_panel_consistency_ok is False
    assert any(i.code == "cross_panel_consistency_drift" for i in det_rep.issues)

    # VLM hybrid confirming identity reconciles the pre-VLM RGB heuristic
    monkeypatch.setattr(
        page_critic,
        "_run_vlm_spread_critic",
        lambda **_kw: (
            {
                "cross_panel_consistency_ok": True,
                "notes": "Lyra maintains identical hair, coat, and goggles across shadow and backlight.",
                "issues": [],
            },
            "test-vlm",
        ),
    )
    vlm_ok_rep = audit_composited_page(
        page,
        page_img,
        {},
        project=proj,
        project_dir=pdir,
        config_manager=object(),
        engine_registry=object(),
        use_vlm=True,
    )
    assert vlm_ok_rep.mode == "vlm_hybrid"
    assert vlm_ok_rep.cross_panel_consistency_ok is True
    assert vlm_ok_rep.passed is True
    assert not any(i.code == "cross_panel_consistency_drift" for i in vlm_ok_rep.issues)

    # VLM hybrid rejecting identity still fails strictly
    monkeypatch.setattr(
        page_critic,
        "_run_vlm_spread_critic",
        lambda **_kw: (
            {
                "cross_panel_consistency_ok": False,
                "notes": "Lyra's coat color changed.",
                "issues": [],
            },
            "test-vlm",
        ),
    )
    vlm_fail_rep = audit_composited_page(
        page,
        page_img,
        {},
        project=proj,
        project_dir=pdir,
        config_manager=object(),
        engine_registry=object(),
        use_vlm=True,
    )
    assert vlm_fail_rep.cross_panel_consistency_ok is False
    assert vlm_fail_rep.passed is False

    # Truncated VLM output returning empty `{}` must NOT falsely set mode="vlm_hybrid"
    monkeypatch.setattr(
        page_critic,
        "_run_vlm_spread_critic",
        lambda **_kw: ({}, "qwen4-truncated"),
    )
    empty_vlm_rep = audit_composited_page(
        page,
        page_img,
        {},
        project=proj,
        project_dir=pdir,
        config_manager=object(),
        engine_registry=object(),
        use_vlm=True,
    )
    assert empty_vlm_rep.mode == "deterministic_local"
    assert empty_vlm_rep.vlm_model is None
    assert empty_vlm_rep.cross_panel_consistency_ok is False

    # Contradictory VLM output (cross_panel_consistency_ok=True PLUS a VLM drift issue) must NOT falsely pass
    monkeypatch.setattr(
        page_critic,
        "_run_vlm_spread_critic",
        lambda **_kw: (
            {
                "cross_panel_consistency_ok": True,
                "notes": "Almost consistent except coat color.",
                "issues": [
                    {
                        "code": "cross_panel_consistency_drift",
                        "slot_id": "s2",
                        "message": "Lyra's coat shifted from navy to crimson.",
                    }
                ],
            },
            "test-vlm",
        ),
    )
    contradictory_rep = audit_composited_page(
        page,
        page_img,
        {},
        project=proj,
        project_dir=pdir,
        config_manager=object(),
        engine_registry=object(),
        use_vlm=True,
    )
    assert contradictory_rep.mode == "vlm_hybrid"
    assert contradictory_rep.cross_panel_consistency_ok is False
    assert contradictory_rep.passed is False


def test_wave15_vlm_spread_critic_skips_empty_json_candidate_and_raises_qwen4_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from panelpress import page_critic
    from panelpress.models import EngineConfig

    page_img = tmp_path / "page_002.png"
    _seed_png(page_img, (80, 90, 110))
    page = Page(page_number=2, template_id="establishing_5panel")

    eng1 = EngineConfig(
        id="tiiny-qwen4",
        name="Tiiny",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:9999",
        default_model="orcarouter/Qwen4-35B-A3B-Uncensored",
    )
    eng2 = EngineConfig(
        id="fallback-lm",
        name="Fallback",
        role="writer",
        adapter="openai_compat",
        endpoint="http://127.0.0.1:9998",
        default_model="fallback-vlm",
    )
    calls: list[dict[str, Any]] = []

    class _Adapter1:
        def chat(self, _eng: Any, _msgs: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append({"eng": "tiiny", **kwargs})
            # Simulate truncated <think> with no JSON object
            return {"content": "<think>Inspecting panel 1...", "model": eng1.default_model}

    class _Adapter2:
        def chat(self, _eng: Any, _msgs: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append({"eng": "fallback", **kwargs})
            return {
                "content": '{"cross_panel_consistency_ok": true, "notes": "Clean spread", "issues": []}',
                "model": eng2.default_model,
            }

    class _Reg:
        def get_writer_adapter(self, adapter_name: str) -> Any:
            return _Adapter1() if adapter_name == "tiiny_ai" else _Adapter2()

    monkeypatch.setattr(
        "panelpress.qa_service._discover_vlm_candidates",
        lambda _cm, _er: ([(eng1, eng1.default_model), (eng2, eng2.default_model)], {}, "ok"),
    )
    monkeypatch.setattr("panelpress.qa_service.is_tiiny_art_mode_active", lambda: False)

    parsed, used = page_critic._run_vlm_spread_critic(
        page=page,
        page_image_path=page_img,
        adjacent_page=None,
        project_dir=tmp_path,
        config_manager=object(),
        engine_registry=_Reg(),
    )
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 2048
    assert used == "fallback-vlm"
    assert parsed == {"cross_panel_consistency_ok": True, "notes": "Clean spread", "issues": []}


def test_wave15_dedup_page_numbers_webtoon_pages_covers_progress_and_chapter_steps(
    tmp_path: Path,
) -> None:
    from panelpress.api.pages_export import IssueAutoPolishBody, _execute_auto_polish_issue

    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        _build_7page_issue(app, "wave15-edge-cases", hide_cover_insets=True)

        # Duplicate page_numbers in export/all must be deduplicated cleanly (2 pages, not 3!)
        dup_exp = client.post(
            "/api/projects/wave15-edge-cases/export/all",
            json={"page_numbers": [1, 1, 2], "include_covers": True},
        )
        assert dup_exp.status_code == 200
        dup_data = dup_exp.json()
        assert dup_data["page_count"] == 2
        assert dup_data["pdf"]["page_count"] == 2
        assert dup_data["cbz"]["page_count"] == 2

        # Webtoon mode="pages" with include_covers=False skips front & back covers
        wt_pages_inc = client.post(
            "/api/projects/wave15-edge-cases/export/webtoon",
            json={"width": 800, "slice_height": 1280, "mode": "pages", "include_covers": True},
        ).json()
        wt_pages_exc = client.post(
            "/api/projects/wave15-edge-cases/export/webtoon",
            json={"width": 800, "slice_height": 1280, "mode": "pages", "include_covers": False},
        ).json()
        assert wt_pages_inc["total_height"] >= wt_pages_exc["total_height"] + 1800

        # Subset issue auto-polish progress reports "Page 7 (2/2)", never "Page 7/2"
        progress_events: list[dict[str, Any]] = []
        _execute_auto_polish_issue(
            app_state=app.state,
            clean_slug="wave15-edge-cases",
            req=IssueAutoPolishBody(page_numbers=[1, 7], use_vlm=False),
            progress_cb=progress_events.append,
        )
        details = [str(ev.get("detail") or "") for ev in progress_events]
        assert any("Page 7 (2/2)" in d for d in details), details
        assert not any("Page 7/2" in d for d in details), details

        # ChapterProductionManager._estimate_total_steps excludes hidden cover inset slots s2
        proj = app.state.project_store.get_project("wave15-edge-cases")
        pdir = app.state.project_store.project_dir("wave15-edge-cases")
        steps = app.state.chapter_manager._estimate_total_steps(
            proj,
            pdir,
            page_start=None,
            page_end=None,
            run_qa=True,
            run_audio=False,
            export_pdf=False,
            force_rerender=False,
            completed_slots=set(),
        )
        # 0 missing sheets + 0 pending renders + 23 visible QA slots + 7 composite steps = 30 (NOT 32!)
        assert steps == 30
