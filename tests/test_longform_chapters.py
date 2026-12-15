"""Comprehensive tests for PanelPress Longform Chapter Engine ("PanelPress Chapters")."""

from __future__ import annotations

import copy
import time
from pathlib import Path

from fastapi.testclient import TestClient

from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.approval_gate import ApprovalRequiredError
from panelpress.chapter_runner import ChapterProductionManager
from panelpress.config import ConfigManager
from panelpress.models import (
    Balloon,
    CastMember,
    ChapterProductionJob,
    ChapterSceneBeat,
    ContinuityState,
    EngineConfig,
    GuardPolicy,
    LocationProfile,
    Page,
    ProjectState,
    Slot,
)
from panelpress.project_store import ProjectStore
from panelpress.render_service import (
    RenderService,
    resolve_slot_reference_images,
    select_hybrid_chapter_model,
)
from panelpress.showrunner import (
    _apply_state_mutation_in_place,
    _build_story_context_block,
    _execute_single_action,
    _rollback_scoped_changes,
    _stage_action_from_tool,
)
from panelpress.sse import SSEBus

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def _make_app_ctx(tmp_path: Path) -> tuple[TestClient, ConfigManager, ProjectStore, SSEBus, EngineRegistry]:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    loc_path = tmp_path / "studio.local.yaml"
    proj_dir = tmp_path / "projects"
    app = create_app(config_path=cfg_path, local_config_path=loc_path, projects_dir=proj_dir)
    return (
        TestClient(app),
        app.state.config_manager,
        app.state.project_store,
        app.state.sse_bus,
        app.state.engine_registry,
    )


def test_legacy_project_json_loads_with_chapter_defaults() -> None:
    legacy_payload = {
        "schema_version": 1,
        "slug": "legacy-issue",
        "title": "Legacy Issue",
        "pages": [
            {
                "page_number": 1,
                "template_id": "turning_point_4panel",
                "scene_header": "ACT ONE",
                "slots": {
                    f"s{i}": {
                        "slot_id": f"s{i}",
                        "panel_id": f"p1_s{i}",
                        "panel_type": "character",
                        "shot_scale": "medium_shot",
                        "chunks": [f"beat {i}", "", "", ""],
                    }
                    for i in range(1, 5)
                },
            }
        ],
    }
    proj = ProjectState.model_validate(legacy_payload)
    assert proj.locations == {}
    assert proj.chapter_outline == []
    assert isinstance(proj.continuity, ContinuityState)
    assert proj.pages[0].slots["s1"].location_id is None


def test_windowed_story_context_eliminates_12page_cutoff(tmp_path: Path) -> None:
    pages = [
        Page(
            page_number=n,
            template_id="turning_point_4panel",
            scene_header=f"Scene Page {n}",
            slots={
                f"s{i}": Slot(
                    slot_id=f"s{i}",
                    panel_id=f"p{n}_s{i}",
                    chunks=[f"unique_beat_p{n}_s{i}", "", "", ""],
                    balloons=[Balloon(speaker="Vex", text=f"Line p{n} s{i}")] if i == 1 else [],
                    location_id="canal_dock" if i == 1 else None,
                )
                for i in range(1, 5)
            },
        )
        for n in range(1, 21)
    ]
    proj = ProjectState(
        slug="twenty-pager",
        title="Twenty Page Chapter",
        synopsis="Full 20-page graphic novel chapter.",
        locations={
            "canal_dock": LocationProfile(
                id="canal_dock",
                name="Canal Nine Dock",
                visual_description="Wet concrete seawall, holographic koi banners",
                lighting_mood="cyan & magenta neon rain",
            )
        },
        chapter_outline=[
            ChapterSceneBeat(
                act=2,
                title="Midpoint Standoff",
                page_start=14,
                page_end=18,
                location_id="canal_dock",
                character_ids=["vex"],
                dramatic_goal="Protect the glass drive",
            )
        ],
        continuity=ContinuityState(
            current_time_of_day="midnight",
            weather="heavy neon rain",
            active_location_id="canal_dock",
            character_states={"vex": "soaked jacket, holding glass drive"},
            plot_facts=["Biometric tracer armed inside drive"],
            last_updated_page=15,
        ),
        pages=pages,
    )

    ctx = _build_story_context_block(proj, active_page=16)
    assert "Location Bible:" in ctx
    assert "canal_dock (Canal Nine Dock" in ctx
    assert "Chapter Outline:" in ctx
    assert "Midpoint Standoff" in ctx
    assert "Continuity Ledger (updated p15):" in ctx
    assert "Biometric tracer armed inside drive" in ctx

    # No 12-page cutoff: all pages 1..20 appear
    for n in range(1, 21):
        assert f"P{n} [" in ctx, f"Page {n} missing from context block"

    # Full detail appears inside [active_page - 2 .. active_page + 2] + Page 1
    assert "unique_beat_p16_s4" in ctx
    assert "loc=canal_dock" in ctx
    assert 'lettering: "Line p14 s1"' in ctx
    # Distant pages (e.g. page 5) use compact summary instead of verbose per-slot dump
    assert 'lettering: "Line p5 s1"' not in ctx


def test_showrunner_longform_tools_staging_exec_and_rollback(tmp_path: Path) -> None:
    _client, cfg_mgr, store, sse_bus, reg = _make_app_ctx(tmp_path)
    proj = store.create_project(slug="longform-sr", title="Longform Test")
    render_svc = RenderService(
        config_manager=cfg_mgr,
        project_store=store,
        sse_bus=sse_bus,
        engine_registry=reg,
    )
    working = proj.model_copy(deep=True)
    installed_loras: list[str] = []
    pdir = store.project_dir("longform-sr")

    # 1. plan_chapter_outline
    res_out = _apply_state_mutation_in_place(
        working,
        "plan_chapter_outline",
        {
            "scenes": [
                {
                    "act": 1,
                    "title": "Rain on Canal Nine",
                    "page_start": 1,
                    "page_end": 2,
                    "location_id": "canal_dock",
                    "character_ids": ["vex"],
                    "dramatic_goal": "Courier drops off package",
                    "pacing_mode": "decompressed",
                }
            ]
        },
        config_manager=cfg_mgr,
        installed_loras=installed_loras,
        project_dir=pdir,
    )
    assert res_out["ok"] is True
    assert len(working.chapter_outline) == 1
    assert working.chapter_outline[0].title == "Rain on Canal Nine"

    # 2. manage_location_bible upsert + bind
    _apply_state_mutation_in_place(
        working,
        "manage_location_bible",
        {
            "action": "upsert",
            "location_id": "canal_dock",
            "name": "Canal Nine Dock",
            "visual_description": "Neon lantern market beside black canal",
            "lighting_mood": "Rainy magenta and cyan",
        },
        config_manager=cfg_mgr,
        installed_loras=installed_loras,
        project_dir=pdir,
    )
    assert "canal_dock" in working.locations

    _apply_state_mutation_in_place(
        working,
        "manage_location_bible",
        {
            "action": "bind",
            "location_id": "canal_dock",
            "page_number": 1,
            "slot_id": "s1",
        },
        config_manager=cfg_mgr,
        installed_loras=installed_loras,
        project_dir=pdir,
    )
    assert working.pages[0].slots["s1"].location_id == "canal_dock"

    # 3. update_continuity_ledger
    _apply_state_mutation_in_place(
        working,
        "update_continuity_ledger",
        {
            "current_time_of_day": "01:30 AM",
            "weather": "drizzle",
            "active_location_id": "canal_dock",
            "character_states": {"vex": "wet coat, holding silver case"},
            "add_plot_facts": ["Case timer armed"],
            "last_updated_page": 1,
        },
        config_manager=cfg_mgr,
        installed_loras=installed_loras,
        project_dir=pdir,
    )
    assert working.continuity.character_states["vex"] == "wet coat, holding silver case"
    assert working.continuity.plot_facts == ["Case timer armed"]

    # Persist state and test render_location_sheet stage + execute + rollback
    store.save_project(working)
    backup = store.get_project("longform-sr")
    pa_loc, stage_res = _stage_action_from_tool(
        "render_and_composite",
        {"action": "render_location_sheet", "location_id": "canal_dock", "engine_id": "blueprint-local"},
        working_project=backup.model_copy(deep=True),
        persisted_project=backup,
        config_manager=cfg_mgr,
        engine_registry=reg,
        project_dir=pdir,
    )
    assert stage_res["staged"] is True
    exec_res = _execute_single_action(
        pa_loc,
        slug="longform-sr",
        override_locked=False,
        config_manager=cfg_mgr,
        project_store=store,
        sse_bus=sse_bus,
        engine_registry=reg,
        render_service=render_svc,
    )
    assert exec_res["ok"] is True
    after_exec = store.get_project("longform-sr")
    assert len(after_exec.locations["canal_dock"].sheet_paths) == 1
    plate_file = pdir / after_exec.locations["canal_dock"].sheet_paths[0]
    assert plate_file.is_file()

    _rollback_scoped_changes(store, "longform-sr", backup, [pa_loc])
    after_rb = store.get_project("longform-sr")
    assert after_rb.locations["canal_dock"].sheet_paths == []


def test_location_ref_injection_and_hybrid_model_routing(tmp_path: Path) -> None:
    pdir = tmp_path / "proj"
    (pdir / "cast").mkdir(parents=True, exist_ok=True)
    (pdir / "locations").mkdir(parents=True, exist_ok=True)
    cast_a = pdir / "cast" / "vex.png"
    cast_b = pdir / "cast" / "sable.png"
    loc_img = pdir / "locations" / "koi_pawn.png"
    for p in (cast_a, cast_b, loc_img):
        p.write_bytes(b"png")

    proj = ProjectState(
        slug="hybrid-test",
        title="Hybrid Test",
        cast={
            "vex": CastMember(id="vex", name="Vex", sheet_paths=["cast/vex.png"]),
            "sable": CastMember(id="sable", name="Sable", sheet_paths=["cast/sable.png"]),
        },
        locations={
            "koi_pawn": LocationProfile(
                id="koi_pawn",
                name="Koi Pawn",
                sheet_paths=["locations/koi_pawn.png"],
            )
        },
        pages=[
            Page(page_number=1, template_id="front_cover_hero"),
            Page(page_number=2, template_id="escalation_hero_insets"),
            Page(page_number=3, template_id="turning_point_4panel"),
        ],
    )

    env_slot = Slot(
        slot_id="s1",
        panel_id="p2_s1",
        panel_type="environment",
        location_id="koi_pawn",
        chunks=["Empty pawn shop", "", "", ""],
    )
    env_refs, _ = resolve_slot_reference_images(env_slot, proj, pdir, model_name="qwen_image_2.1_turbo_q8p.ckpt")
    assert env_refs == [loc_img]

    # Single-char dialogue keeps cast sheet only unless multi-ref moodboard model
    char_slot = Slot(
        slot_id="s2",
        panel_id="p2_s2",
        panel_type="character",
        character_profile_ids=["vex", "sable"],
        location_id="koi_pawn",
        chunks=["Vex and Sable argue", "", "", ""],
    )
    qwen_refs, _ = resolve_slot_reference_images(char_slot, proj, pdir, model_name="qwen_image_2.1_turbo_q8p.ckpt")
    assert qwen_refs == [cast_a, cast_b]

    flux_refs, _ = resolve_slot_reference_images(char_slot, proj, pdir, model_name="flux_3_klein_q8p.ckpt")
    assert flux_refs == [cast_a, cast_b, loc_img]

    installed = [
        "qwen_image_2.1_turbo_q8p.ckpt",
        "qwen_image_2.1_q8p.ckpt",
        "flux_3_klein_q8p.ckpt",
        "z_image_turbo_1.0_q8p.ckpt",
    ]
    assert (
        select_hybrid_chapter_model(
            page=proj.pages[0],
            slot=proj.pages[0].slots["s1"],
            project=proj,
            pdir=pdir,
            installed_models=installed,
        )
        == "qwen_image_2.1_q8p.ckpt"
    )
    assert (
        select_hybrid_chapter_model(
            page=proj.pages[1],
            slot=char_slot,
            project=proj,
            pdir=pdir,
            installed_models=installed,
        )
        == "flux_3_klein_q8p.ckpt"
    )
    single_slot = Slot(
        slot_id="s3",
        panel_id="p3_s3",
        panel_type="character",
        character_profile_ids=["vex"],
        chunks=["Vex smiles", "", "", ""],
    )
    assert (
        select_hybrid_chapter_model(
            page=proj.pages[2],
            slot=single_slot,
            project=proj,
            pdir=pdir,
            installed_models=installed,
        )
        == "qwen_image_2.1_turbo_q8p.ckpt"
    )
    env_no_ref = Slot(slot_id="s4", panel_id="p3_s4", panel_type="environment", chunks=["Skybridge", "", "", ""])
    assert (
        select_hybrid_chapter_model(
            page=proj.pages[2],
            slot=env_no_ref,
            project=proj,
            pdir=pdir,
            installed_models=installed,
        )
        == "z_image_turbo_1.0_q8p.ckpt"
    )
    assert (
        select_hybrid_chapter_model(
            page=proj.pages[1],
            slot=env_slot,
            project=proj,
            pdir=pdir,
            installed_models=installed,
        )
        == "qwen_image_2.1_turbo_q8p.ckpt"
    )


def _wait_for_job(mgr: ChapterProductionManager, slug: str, timeout: float = 15.0) -> ChapterProductionJob:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = mgr.get_status(slug)
        if job is not None and job.status in {"completed", "failed", "paused", "paused_approval", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for chapter production job")


def test_chapter_runner_e2e_blueprint_and_restart_recovery(tmp_path: Path) -> None:
    client, cfg_mgr, store, sse_bus, reg = _make_app_ctx(tmp_path)
    proj = store.create_project(slug="chapter-bp", title="Blueprint Chapter")
    proj.cast["vex"] = CastMember(id="vex", name="Vex", default_wardrobe="coat")
    proj.locations["dock"] = LocationProfile(id="dock", name="Canal Dock", visual_description="Wet concrete pier")
    for sid, sl in proj.pages[0].slots.items():
        sl.chunks = [f"Vex stands on dock ({sid})", "dark coat", "looking out", "neon canal"]
        sl.character_profile_ids = ["vex"]
        sl.location_id = "dock"
    store.save_project(proj)

    start_resp = client.post(
        "/api/projects/chapter-bp/chapter/start",
        json={"routing_mode": "hybrid", "run_qa": True, "run_audio": True, "export_pdf": True},
    )
    assert start_resp.status_code == 200
    mgr: ChapterProductionManager = client.app.state.chapter_manager
    done_job = _wait_for_job(mgr, "chapter-bp", timeout=20.0)
    assert done_job.status == "completed"
    assert done_job.stage == "completed"
    assert len(done_job.completed_slots) == 4
    assert len(done_job.qa_audited_slots) == 4

    fresh = store.get_project("chapter-bp")
    pdir = store.project_dir("chapter-bp")
    assert len(fresh.cast["vex"].sheet_paths) == 1
    assert len(fresh.locations["dock"].sheet_paths) == 1
    assert fresh.pages[0].composite_path is not None
    assert (pdir / fresh.pages[0].composite_path).is_file()
    assert fresh.pdf_path is not None
    assert (pdir / fresh.pdf_path).is_file()

    # Simulate server restart recovery: write status="running" with no live worker thread -> get_status -> "paused"
    stale_job = copy.deepcopy(done_job)
    stale_job.status = "running"
    stale_job.stage = "render_pages"
    stale_job.finished_at = None
    mgr._save_job(stale_job)
    recovered = mgr.get_status("chapter-bp")
    assert recovered is not None
    assert recovered.status == "paused"
    assert "restarted" in (recovered.paused_reason or "").lower()

    # Resume skips already-rendered slots cleanly
    res_resp = client.post("/api/projects/chapter-bp/chapter/resume")
    assert res_resp.status_code == 200
    resumed_done = _wait_for_job(mgr, "chapter-bp", timeout=15.0)
    assert resumed_done.status == "completed"


def test_chapter_runner_pauses_cleanly_on_protected_node_approval(tmp_path: Path, monkeypatch) -> None:
    client, cfg_mgr, store, _sse_bus, _reg = _make_app_ctx(tmp_path)
    prot_eng = EngineConfig(
        id="protected-dt",
        name="Protected DT",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="http://127.0.0.1:17859",
        default_model="qwen_image_2.1_turbo_q8p.ckpt",
        guard_policy=GuardPolicy(require_human_approval=True),
    )
    cfg_mgr.upsert_engine(prot_eng)
    proj = store.create_project(slug="chapter-prot", title="Protected Chapter")
    for sl in proj.pages[0].slots.values():
        sl.chunks = ["Hero scene", "jacket", "running", "alley"]
    store.save_project(proj)

    def _raise_approval(*args, **kwargs):
        raise ApprovalRequiredError(
            "Human approval lease required for protected-dt",
            engine_id="protected-dt",
            panel_id="p1_s1",
            job_id=None,
            scope="window",
            reason="Human approval lease required for protected-dt",
        )

    mgr: ChapterProductionManager = client.app.state.chapter_manager
    monkeypatch.setattr(mgr.render_service, "_check_protected_node", _raise_approval)
    monkeypatch.setattr(mgr.engine_registry, "cached_probe", lambda eng: None)
    monkeypatch.setattr(mgr.engine_registry, "probe", lambda eng: None)

    resp = client.post(
        "/api/projects/chapter-prot/chapter/start",
        json={"engine_id": "protected-dt", "run_qa": False, "run_audio": False, "export_pdf": False},
    )
    assert resp.status_code == 200
    paused = _wait_for_job(mgr, "chapter-prot", timeout=10.0)
    assert paused.status == "paused_approval", f"status={paused.status!r} error={paused.error!r} reason={paused.paused_reason!r}"
    assert paused.paused_engine_id == "protected-dt"
    assert "human approval" in (paused.paused_reason or "").lower()


def test_chapters_rest_endpoints_locations_outline_continuity(tmp_path: Path) -> None:
    client, _cfg, _store, _bus, _reg = _make_app_ctx(tmp_path)
    create_resp = client.post("/api/projects", json={"slug": "rest-ch", "title": "REST Chapters"})
    assert create_resp.status_code == 201

    loc_resp = client.post(
        "/api/projects/rest-ch/locations",
        json={
            "id": "alley_nine",
            "name": "Alley Nine",
            "visual_description": "Steam vents and fire escapes",
            "lighting_mood": "Amber sodium vapor",
        },
    )
    assert loc_resp.status_code == 200
    assert "alley_nine" in loc_resp.json()["project"]["locations"]

    plate_resp = client.post(
        "/api/projects/rest-ch/locations/alley_nine/sheet",
        json={"engine_id": "blueprint-local"},
    )
    assert plate_resp.status_code == 200
    assert plate_resp.json()["location_id"] == "alley_nine"
    assert len(plate_resp.json()["project"]["locations"]["alley_nine"]["sheet_paths"]) == 1

    out_resp = client.put(
        "/api/projects/rest-ch/chapter/outline",
        json={
            "scenes": [
                {
                    "act": 1,
                    "title": "Opening Alley",
                    "page_start": 1,
                    "page_end": 1,
                    "location_id": "alley_nine",
                }
            ]
        },
    )
    assert out_resp.status_code == 200
    assert out_resp.json()["chapter_outline"][0]["title"] == "Opening Alley"

    cont_resp = client.put(
        "/api/projects/rest-ch/chapter/continuity",
        json={
            "current_time_of_day": "dawn",
            "weather": "fog",
            "active_location_id": "alley_nine",
            "character_states": {"hero": "exhausted"},
            "plot_facts": ["Escaped the alley"],
            "last_updated_page": 1,
        },
    )
    assert cont_resp.status_code == 200
    assert cont_resp.json()["continuity"]["weather"] == "fog"

    del_resp = client.delete("/api/projects/rest-ch/locations/alley_nine")
    assert del_resp.status_code == 200
    assert del_resp.json()["project"]["locations"] == {}


def test_chapter_runner_passes_override_locked_to_autofix(
    tmp_path: Path, monkeypatch
) -> None:
    """Strict-signature regression check for ChapterProductionManager -> autofix_slot_from_qa."""
    import panelpress.chapter_runner as cr_mod

    client, _cfg, store, _sse_bus, _reg = _make_app_ctx(tmp_path)
    proj = store.create_project(slug="autofix-sig", title="Autofix Sig")
    for sid, sl in proj.pages[0].slots.items():
        sl.chunks = [f"Hero {sid}", "jacket", "smirking sideways", "alley"]
    store.save_project(proj)

    seen_calls: list[tuple[str, bool]] = []

    def _fake_run_slot_qa(*, slug: str, slot_id_or_panel_id: str, **kwargs):
        del slug, kwargs
        return {"qa_report": {"passed": slot_id_or_panel_id != "s1"}}

    def _strict_autofix(
        *,
        slug: str,
        slot_id_or_panel_id: str,
        page_number: int | None,
        engine_id: str | None,
        override_locked: bool,
        config_manager,
        project_store,
        engine_registry,
        render_service,
    ):
        del slug, page_number, engine_id, config_manager, project_store, engine_registry, render_service
        seen_calls.append((slot_id_or_panel_id, override_locked))
        return {"ok": True}

    monkeypatch.setattr(cr_mod, "run_slot_qa", _fake_run_slot_qa)
    monkeypatch.setattr(cr_mod, "autofix_slot_from_qa", _strict_autofix)

    resp = client.post(
        "/api/projects/autofix-sig/chapter/start",
        json={"routing_mode": "hybrid", "run_qa": True, "run_audio": False, "export_pdf": False},
    )
    assert resp.status_code == 200
    mgr: ChapterProductionManager = client.app.state.chapter_manager
    done = _wait_for_job(mgr, "autofix-sig", timeout=20.0)
    assert done.status == "completed"
    assert not done.qa_warnings
    assert seen_calls == [("s1", False)]
    assert done.qa_autofixed_slots == ["p1_s1"]


def test_chapter_runner_hybrid_ignores_uniform_project_model_but_honors_per_slot_override(
    tmp_path: Path, monkeypatch
) -> None:
    """Uniform set_project_model keeps hybrid routing active; distinct slot overrides still win."""
    from panelpress.adapters.base import AdapterRenderResult
    from panelpress.models import PanelRender
    from panelpress.project_store import _build_default_page

    client, cfg_mgr, store, _sse_bus, _reg = _make_app_ctx(tmp_path)
    dt_eng = EngineConfig(
        id="dt-hybrid-test",
        name="DT Hybrid Test",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="http://127.0.0.1:17859",
        default_model="flux_3_klein_q8p.ckpt",
        guard_policy=GuardPolicy(require_human_approval=False),
    )
    cfg_mgr.upsert_engine(dt_eng)

    proj = store.create_project(
        slug="hybrid-uniform",
        title="Hybrid Uniform",
        initial_template="front_cover_hero",
        page_count=1,
        default_image_engine_id="dt-hybrid-test",
    )
    proj.pages.append(
        _build_default_page(
            page_number=2,
            template_id="turning_point_4panel",
            scene_header="PAGE 2",
            project_title="Hybrid Uniform",
            issue_badge="ISSUE #01",
        )
    )
    proj.cast["sofia"] = CastMember(
        id="sofia",
        name="Sofia",
        default_wardrobe="satin dress",
        sheet_paths=["cast/sofia.png"],
    )
    proj.cast["lucas"] = CastMember(
        id="lucas",
        name="Lucas",
        default_wardrobe="linen shirt",
        sheet_paths=["cast/lucas.png"],
    )
    pdir = store.project_dir("hybrid-uniform")
    (pdir / "cast").mkdir(parents=True, exist_ok=True)
    for fn in ("sofia.png", "lucas.png"):
        from PIL import Image

        Image.new("RGB", (640, 896), (200, 180, 160)).save(pdir / "cast" / fn)

    # Stamp uniform model on every slot (simulating swap_models(set_project_model, ...))
    for pg in proj.pages:
        for sl in pg.slots.values():
            sl.model = "flux_3_klein_q8p.ckpt"
    proj.pages[0].slots["s1"].chunks = ["Sofia and Lucas on terrace", "glam", "embrace", "twilight"]
    proj.pages[0].slots["s1"].character_profile_ids = ["sofia", "lucas"]
    proj.pages[0].slots["s2"].chunks = ["Glass of wine", "closeup", "glow", "terrace"]
    proj.pages[0].slots["s2"].character_profile_ids = ["sofia"]
    for sid, sl in proj.pages[1].slots.items():
        sl.chunks = [f"Sofia {sid}", "dress", "smiling", "balcony"]
        sl.character_profile_ids = ["sofia"]
    store.save_project(proj)

    mgr: ChapterProductionManager = client.app.state.chapter_manager
    installed = [
        "qwen_image_2.1_q8p.ckpt",
        "qwen_image_2.1_turbo_q8p.ckpt",
        "flux_3_klein_q8p.ckpt",
    ]
    monkeypatch.setattr(
        mgr.engine_registry,
        "cached_probe",
        lambda _e: type("_P", (), {"models": installed})(),
    )

    routed_models: dict[str, str | None] = {}

    def _fake_render_slot(slug, slot_id, req, **_kw):
        routed_models[f"p{req.page_number}_{slot_id}"] = req.model
        out_p = pdir / "renders" / f"p{req.page_number}_{slot_id}.png"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.new("RGB", (640, 896), (120, 120, 140)).save(out_p)
        pr = store.get_project(slug)
        sl = next(p for p in pr.pages if p.page_number == req.page_number).slots[slot_id]
        rid = f"ren_p{req.page_number}_{slot_id}"
        sl.renders.append(
            PanelRender(
                render_id=rid,
                image_path=str(out_p.relative_to(pdir)),
                width=640,
                height=896,
                seed=1,
                engine_id="dt-hybrid-test",
                model=req.model or "",
            )
        )
        sl.active_render_id = rid
        sl.model = req.model
        store.save_project(pr)
        return AdapterRenderResult(
            render_id=rid,
            image_path=out_p,
            width=640,
            height=896,
            seed=1,
            engine_id="dt-hybrid-test",
            model=req.model or "",
        )

    monkeypatch.setattr(mgr.render_service, "render_slot", _fake_render_slot)

    resp = client.post(
        "/api/projects/hybrid-uniform/chapter/start",
        json={"routing_mode": "hybrid", "run_qa": False, "run_audio": False, "export_pdf": False},
    )
    assert resp.status_code == 200
    done = _wait_for_job(mgr, "hybrid-uniform", timeout=15.0)
    assert done.status == "completed", done.error
    # Front cover page -> qwen_image_2.1_q8p.ckpt; interior single-char -> qwen_image_2.1_turbo_q8p.ckpt
    assert routed_models["p1_s1"] == "qwen_image_2.1_q8p.ckpt"
    assert routed_models["p2_s1"] == "qwen_image_2.1_turbo_q8p.ckpt"

    # Now set distinct per-slot overrides -> uniform check is False so each slot keeps its model
    routed_models.clear()
    pr2 = store.get_project("hybrid-uniform")
    for pg in pr2.pages:
        for sl in pg.slots.values():
            sl.model = "flux_3_klein_q8p.ckpt"
    pr2.pages[1].slots["s2"].model = "ideogram_4.6_dev_q8p.ckpt"
    store.save_project(pr2)
    resp2 = client.post(
        "/api/projects/hybrid-uniform/chapter/start",
        json={
            "routing_mode": "hybrid",
            "force_rerender": True,
            "run_qa": False,
            "run_audio": False,
            "export_pdf": False,
        },
    )
    assert resp2.status_code == 200
    done2 = _wait_for_job(mgr, "hybrid-uniform", timeout=15.0)
    assert done2.status == "completed", done2.error
    assert routed_models["p2_s1"] == "flux_3_klein_q8p.ckpt"
    assert routed_models["p2_s2"] == "ideogram_4.6_dev_q8p.ckpt"


def test_autofix_preserves_hybrid_active_render_model(tmp_path: Path, monkeypatch) -> None:
    """autofix_slot_from_qa must re-render with active_render.model instead of downgrading to slot.model/default."""
    from PIL import Image

    from panelpress.models import PanelRender, VlmQaReport
    from panelpress.qa_service import autofix_slot_from_qa

    client, cfg_mgr, store, _bus, reg = _make_app_ctx(tmp_path)
    proj = store.create_project(slug="autofix-model-lock", title="Autofix Model Lock")
    pdir = store.project_dir("autofix-model-lock")
    img_p = pdir / "panels" / "p1_s1_orig.png"
    img_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (768, 1024), (80, 90, 120)).save(img_p)

    sl = proj.pages[0].slots["s1"]
    sl.chunks = ["Hero stands in rain", "velvet coat", "intense glare", "painted realism editorial, NOT anime"]
    sl.model = "flux_3_klein_q8p.ckpt"
    sl.renders = [
        PanelRender(
            render_id="ren_hybrid_orig",
            image_path="panels/p1_s1_orig.png",
            width=768,
            height=1024,
            seed=42,
            engine_id="blueprint-local",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            qa_report=VlmQaReport(passed=False, score=68, defects=["soft detail"], reroll_recommended=True),
        )
    ]
    sl.active_render_id = "ren_hybrid_orig"
    store.save_project(proj)

    seen_models: list[str | None] = []
    mgr: ChapterProductionManager = client.app.state.chapter_manager

    def _fake_render_slot(slug, slot_id, req, **_kw):
        seen_models.append(req.model)
        cand_p = pdir / "panels" / "p1_s1_cand.png"
        Image.new("RGB", (768, 1024), (90, 100, 130)).save(cand_p)
        pr = store.get_project(slug)
        tsl = pr.pages[0].slots[slot_id]
        tsl.renders.append(
            PanelRender(
                render_id="ren_hybrid_cand",
                image_path="panels/p1_s1_cand.png",
                width=768,
                height=1024,
                seed=req.seed,
                engine_id="blueprint-local",
                model=req.model or "",
            )
        )
        tsl.active_render_id = "ren_hybrid_cand"
        store.save_project(pr)
        return {"render": {"render_id": "ren_hybrid_cand"}}

    monkeypatch.setattr(mgr.render_service, "render_slot", _fake_render_slot)
    monkeypatch.setattr(
        "panelpress.qa_service.run_slot_qa",
        lambda **_kw: {
            "qa_report": VlmQaReport(passed=True, score=90, defects=[], reroll_recommended=False).model_dump(mode="json")
        },
    )

    out = autofix_slot_from_qa(
        slug="autofix-model-lock",
        slot_id_or_panel_id="s1",
        page_number=1,
        engine_id="blueprint-local",
        override_locked=False,
        config_manager=cfg_mgr,
        project_store=store,
        engine_registry=reg,
        render_service=mgr.render_service,
    )
    assert out["kept_candidate"] is True
    assert seen_models == ["qwen_image_2.1_turbo_q8p.ckpt"]
    updated_slot = store.get_project("autofix-model-lock").pages[0].slots["s1"]
    assert "clean ink linework" not in updated_slot.chunks[3].lower()


def test_autofix_patch_word_boundary_ink_detection(tmp_path: Path) -> None:
    """Word-boundary ink style detection must not misfire on 'celestial'/'sinking' and must honor ligne claire + NOT anime."""
    from panelpress.models import VlmQaReport
    from panelpress.qa_service import _build_autofix_patch_from_qa

    _client, _cfg_mgr, store, _bus, _reg = _make_app_ctx(tmp_path)
    rep = VlmQaReport(passed=False, score=64, defects=["soft detail"], reroll_recommended=True)

    p_oil = store.create_project(slug="oil-celestial", title="Oil Celestial")
    s_oil = p_oil.pages[0].slots["s1"]
    s_oil.chunks = ["Hero", "velvet coat", "pose", "Oil painting of a celestial sinking lantern city, painted realism"]
    c_oil, _, _ = _build_autofix_patch_from_qa(project=p_oil, slot=s_oil, report=rep)
    assert "clean ink linework" not in c_oil[3].lower()
    assert "crisp refined rendering" in c_oil[3].lower()

    p_bd = store.create_project(slug="bd-ligne-claire", title="BD Ligne Claire")
    s_bd = p_bd.pages[0].slots["s1"]
    s_bd.chunks = ["Hero", "trenchcoat", "pose", "Moebius bande dessinee ligne claire crisp black ink outlines, NOT anime"]
    c_bd, _, _ = _build_autofix_patch_from_qa(project=p_bd, slot=s_bd, report=rep)
    assert "clean ink linework" in c_bd[3].lower()


def test_chapter_runner_resume_autofixes_previously_audited_failed_slot(tmp_path: Path, monkeypatch) -> None:
    """Resuming a paused chapter job during qa_and_autofix must still enqueue already-audited failed slots for autofix."""
    import threading

    from PIL import Image

    from panelpress.models import ChapterProductionJob, PanelRender, VlmQaReport

    client, _cfg_mgr, store, _bus, _reg = _make_app_ctx(tmp_path)
    mgr: ChapterProductionManager = client.app.state.chapter_manager
    proj = store.create_project(slug="resume-qa-autofix", title="Resume QA Autofix")
    pdir = store.project_dir("resume-qa-autofix")
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    for sid, sl in proj.pages[0].slots.items():
        ip = pdir / "panels" / f"{sl.panel_id}.png"
        Image.new("RGB", (768, 1024), (70, 80, 100)).save(ip)
        failed = sid == "s1"
        sl.renders = [
            PanelRender(
                render_id=f"ren_{sid}",
                image_path=f"panels/{sl.panel_id}.png",
                width=768,
                height=1024,
                seed=1,
                engine_id="blueprint-local",
                model="qwen_image_2.1_turbo_q8p.ckpt",
                qa_report=VlmQaReport(
                    passed=not failed,
                    score=58 if failed else 90,
                    defects=["soft hands"] if failed else [],
                    reroll_recommended=failed,
                ),
            )
        ]
        sl.active_render_id = f"ren_{sid}"
    store.save_project(proj)

    autofixed: list[str] = []
    monkeypatch.setattr(
        "panelpress.chapter_runner.run_slot_qa",
        lambda **_kw: {"qa_report": {"passed": True, "score": 90}},
    )
    monkeypatch.setattr(
        "panelpress.chapter_runner.autofix_slot_from_qa",
        lambda **kw: autofixed.append(str(kw["slot_id_or_panel_id"])) or {"kept_candidate": True},
    )

    job = ChapterProductionJob(
        job_id="chjob_resume_autofix",
        slug="resume-qa-autofix",
        status="running",
        stage="qa_and_autofix",
        engine_id="blueprint-local",
        run_qa=True,
        max_autofix_per_slot=1,
        run_audio=False,
        export_pdf=False,
        completed_slots=[sl.panel_id for sl in proj.pages[0].slots.values()],
        qa_audited_slots=["p1_s1"],
        qa_autofixed_slots=[],
        total_steps=10,
        completed_steps=5,
    )
    mgr._save_job(job)
    mgr._run_job_worker("resume-qa-autofix", job.job_id, threading.Event(), threading.Event())
    assert autofixed == ["s1"]



