"""Deterministic tests for Milestone M3A: R1/R2/R3/R4/R7 render_service & chapter_runner."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import AdapterRenderRequest, AdapterRenderResult, EngineProbeResult
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.chapter_runner import ChapterProductionManager
from panelpress.config import ConfigManager
from panelpress.models import (
    Balloon,
    CastMember,
    ChapterProductionJob,
    ChapterSceneBeat,
    EngineConfig,
    LocationProfile,
    SfxItem,
    Slot,
)
from panelpress.project_store import ProjectStore, _build_default_page
from panelpress.render_service import (
    QWEN_21_CHARSHEET_MODEL,
    RenderService,
    _resolve_slot_art_style,
    select_hybrid_chapter_model,
)
from panelpress.sse import SSEBus


def _make_app_ctx(tmp_path: Path) -> tuple[TestClient, ConfigManager, ProjectStore, SSEBus, EngineRegistry]:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "    default_model: blueprint-grid-v1\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    client = TestClient(app)
    return (
        client,
        app.state.config_manager,
        app.state.project_store,
        app.state.sse_bus,
        app.state.engine_registry,
    )


def _wait_for_job(
    mgr: ChapterProductionManager,
    slug: str,
    *,
    targets: set[str] | None = None,
    timeout: float = 15.0,
) -> ChapterProductionJob:
    stop_states = targets or {
        "completed",
        "failed",
        "paused",
        "paused_approval",
        "paused_greenlight",
        "cancelled",
    }
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = mgr.get_status(slug)
        if job is not None and job.status in stop_states:
            return job
        time.sleep(0.03)
    raise AssertionError(f"Timed out waiting for chapter job status in {stop_states}")


def _draw_character_sheet(
    path: Path,
    *,
    width: int = 832,
    height: int = 1216,
    hair_rgb: tuple[int, int, int] = (200, 35, 45),
    coat_rgb: tuple[int, int, int] = (25, 65, 190),
    stray_blotch: bool = False,
) -> None:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    # Single centered figure with hair + costume regions
    cx = width // 2
    draw.rectangle([cx - 110, 120, cx + 110, 340], fill=hair_rgb)
    draw.rectangle([cx - 140, 350, cx + 140, 1080], fill=coat_rgb)
    if stray_blotch:
        draw.rectangle([40, 80, 120, 160], fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()


# ---------------------------------------------------------------------------
# 1. R1: qwen_image_2.1_q8p.ckpt cast-sheet option & strict trait auto-reroll
# ---------------------------------------------------------------------------


def test_qwen_charsheet_option_and_strict_trait_auto_reroll(tmp_path: Path, monkeypatch) -> None:
    assert QWEN_21_CHARSHEET_MODEL == "qwen_image_2.1_q8p.ckpt"

    _client, cfg_mgr, store, sse_bus, reg = _make_app_ctx(tmp_path)
    dt_eng = EngineConfig(
        id="dt-primary",
        name="Primary GPU Engine",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="http://127.0.0.1:17859",
        default_model="wai_shuffle_noob_f16.ckpt",
    )
    cfg_mgr.upsert_engine(dt_eng)

    attempt_specs: list[dict[str, Any]] = []

    class _FakeDtAdapter:
        adapter_type = "draw_things_grpc"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["wai_shuffle_noob_f16.ckpt", "qwen_image_2.1_q8p.ckpt"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            attempt_idx = len(attempt_specs)
            attempt_specs.append({"model": req.model, "seed": req.seed})
            if attempt_idx == 0:
                # Wrong hair & costume palette (green hair + yellow coat instead of crimson hair + navy coat)
                _draw_character_sheet(
                    req.out_path,
                    width=req.width,
                    height=req.height,
                    hair_rgb=(30, 175, 45),
                    coat_rgb=(220, 195, 40),
                )
            else:
                # Reroll passes strict crimson hair + navy coat palette locks
                _draw_character_sheet(
                    req.out_path,
                    width=req.width,
                    height=req.height,
                    hair_rgb=(210, 35, 45),
                    coat_rgb=(25, 55, 185),
                )
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=engine.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or "",
            )

    reg.register_image_adapter("draw_things_grpc", _FakeDtAdapter())
    monkeypatch.setattr(
        reg,
        "cached_probe",
        lambda e: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            models=["wai_shuffle_noob_f16.ckpt", "qwen_image_2.1_q8p.ckpt"],
        ),
    )

    proj = store.create_project(
        slug="r1-qwen-reroll",
        title="R1 Qwen Reroll",
        default_image_engine_id="dt-primary",
    )
    proj.cast["akira"] = CastMember(
        id="akira",
        name="Akira",
        canonical_hair_lock="spiky crimson hair",
        palette_locks=["crimson hair", "navy coat"],
        default_wardrobe="navy trench coat",
        sheet_layout="portrait",
    )
    store.save_project(proj)

    svc = RenderService(
        config_manager=cfg_mgr,
        project_store=store,
        sse_bus=sse_bus,
        engine_registry=reg,
    )

    spec = svc.build_cast_sheet_spec(
        "r1-qwen-reroll",
        "akira",
        use_qwen_charsheet=True,
    )
    assert spec["model"] == QWEN_21_CHARSHEET_MODEL

    res = svc.render_cast_sheet(
        "r1-qwen-reroll",
        "akira",
        use_qwen_charsheet=True,
        max_heal_attempts=2,
        use_vlm_qa=False,
    )
    assert res["model"] == QWEN_21_CHARSHEET_MODEL
    assert res["auto_healed"] is True
    assert res["qa_report"]["passed"] is True
    assert res["qa_report"]["palette_lock_ok"] is True
    assert res["qa_report"]["hair_lock_ok"] is True
    assert len(attempt_specs) == 2
    assert attempt_specs[0]["model"] == QWEN_21_CHARSHEET_MODEL
    assert attempt_specs[1]["seed"] == attempt_specs[0]["seed"] + 137


# ---------------------------------------------------------------------------
# 2. R1: Pre-chapter existing cast sheet QA + auto-reroll & Greenlight Checkpoint
# ---------------------------------------------------------------------------


def test_prechapter_cast_reroll_and_greenlight_checkpoint_flow(tmp_path: Path, monkeypatch) -> None:
    client, cfg_mgr, store, _sse_bus, reg = _make_app_ctx(tmp_path)
    dt_eng = EngineConfig(
        id="dt-gl",
        name="Primary GPU Engine",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="http://127.0.0.1:17859",
        default_model="qwen_image_2.1_turbo_q8p.ckpt",
    )
    cfg_mgr.upsert_engine(dt_eng)

    rendered_panels: list[str] = []
    sheet_calls: list[dict[str, Any]] = []

    class _FakeDt:
        adapter_type = "draw_things_grpc"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["qwen_image_2.1_turbo_q8p.ckpt", "qwen_image_2.1_q8p.ckpt"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            if req.panel_id.startswith("cast_"):
                sheet_calls.append({"panel_id": req.panel_id, "model": req.model})
                _draw_character_sheet(
                    req.out_path,
                    width=req.width,
                    height=req.height,
                    hair_rgb=(210, 35, 45),
                    coat_rgb=(25, 55, 185),
                    stray_blotch=False,
                )
            else:
                rendered_panels.append(req.panel_id)
                req.out_path.parent.mkdir(parents=True, exist_ok=True)
                pim = Image.new("RGB", (req.width, req.height), (65, 85, 120))
                pdraw = ImageDraw.Draw(pim)
                pdraw.rectangle([40, 40, req.width - 40, req.height - 40], fill=(95, 115, 155), outline=(220, 210, 190), width=6)
                pdraw.ellipse([req.width // 4, req.height // 5, (3 * req.width) // 4, (3 * req.height) // 5], fill=(210, 170, 145))
                pim.save(req.out_path)
                pim.close()
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=engine.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or "",
            )

    reg.register_image_adapter("draw_things_grpc", _FakeDt())
    monkeypatch.setattr(
        reg,
        "cached_probe",
        lambda e: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            models=["qwen_image_2.1_turbo_q8p.ckpt", "qwen_image_2.1_q8p.ckpt"],
        ),
    )

    proj = store.create_project(
        slug="greenlight-ch",
        title="Greenlight Chapter",
        default_image_engine_id="dt-gl",
        initial_template="turning_point_4panel",
        page_count=2,
    )
    pdir = store.project_dir("greenlight-ch")
    bad_sheet_rel = "cast/akira_bad.png"
    _draw_character_sheet(
        pdir / bad_sheet_rel,
        width=832,
        height=1216,
        hair_rgb=(210, 35, 45),
        coat_rgb=(25, 55, 185),
        stray_blotch=True,
    )
    proj.cast["akira"] = CastMember(
        id="akira",
        name="Akira",
        canonical_hair_lock="spiky crimson hair",
        palette_locks=["crimson hair", "navy coat"],
        default_wardrobe="navy trench coat",
        sheet_layout="portrait",
        sheet_paths=[bad_sheet_rel],
    )
    proj.locations["station"] = LocationProfile(
        id="station",
        name="Metro Station",
        visual_description="Tiled platform",
    )
    for pg in proj.pages:
        for sid, sl in pg.slots.items():
            sl.chunks = [f"Akira on platform {pg.page_number} {sid}", "navy coat", "alert stance", "tiled station"]
            sl.character_profile_ids = ["akira"]
            sl.location_id = "station"
    store.save_project(proj)

    mgr: ChapterProductionManager = client.app.state.chapter_manager
    resp = client.post(
        "/api/projects/greenlight-ch/chapter/start",
        json={
            "cast_sheet_model": QWEN_21_CHARSHEET_MODEL,
            "greenlight_checkpoint": True,
            "run_qa": True,
            "run_audio": False,
            "export_pdf": False,
        },
    )
    assert resp.status_code == 200, resp.text
    paused = _wait_for_job(mgr, "greenlight-ch", timeout=20.0)
    assert paused.status == "paused_greenlight", paused.error
    assert paused.stage == "greenlight_checkpoint"

    # Existing bad sheet (stray_blotch=True) was audited & auto-rerolled using cast_sheet_model!
    assert any(c["model"] == QWEN_21_CHARSHEET_MODEL for c in sheet_calls)
    after_pause = store.get_project("greenlight-ch")
    assert after_pause.cast["akira"].latest_sheet_qa is not None
    assert after_pause.cast["akira"].latest_sheet_qa.passed is True
    assert len(after_pause.locations["station"].sheet_paths) == 1
    assert after_pause.pages[0].composite_path is not None
    assert after_pause.pages[0].critic_report is not None
    assert after_pause.pages[1].composite_path is None
    assert set(paused.completed_slots) == {"p1_s1", "p1_s2", "p1_s3", "p1_s4"}

    # Regular /chapter/resume must reject with 409 Conflict until /chapter/greenlight is called
    bad_resume = client.post("/api/projects/greenlight-ch/chapter/resume")
    assert bad_resume.status_code == 409

    # Approve Greenlight -> resumes & renders ONLY Page 2 (Page 1 slots are NOT re-rendered)
    rendered_panels.clear()
    gl_resp = client.post("/api/projects/greenlight-ch/chapter/greenlight")
    assert gl_resp.status_code == 200, gl_resp.text
    done = _wait_for_job(mgr, "greenlight-ch", timeout=20.0)
    assert done.status == "completed", done.error
    assert set(rendered_panels) == {"p2_s1", "p2_s2", "p2_s3", "p2_s4"}
    final_proj = store.get_project("greenlight-ch")
    assert final_proj.pages[0].critic_report is not None
    assert final_proj.pages[1].critic_report is not None


# ---------------------------------------------------------------------------
# 3. R3: Overlapped Primary GPU + Async NPU QA/TTS + Hot-VRAM Autofix Barrier
# ---------------------------------------------------------------------------


def test_overlapped_pipeline_qa_tts_and_hot_vram_autofix_barrier(
    tmp_path: Path, monkeypatch
) -> None:
    import panelpress.chapter_runner as cr_mod

    client, cfg_mgr, store, _sse_bus, reg = _make_app_ctx(tmp_path)
    dt_eng = EngineConfig(
        id="dt-overlap",
        name="Primary GPU Engine",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="http://127.0.0.1:17859",
        default_model="qwen_image_2.1_turbo_q8p.ckpt",
    )
    cfg_mgr.upsert_engine(dt_eng)

    events: list[str] = []
    events_lock = threading.Lock()

    def _rec(ev: str) -> None:
        with events_lock:
            events.append(ev)

    class _FakeDt:
        adapter_type = "draw_things_grpc"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["qwen_image_2.1_turbo_q8p.ckpt", "flux_3_klein_q8p.ckpt"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            _rec(f"render:{req.panel_id}:{req.model}")
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            im = Image.new("RGB", (req.width, req.height), (100, 120, 140))
            draw = ImageDraw.Draw(im)
            draw.rectangle(
                [req.width // 6, req.height // 6, req.width * 5 // 6, req.height * 5 // 6],
                fill=(220, 210, 190),
                outline=(20, 25, 30),
                width=6,
            )
            im.save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=engine.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or "",
            )

    reg.register_image_adapter("draw_things_grpc", _FakeDt())
    monkeypatch.setattr(
        reg,
        "cached_probe",
        lambda e: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            models=["qwen_image_2.1_turbo_q8p.ckpt", "flux_3_klein_q8p.ckpt"],
        ),
    )

    # Track ordering: auto_cast before render_pages, QA concurrent, hot-VRAM autofix before model switch
    def _fake_auto_cast(**kwargs):
        _rec("auto_cast")
        pr = store.get_project(kwargs["slug"])
        pr.cast["vex"].voice_description = "crisp tenor"
        store.save_project(pr)
        return {"ok": True}

    def _fake_run_slot_qa(*, slug: str, slot_id_or_panel_id: str, req, **kwargs):
        del slug, kwargs
        pnum = req.page_number
        _rec(f"qa:p{pnum}_{slot_id_or_panel_id}:thread={threading.current_thread().name}")
        return {"qa_report": {"passed": not (pnum == 1 and slot_id_or_panel_id == "s1"), "score": 60}}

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
        del slug, engine_id, override_locked, config_manager, project_store, engine_registry, render_service
        _rec(f"autofix:p{page_number}_{slot_id_or_panel_id}")
        return {"ok": True, "kept_candidate": True}

    tts_styles_seen: list[str] = []

    def _fake_synth_cached(*, text: str, style: str = "speech", **kwargs):
        del kwargs
        tts_styles_seen.append(style)
        _rec(f"tts:{style}:{text[:12]}")
        return {"ok": True, "cached": False, "style": style}

    sfx_seen: list[str] = []

    def _fake_sfx_stinger(slug: str, pdir: Path, sfx_text: str, **kwargs):
        del slug, pdir, kwargs
        sfx_seen.append(sfx_text)
        _rec(f"sfx:{sfx_text}")
        return {"ok": True, "cached": False}

    monkeypatch.setattr(cr_mod, "auto_cast_project_voices", _fake_auto_cast)
    monkeypatch.setattr(cr_mod, "run_slot_qa", _fake_run_slot_qa)
    monkeypatch.setattr(cr_mod, "autofix_slot_from_qa", _strict_autofix)
    monkeypatch.setattr(cr_mod, "synthesize_text_cached", _fake_synth_cached)
    monkeypatch.setattr(cr_mod, "ensure_sfx_stinger_wav", _fake_sfx_stinger)

    proj = store.create_project(
        slug="overlap-ch",
        title="Overlap Chapter",
        default_image_engine_id="dt-overlap",
        initial_template="turning_point_4panel",
        page_count=1,
    )
    pdir = store.project_dir("overlap-ch")
    _draw_character_sheet(pdir / "cast" / "vex.png", width=832, height=1216)
    proj.cast["vex"] = CastMember(
        id="vex",
        name="Vex",
        canonical_hair_lock="spiky crimson hair",
        palette_locks=["crimson hair", "navy coat"],
        default_wardrobe="navy coat",
        sheet_paths=["cast/vex.png"],
        latest_sheet_qa=None,
    )
    # Mark existing cast sheet QA passed so pre-chapter audit doesn't reroll it
    from panelpress.models import CastSheetQaReport

    proj.cast["vex"].latest_sheet_qa = CastSheetQaReport(passed=True, score=95, sheet_path="cast/vex.png")

    # Mix 2 checkpoints: batch 1 ("flux_3_klein_q8p.ckpt") has p1_s1 (QA fail -> hot-VRAM autofix!),
    # batch 2 ("qwen_image_2.1_turbo_q8p.ckpt") has p1_s2..s4.
    for sid, sl in proj.pages[0].slots.items():
        sl.chunks = [f"Vex {sid}", "navy coat", "posing", "alley"]
        sl.character_profile_ids = ["vex"]
        sl.model = "flux_3_klein_q8p.ckpt" if sid == "s1" else "qwen_image_2.1_turbo_q8p.ckpt"
    proj.pages[0].slots["s1"].balloons = [Balloon(speaker="Vex", text="Watch out!", style="shout")]
    proj.pages[0].slots["s2"].balloons = [Balloon(speaker="Vex", text="Stay quiet.", style="whisper")]
    proj.pages[0].slots["s2"].sfx = [SfxItem(text="CRASH")]
    store.save_project(proj)

    resp = client.post(
        "/api/projects/overlap-ch/chapter/start",
        json={
            "pipeline_mode": "overlapped",
            "run_qa": True,
            "run_audio": True,
            "export_pdf": False,
        },
    )
    assert resp.status_code == 200, resp.text
    mgr: ChapterProductionManager = client.app.state.chapter_manager
    done = _wait_for_job(mgr, "overlap-ch", timeout=20.0)
    assert done.status == "completed", done.error
    assert done.pipelined_qa_count == 4
    assert done.hot_vram_autofix_count == 1
    assert done.qa_autofixed_slots == ["p1_s1"]
    assert done.pipelined_tts_count >= 3
    assert set(tts_styles_seen) >= {"shout", "whisper"}
    assert "CRASH" in sfx_seen

    # Verify ordering invariants:
    # 1. auto_cast happened BEFORE any panel render
    auto_cast_idx = events.index("auto_cast")
    first_render_idx = next(i for i, e in enumerate(events) if e.startswith("render:"))
    assert auto_cast_idx < first_render_idx

    # 2. Hot-VRAM autofix for p1_s1 (flux_3_klein) happened BEFORE batch 2 (qwen_image_2.1_turbo) started rendering!
    autofix_idx = events.index("autofix:p1_s1")
    first_batch2_render_idx = next(
        i for i, e in enumerate(events) if e.startswith("render:p1_s2:")
    )
    assert autofix_idx < first_batch2_render_idx

    # 3. Post-composite page critic populated on job & page, and SSE event emitted
    assert 1 in done.page_critic_reports
    assert done.page_critic_reports[1].passed is True
    sse_events = [ev.event for ev in _sse_bus.channel("overlap-ch").buffered_events()]
    assert "page.critic_completed" in sse_events


# ---------------------------------------------------------------------------
# 4. R3: Tiiny primary engine automatic sequential fallback (no Art-Mode contention)
# ---------------------------------------------------------------------------


def test_tiiny_primary_engine_falls_back_to_sequential(tmp_path: Path, monkeypatch) -> None:
    import panelpress.chapter_runner as cr_mod

    client, cfg_mgr, store, _sse_bus, reg = _make_app_ctx(tmp_path)
    tiiny_eng = EngineConfig(
        id="npu-primary",
        name="NPU Worker Engine",
        role="both",
        adapter="tiiny_ai",
        enabled=True,
        endpoint="http://127.0.0.1:8080",
        default_model="z-image-turbo",
    )
    cfg_mgr.upsert_engine(tiiny_eng)

    class _FakeTiinyImg:
        adapter_type = "tiiny_ai"

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (120, 130, 140)).save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=engine.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or "z-image-turbo",
            )

    reg.register_image_adapter("tiiny_ai", _FakeTiinyImg())
    monkeypatch.setattr(cr_mod, "auto_cast_project_voices", lambda **kw: {"ok": True})
    monkeypatch.setattr(
        cr_mod,
        "run_slot_qa",
        lambda **kw: {"qa_report": {"passed": True, "score": 92}},
    )

    proj = store.create_project(
        slug="tiiny-seq",
        title="Tiiny Sequential",
        default_image_engine_id="npu-primary",
    )
    for sid, sl in proj.pages[0].slots.items():
        sl.chunks = [f"Hero {sid}", "coat", "standing", "alley"]
    store.save_project(proj)

    resp = client.post(
        "/api/projects/tiiny-seq/chapter/start",
        json={"pipeline_mode": "overlapped", "run_qa": True, "run_audio": False, "export_pdf": False},
    )
    assert resp.status_code == 200, resp.text
    mgr: ChapterProductionManager = client.app.state.chapter_manager
    done = _wait_for_job(mgr, "tiiny-seq", timeout=20.0)
    assert done.status == "completed", done.error
    assert done.pipelined_qa_count == 0
    assert done.pipelined_tts_count == 0
    assert len(done.qa_audited_slots) == 4


# ---------------------------------------------------------------------------
# 5. R4: Pre-Render Script Lint Gate at /chapter/start (auto-clean 200 vs strict 422)
# ---------------------------------------------------------------------------


def test_chapter_start_script_lint_autoclean_200_and_strict_422(tmp_path: Path) -> None:
    client, _cfg, store, _bus, _reg = _make_app_ctx(tmp_path)
    proj = store.create_project(slug="lint-gate-ch", title="Lint Gate")
    # Missing canonical_hair_lock with zero extractable cues + em-dash + mood SFX
    proj.cast["mystery"] = CastMember(id="mystery", name="Mystery", default_wardrobe="cloak")
    proj.pages[0].slots["s1"].chunks = ["Mystery — enters", "cloak", "glances", "alley"]
    proj.pages[0].slots["s1"].balloons = [Balloon(speaker="Mystery", text="Look—there!")]
    proj.pages[0].slots["s1"].sfx = [SfxItem(text="TENSION"), SfxItem(text="CRASH")]
    store.save_project(proj)

    # strict_lint=True rejects blocking missing canonical_hair_lock with HTTP 422
    r_strict = client.post(
        "/api/projects/lint-gate-ch/chapter/start",
        json={"strict_lint": True, "run_qa": False, "run_audio": False, "export_pdf": False},
    )
    assert r_strict.status_code == 422
    assert "lint_report" in str(r_strict.json())

    # Default strict_lint=False auto-cleans punctuation & mood SFX, persists, returns 200 with lint_warnings
    r_ok = client.post(
        "/api/projects/lint-gate-ch/chapter/start",
        json={"strict_lint": False, "run_qa": False, "run_audio": False, "export_pdf": False},
    )
    assert r_ok.status_code == 200, r_ok.text
    body = r_ok.json()
    assert body["lint_report"]["auto_cleaned_count"] >= 2
    assert any("empty_canonical_hair_lock" in w for w in body["job"]["lint_warnings"])

    mgr: ChapterProductionManager = client.app.state.chapter_manager
    done = _wait_for_job(mgr, "lint-gate-ch", timeout=20.0)
    assert done.status == "completed", done.error

    cleaned = store.get_project("lint-gate-ch")
    assert cleaned.pages[0].slots["s1"].chunks[0].isascii()
    assert [s.text for s in cleaned.pages[0].slots["s1"].sfx] == ["CRASH"]


# ---------------------------------------------------------------------------
# 6. R2 & R7: Post-composite page critic + Art-Style DNA & Scene-Mood routing
# ---------------------------------------------------------------------------


def test_r7_art_style_inheritance_and_scene_mood_routing(tmp_path: Path) -> None:
    _client, _cfg, store, _bus, _reg = _make_app_ctx(tmp_path)
    proj = store.create_project(
        slug="r7-dna",
        title="R7 DNA",
        style_preset="cyberpunk_hyperreal",
    )
    pdir = store.project_dir("r7-dna")
    proj.locations["rooftop"] = LocationProfile(
        id="rooftop",
        name="Neon Rooftop",
        art_style="painted cyberpunk rooftop ink, rain slick",
    )
    proj.cast["kai"] = CastMember(
        id="kai",
        name="Kai",
        canonical_hair_lock="silver buzzcut",
        palette_locks=["silver hair", "black jacket"],
        art_style="cast ink cel style",
    )
    # 1. Slot without explicit art style in chunks[3] inherits location.art_style -> cast.art_style -> style_preset visual_dna
    s_loc = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        location_id="rooftop",
        character_profile_ids=["kai"],
        chunks=["Kai", "black jacket", "leaning", "wet concrete roof"],
    )
    assert _resolve_slot_art_style(proj, s_loc) == "painted cyberpunk rooftop ink, rain slick"

    s_cast = Slot(
        slot_id="s2",
        panel_id="p1_s2",
        character_profile_ids=["kai"],
        chunks=["Kai", "black jacket", "smiling", "quiet hallway"],
    )
    assert _resolve_slot_art_style(proj, s_cast) == "cast ink cel style"

    proj.cast["kai"].art_style = ""
    s_preset = Slot(
        slot_id="s3",
        panel_id="p1_s3",
        character_profile_ids=["kai"],
        chunks=["Kai", "black jacket", "running", "dark alley"],
    )
    assert "cyberpunk" in _resolve_slot_art_style(proj, s_preset).lower()

    s_explicit = Slot(
        slot_id="s4",
        panel_id="p1_s4",
        location_id="rooftop",
        chunks=["Kai", "jacket", "looking", "watercolor gouache illustration"],
    )
    assert _resolve_slot_art_style(proj, s_explicit) == "watercolor gouache illustration"

    # 2. Scene-mood routing keeps panels in the same action beat on one consistent model family
    proj.pages.append(
        _build_default_page(
            page_number=2,
            template_id="turning_point_4panel",
            scene_header="ACTION",
            project_title="R7 DNA",
            issue_badge="ISSUE #01",
        )
    )
    proj.chapter_outline = [
        ChapterSceneBeat(
            act=1,
            title="Rooftop Ambush",
            page_start=2,
            page_end=2,
            location_id="rooftop",
            character_ids=["kai"],
            dramatic_goal="High-speed rooftop fight",
            pacing_mode="action",
        )
    ]
    installed = [
        "qwen_image_2.1_turbo_q8p.ckpt",
        "qwen_image_2.1_q8p.ckpt",
        "flux_3_klein_q8p.ckpt",
        "z_image_turbo_1.0_q8p.ckpt",
    ]
    env_in_action = Slot(slot_id="s1", panel_id="p2_s1", panel_type="environment", chunks=["Roof", "", "", ""])
    char_in_action = Slot(slot_id="s2", panel_id="p2_s2", panel_type="character", character_profile_ids=["kai"], chunks=["Kai leaps", "", "", ""])
    m1 = select_hybrid_chapter_model(page=proj.pages[1], slot=env_in_action, project=proj, pdir=pdir, installed_models=installed)
    m2 = select_hybrid_chapter_model(page=proj.pages[1], slot=char_in_action, project=proj, pdir=pdir, installed_models=installed)
    assert m1 == m2 == "flux_3_klein_q8p.ckpt"


def test_location_upsert_persists_and_preserves_ambient_mood(tmp_path: Path) -> None:
    client, _cfg, _store, _bus, _reg = _make_app_ctx(tmp_path)
    create_resp = client.post("/api/projects", json={"slug": "loc-mood", "title": "Location Mood"})
    assert create_resp.status_code == 201

    res1 = client.post(
        "/api/projects/loc-mood/locations",
        json={
            "id": "neon_pier",
            "name": "Neon Pier",
            "visual_description": "Wet boardwalk",
            "lighting_mood": "Cyan neon",
            "ambient_mood": "rainy neon dock",
        },
    )
    assert res1.status_code == 200, res1.text
    assert res1.json()["location"]["ambient_mood"] == "rainy neon dock"

    # Partial upsert omitting ambient_mood must preserve existing ambient_mood
    res2 = client.post(
        "/api/projects/loc-mood/locations",
        json={
            "id": "neon_pier",
            "name": "Neon Pier Updated",
            "visual_description": "Wet boardwalk at midnight",
            "lighting_mood": "Cyan neon",
        },
    )
    assert res2.status_code == 200, res2.text
    assert res2.json()["location"]["ambient_mood"] == "rainy neon dock"
    assert res2.json()["project"]["locations"]["neon_pier"]["ambient_mood"] == "rainy neon dock"

