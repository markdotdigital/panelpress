"""Regression tests for bugs uncovered during Overnight Field-Test Cycle 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from panelpress.adapters.base import AdapterRenderRequest, AdapterRenderResult, EngineProbeResult
from panelpress.app import create_app
from panelpress.charsheet_kit import extract_hair_and_palette_locks
from panelpress.model_manager import annotate_model_catalog_entry, list_engine_models
from panelpress.model_registry import recommend_models
from panelpress.models import EngineConfig, HeadroomEvaluation


def test_composite_genre_recommendations_do_not_tie_at_48() -> None:
    installed = [
        "flux_3_klein_q8p.ckpt",
        "qwen_image_2.1_turbo_q8p.ckpt",
        "wai_shuffle_noob_f16.ckpt",
        "nova_anime_xl_f16.ckpt",
        "krea_2_turbo_q8p.ckpt",
        "ideogram_4.6_dev_q8p.ckpt",
        "z_image_turbo_1.0_q8p.ckpt",
    ]
    recs = recommend_models(
        genre="cyberpunk_noir",
        vram_gb=28.0,
        runtime="draw_things_grpc",
        installed_models=installed,
        include_uninstalled=False,
    )
    scores = [r.score for r in recs]
    assert max(scores) > 70.0
    assert len(set(scores)) >= 3
    assert any(r.genre_score >= 85 for r in recs)


def test_annotate_and_get_engine_models_enriches_defaults_and_headroom_vram(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("PANELPRESS_DISABLE_REMOTE_CATALOG", "1")
    entry = annotate_model_catalog_entry(
        {
            "file": "flux_3_klein_q8p.ckpt",
            "name": "FLUX.3 [klein] 5.6B",
            "family": "flux",
            "asset_kind": "checkpoint",
            "installed": True,
        }
    )
    assert entry["registry_id"] == "flux_3_klein"
    assert entry["registry_family"] == "flux_3"
    assert entry["cost_tier"] == "free_local"
    assert entry["default_steps"] == 16
    assert entry["default_cfg"] == 1.0
    assert entry["default_sampler"] == "DDIM Trailing"

    studio_yaml = tmp_path / "studio.yaml"
    studio_yaml.write_text(
        """
studio_name: Cycle 1 Test
engines:
  - id: blueprint-local
    name: Blueprint
    role: image
    adapter: blueprint
    enabled: true
  - id: mac-drawthings
    name: Mac Draw Things
    role: image
    adapter: draw_things_grpc
    endpoint: localhost:7859
    enabled: true
    default_model: flux_3_klein_q8p.ckpt
""",
        encoding="utf-8",
    )
    app = create_app(
        config_path=studio_yaml,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    eng = next(e for e in app.state.config_manager.load().engines if e.id == "mac-drawthings")
    fake_probe = EngineProbeResult(
        engine_id="mac-drawthings",
        adapter="draw_things_grpc",
        status="online",
        online=True,
        models=["flux_3_klein_q8p.ckpt", "wai_shuffle_noob_f16.ckpt"],
        headroom=HeadroomEvaluation(
            eligible=True,
            online=True,
            memory_available_gb=28.08,
        ),
    )
    app.state.engine_registry._probe_cache["mac-drawthings"] = fake_probe
    listed = list_engine_models(eng, registry=app.state.engine_registry, include_catalog=False, genre="cyberpunk_noir")
    assert listed["models"]

    with TestClient(app) as client:
        resp = client.get("/api/engines/mac-drawthings/models?genre=cyberpunk_noir&include_catalog=false")
        assert resp.status_code == 200
        models = {m["file"]: m for m in resp.json()["models"]}
        klein = models["flux_3_klein_q8p.ckpt"]
        assert klein["default_steps"] == 16
        assert klein["registry_id"] == "flux_3_klein"
        assert klein["vram_fit"] == "fits"
        assert float(klein["recommendation_score"]) > 70.0
        assert models["wai_shuffle_noob_f16.ckpt"]["registry_family"] == "noobai"


def test_charsheet_hair_lock_skips_eyewear_and_trims_prepositions() -> None:
    hair, pal = extract_hair_and_palette_locks(
        name="Vex",
        canonical_hair_lock="",
        default_wardrobe="cropped glossy black leather jacket over cyan-lit mesh top, black cargo pants",
        accessories="neon cyan translucent visor band across eyes, chrome ear cuff",
        sheet_notes="Cyber hacker with short platinum bob and glowing cybernetics",
    )
    assert hair == "short platinum bob"
    assert "visor" not in hair.lower()
    assert not any(p.lower().endswith(" over") for p in pal)

    # Full head-covering helmet remains a valid fallback only when no actual hair exists
    helmet_hair, _ = extract_hair_and_palette_locks(
        name=" Troopers",
        default_wardrobe="matte white ceramic armor",
        accessories="obsidian tactical helmet",
    )
    assert "helmet" in helmet_hair.lower()


def test_render_service_uses_registry_sampler_defaults_when_slot_knobs_unset(tmp_path: Path) -> None:
    studio_yaml = tmp_path / "studio.yaml"
    studio_yaml.write_text(
        """
studio_name: Cycle 1 Render Defaults Test
engines:
  - id: blueprint-local
    name: Blueprint
    role: image
    adapter: blueprint
    enabled: true
  - id: local-tiiny
    name: Local Tiiny
    role: both
    adapter: tiiny_ai
    endpoint: https://example.invalid
    enabled: true
""",
        encoding="utf-8",
    )
    app = create_app(
        config_path=studio_yaml,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    captured: list[AdapterRenderRequest] = []

    class _FakeTiinyAdapter:
        adapter_type = "tiiny_ai"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["Tongyi-MAI/Z-Image-Turbo"],
            )

        def render_panel(self, engine: EngineConfig, req: AdapterRenderRequest, emit_event: Any = None) -> AdapterRenderResult:
            from PIL import Image

            captured.append(req)
            Image.new("RGB", (512, 512), (20, 40, 80)).save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=512,
                height=512,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or "Tongyi-MAI/Z-Image-Turbo",
                sampler=req.sampler,
                steps=req.steps,
                cfg_scale=req.cfg_scale,
                is_inpaint=False,
            )

    app.state.engine_registry._image_adapters["tiiny_ai"] = _FakeTiinyAdapter()
    store = app.state.project_store
    proj = store.create_project(
        slug="defaults-test",
        title="Defaults Test",
        default_image_engine_id="local-tiiny",
        initial_template="turning_point_4panel",
        page_count=1,
    )
    proj.pages[0].slots["s1"].panel_type = "environment"
    proj.pages[0].slots["s1"].chunks = ["neon skyline", "", "", ""]
    store.save_project(proj)

    with TestClient(app) as client:
        resp = client.post(
            "/api/projects/defaults-test/slots/s1/render?page_number=1",
            json={"page_number": 1, "engine_id": "local-tiiny", "model": "Tongyi-MAI/Z-Image-Turbo"},
        )
        assert resp.status_code == 200
        render = resp.json()["render"]
    assert captured and captured[0].steps == 8
    assert captured[0].cfg_scale == 1.0
    assert render["steps"] == 8
