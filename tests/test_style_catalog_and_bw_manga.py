"""Tests for smart ranked model catalog, style-aware Showrunner context, and deterministic B&W Manga mode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.charsheet_kit import (
    apply_bw_manga_prompt_directives,
    strip_color_adjectives_for_bw_manga,
)
from panelpress.compositor.koma import apply_bw_manga_panel_grade, render_koma_page
from panelpress.model_manager import (
    annotate_model_catalog_entry,
    list_engine_models,
    summarize_installed_style_capabilities,
)
from panelpress.models import CastMember, EngineConfig, Page, ProjectState, Slot
from panelpress.project_store import ProjectStore
from panelpress.render_service import RenderService
from panelpress.showrunner import _build_system_prompt
from panelpress.sse import SSEBus


def test_ranked_drawthings_catalog_puts_recommended_ahead_of_legacy_and_checks_lora_compat(
    monkeypatch,
) -> None:
    fake_models = [
        {
            "file": "redshift_v1.ckpt",
            "name": "3D Model (Redshift v1)",
            "family": "other",
            "version": "v1",
            "asset_kind": "checkpoint",
            "media_type": "image",
            "download_url": "https://static.drawthings.ai/redshift_v1.ckpt",
        },
        {
            "file": "animagine_xl_v3.1_q5p.ckpt",
            "name": "Animagine XL v3.1 (5-bit)",
            "family": "sdxl",
            "version": "sdxl_base_v0.9",
            "asset_kind": "checkpoint",
            "media_type": "image",
            "download_url": "https://static.drawthings.ai/animagine_xl_v3.1_q5p.ckpt",
        },
        {
            "file": "flux_1_kontext_dev_q8p.ckpt",
            "name": "FLUX.1 Kontext [dev]",
            "family": "kontext",
            "version": "flux1",
            "asset_kind": "checkpoint",
            "media_type": "image",
            "download_url": "https://static.drawthings.ai/flux_1_kontext_dev_q8p.ckpt",
        },
        {
            "file": "juggernaut_xl_ragnarok_f16.ckpt",
            "name": "Juggernaut XL Ragnarok (FP16)",
            "family": "sdxl",
            "version": "sdxl_base_v0.9",
            "asset_kind": "checkpoint",
            "media_type": "image",
            "download_url": "https://static.drawthings.ai/juggernaut_xl_ragnarok_f16.ckpt",
        },
    ]
    fake_loras = [
        {
            "file": "adams_artwork_v1_lora_f16.ckpt",
            "name": "Adam's Artwork Style v.1",
            "family": "other",
            "version": "v1",
            "asset_kind": "lora",
            "media_type": "image",
            "download_url": "https://static.drawthings.ai/adams_artwork_v1_lora_f16.ckpt",
        },
        {
            "file": "qwen_edit_2509_anything2real_lora_f16.ckpt",
            "name": "Qwen Edit 2509 Anything2Real",
            "family": "qwen",
            "version": "qwen_image",
            "asset_kind": "lora",
            "media_type": "image",
            "download_url": "https://static.drawthings.ai/qwen_edit_2509_anything2real_lora_f16.ckpt",
        },
        {
            "file": "fix_hands_slider_lora_f16.ckpt",
            "name": "Fix Hands Slider",
            "family": "sdxl",
            "version": "sdxl_base_v0.9",
            "asset_kind": "lora",
            "media_type": "image",
            "download_url": "https://static.drawthings.ai/fix_hands_slider_lora_f16.ckpt",
        },
    ]
    monkeypatch.setattr("panelpress.model_manager.fetch_drawthings_catalog", lambda refresh=False: list(fake_models))
    monkeypatch.setattr("panelpress.model_manager.fetch_drawthings_lora_catalog", lambda force_refresh=False: list(fake_loras))

    eng = EngineConfig(
        id="mac-dt",
        name="Mac DT",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
        default_model="nova_anime_xl_f16.ckpt",
    )
    registry = EngineRegistry()
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="mac-dt",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            active_model="nova_anime_xl_f16.ckpt",
            models=["nova_anime_xl_f16.ckpt", "qwen_image_2.1_turbo_q8p.ckpt"],
            inventory={
                "models": [
                    {"file": "nova_anime_xl_f16.ckpt", "name": "Nova-Anime-XL", "version": "sdxl_base_v0.9"},
                    {"file": "qwen_image_2.1_turbo_q8p.ckpt", "name": "Qwen Image 2.1 Turbo", "version": "qwen_image_2.1"},
                ],
                "loras": [],
            },
        ),
    )

    res = list_engine_models(eng, registry=registry, include_catalog=True)
    catalog_only = [m for m in res["models"] if not m["installed"]]
    assert [m["file"] for m in catalog_only] == [
        "flux_1_kontext_dev_q8p.ckpt",
        "juggernaut_xl_ragnarok_f16.ckpt",
        "animagine_xl_v3.1_q5p.ckpt",
        "redshift_v1.ckpt",
    ]
    assert catalog_only[0]["tier"] == "recommended"
    assert catalog_only[0]["supports_reference"] is True
    assert catalog_only[-1]["tier"] == "legacy"

    loras = res["loras"]
    qwen_lora = next(lr for lr in loras if lr["file"] == "qwen_edit_2509_anything2real_lora_f16.ckpt")
    sdxl_lora = next(lr for lr in loras if lr["file"] == "fix_hands_slider_lora_f16.ckpt")
    v1_lora = next(lr for lr in loras if lr["file"] == "adams_artwork_v1_lora_f16.ckpt")
    # qwen_image v1 LoRAs are NOT compatible with qwen_image_2.1 checkpoints
    assert qwen_lora["compatible_with_installed"] is False
    assert sdxl_lora["compatible_with_installed"] is True
    assert v1_lora["compatible_with_installed"] is False
    # Compatible & recommended LoRAs sort before incompatible legacy v1 LoRAs
    assert loras.index(sdxl_lora) < loras.index(qwen_lora)
    assert loras.index(qwen_lora) < loras.index(v1_lora)
    assert loras.index(sdxl_lora) < loras.index(v1_lora)

    ann = annotate_model_catalog_entry({"file": "z_image_turbo_1.0_q8p.ckpt", "version": "z_image"})
    assert ann["tier"] == "recommended"
    assert "photoreal" in ann["style_tags"]


def test_bw_manga_prompt_stripping_and_deterministic_compositor_grade(tmp_path: Path) -> None:
    stripped = strip_color_adjectives_for_bw_manga(
        "emerald-green bob hair, bright red riding cloak over cobalt blue peacoat, full-color illustration"
    )
    assert "emerald" not in stripped.lower()
    assert "red" not in stripped.lower()
    assert "cobalt" not in stripped.lower()
    assert "bob hair" in stripped.lower()
    assert "riding cloak" in stripped.lower()
    assert "peacoat" in stripped.lower()

    pos, neg = apply_bw_manga_prompt_directives("1girl, bright red cape", "worst quality")
    assert "halftone screentone" in pos.lower()
    assert "monochrome" in pos.lower()
    assert "full color" in neg.lower()

    # Deterministic grade converts vibrant RGB panel into strictly monochrome R==G==B RGB output
    colorful = Image.new("RGB", (256, 256), (40, 180, 95))
    draw = ImageDraw.Draw(colorful)
    draw.rectangle([40, 40, 210, 210], fill=(220, 45, 35))
    graded = apply_bw_manga_panel_grade(colorful)
    arr = np.asarray(graded)
    assert graded.mode == "RGB"
    assert np.array_equal(arr[:, :, 0], arr[:, :, 1])
    assert np.array_equal(arr[:, :, 1], arr[:, :, 2])

    # Full B5 page render in bw_manga mode preserves 1280x1816 RGB and produces grayscale panels
    panel_path = tmp_path / "panel.png"
    colorful.resize((896, 832)).save(panel_path, "PNG")
    out_page = tmp_path / "bw_page.png"
    # Attach vibrant panel to slot s1 via page_spec dict
    spec = {
        "page_number": 1,
        "template_id": "turning_point_4panel",
        "scene_header": "CHAPTER 1",
        "panels": [
            {"panel_id": "p1_s1", "image_path": str(panel_path), "balloons": [], "captions": [], "sfx": []},
            {"panel_id": "p1_s2", "image_path": str(panel_path), "balloons": [], "captions": [], "sfx": []},
            {"panel_id": "p1_s3", "image_path": str(panel_path), "balloons": [], "captions": [], "sfx": []},
            {"panel_id": "p1_s4", "image_path": str(panel_path), "balloons": [], "captions": [], "sfx": []},
        ],
    }
    render_koma_page(spec, out_page, comic_title="MANGA TEST", render_mode="bw_manga")
    with Image.open(out_page) as rendered:
        assert rendered.size == (1280, 1816)
        assert rendered.mode == "RGB"
        r_arr = np.asarray(rendered)
        # Check center of s1 panel bbox [32, 68, 628, 660] -> strictly monochrome (R==G==B)
        sample = r_arr[200:400, 200:400]
        assert np.array_equal(sample[:, :, 0], sample[:, :, 1])
        assert np.array_equal(sample[:, :, 1], sample[:, :, 2])
        # Check header bar at top has zero red (#E5484D) or cyan (#00cec9) accent
        hdr_sample = r_arr[53, 100:500]
        assert np.array_equal(hdr_sample[:, 0], hdr_sample[:, 1])
        assert np.array_equal(hdr_sample[:, 1], hdr_sample[:, 2])


def test_project_render_mode_persistence_prompt_compile_and_showrunner_capabilities(
    monkeypatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\nengines:\n  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(config_path=cfg_path, local_config_path=local_cfg, projects_dir=projects_dir)
    client = TestClient(app)

    resp = client.post(
        "/api/projects",
        json={"slug": "bw-manga-test", "title": "Ink Shadow", "render_mode": "bw_manga"},
    )
    assert resp.status_code == 201
    assert resp.json()["project"]["render_mode"] == "bw_manga"

    patch_resp = client.patch("/api/projects/bw-manga-test", json={"render_mode": "color"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["project"]["render_mode"] == "color"
    patch_resp2 = client.patch("/api/projects/bw-manga-test", json={"render_mode": "bw_manga"})
    assert patch_resp2.status_code == 200
    assert patch_resp2.json()["project"]["render_mode"] == "bw_manga"

    # Prompt compilation strips conflicting colors on bw_manga
    store = ProjectStore(projects_dir)
    proj = store.get_project("bw-manga-test")
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=("hero in bright red cape", "cobalt coat", "standing", "full color street"),
    )
    svc = RenderService(
        config_manager=app.state.config_manager,
        project_store=store,
        sse_bus=SSEBus(),
        engine_registry=app.state.engine_registry,
    )
    eng = EngineConfig(id="bp", name="BP", role="image", adapter="blueprint", enabled=True)
    pos, neg = svc._compile_prompts(
        engine=eng,
        slot=slot,
        project=proj,
        model_name="",
        ref_labels=[],
    )
    assert "red" not in pos.lower()
    assert "cobalt" not in pos.lower()
    assert "halftone screentone" in pos.lower()
    assert "full color" in neg.lower()

    # Showrunner system prompt exposes render_mode + installed style capabilities
    dt_eng = EngineConfig(
        id="mac-dt",
        name="Mac DT",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
    )
    reg = EngineRegistry()
    monkeypatch.setattr(
        reg,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="mac-dt",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            inventory={
                "models": [
                    {"file": "nova_anime_xl_f16.ckpt", "name": "Nova Anime XL", "version": "sdxl_base_v0.9"}
                ]
            },
        ),
    )
    cap_summary = summarize_installed_style_capabilities([dt_eng], reg)
    assert "nova_anime_xl_f16.ckpt" in cap_summary
    assert "anime" in cap_summary
    sys_prompt = _build_system_prompt(
        ProjectState(
            slug="bw-manga-test",
            title="Ink Shadow",
            render_mode="bw_manga",
            cast={"hero": CastMember(id="hero", name="Hero")},
            pages=[
                Page(
                    page_number=1,
                    template_id="turning_point_4panel",
                    slots={
                        "s1": slot,
                        "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                        "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                        "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                    },
                )
            ],
        ),
        autonomy=5,
        active_page=1,
        active_slot="s1",
        style_capabilities=cap_summary,
    )
    assert "render_mode=bw_manga" in sys_prompt
    assert "Installed Image Style Capabilities:" in sys_prompt
    assert "nova_anime_xl_f16.ckpt" in sys_prompt
