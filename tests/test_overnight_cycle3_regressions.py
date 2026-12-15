"""Cycle 3 overnight regressions: cast deduplication, Tiiny half-open recovery, 502 handling, and location telemetry."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters import tiiny as tiiny_mod
from panelpress.adapters.base import AdapterRenderRequest, AdapterRenderResult
from panelpress.app import create_app
from panelpress.charsheet_kit import upsert_character_profile
from panelpress.compositor.koma import render_koma_page
from panelpress.models import EngineConfig, LocationProfile, Slot
from panelpress.project_store import ProjectStore
from panelpress.showrunner import _apply_state_mutation_in_place


def _make_png_bytes(width: int = 896, height: int = 768) -> bytes:
    img = Image.new("RGB", (width, height), (210, 130, 140))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_upsert_character_profile_deduplicates_hyphens_and_names(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    project = store.create_project(slug="dedup-cast", title="Dedup Cast")

    first = upsert_character_profile(
        project,
        {
            "profile_id": "camila-reyes",
            "name": "Camila Reyes",
            "canonical_hair_lock": "wavy honey-blonde shoulder-length hair",
            "default_wardrobe": "coral satin crop top, white denim shorts",
        },
    )
    first.sheet_paths = ["cast/camila-reyes_sheet_1.png"]

    second = upsert_character_profile(
        project,
        {
            "name": "Camila Reyes",
            "default_wardrobe": "white cropped leather jacket over coral satin crop top",
        },
    )
    assert second.id == "camila-reyes"
    assert list(project.cast.keys()) == ["camila-reyes"]
    assert project.cast["camila-reyes"].sheet_paths == ["cast/camila-reyes_sheet_1.png"]

    third = upsert_character_profile(
        project,
        {
            "id": "camila_reyes",
            "name": "Camila Reyes",
            "accessories": "rose-gold aviator sunglasses",
        },
    )
    assert third.id == "camila-reyes"
    assert list(project.cast.keys()) == ["camila-reyes"]
    assert third.accessories == "rose-gold aviator sunglasses"


def test_tiiny_render_panel_recovers_timeout_circuit_but_fails_fast_on_502_lock(
    tmp_path: Path,
) -> None:
    base_url = "http://127.0.0.1:8080"
    engine = EngineConfig(
        id="local-tiiny",
        name="Local Tiiny",
        role="both",
        adapter="tiiny_ai",
        enabled=True,
        endpoint=base_url,
        default_model="orcarouter/Qwen4-35B-A3B-Uncensored",
        extra={"default_image_model": "Tongyi-MAI/Z-Image-Turbo"},
    )
    adapter = tiiny_mod.TiinyAdapter()
    req = AdapterRenderRequest(
        job_id="job_test",
        project_slug="tiiny-recover",
        page_number=1,
        slot_id="s1",
        panel_id="p1_s1",
        render_id="ren_test",
        out_path=tmp_path / "p1_s1.png",
        width=896,
        height=768,
        chunks=("hero", "leather jacket", "dramatic angle", "sunset balcony"),
        prompt="sunset balcony",
        steps=8,
        cfg_scale=1.0,
        sampler="Euler",
        seed=42,
    )

    # 1. Transient TimeoutError breaker should recover via bypass_circuit probe
    tiiny_mod._clear_circuit(base_url)
    tiiny_mod._trip_circuit(base_url, "TimeoutError: The read operation timed out")

    def fake_http_json(method: str, url: str, **kwargs):
        if "/api/v1/models/running" in url:
            return {"npu_used": 23, "models": [{"id": "Tongyi-MAI/Z-Image-Turbo", "npu_usage": 23}]}
        if "/api/v1/models/" in url:
            return {"data": [{"id": "Tongyi-MAI/Z-Image-Turbo", "npu_usage": 23}]}
        raise AssertionError(f"Unexpected _http_json URL: {url}")

    def fake_gen_image(*, out_path: Path, **kwargs):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(_make_png_bytes(896, 768))
        return {"render_size": [896, 768], "reference_count": 0}

    with (
        patch.object(tiiny_mod, "_http_json", side_effect=fake_http_json),
        patch.object(tiiny_mod, "generate_tiiny_image", side_effect=fake_gen_image),
    ):
        res = adapter.render_panel(engine, req)
    assert res.model == "Tongyi-MAI/Z-Image-Turbo"
    assert res.image_path.is_file()

    # 2. HTTP 502 (locked) breaker must still fail fast without bypassing
    tiiny_mod._clear_circuit(base_url)
    tiiny_mod._trip_circuit(base_url, "HTTP 502 (locked)")
    with pytest.raises(RuntimeError, match="circuit open"):
        adapter.render_panel(engine, req)
    tiiny_mod._clear_circuit(base_url)


def test_cast_sheet_endpoint_returns_502_on_adapter_runtime_error(tmp_path: Path) -> None:
    config_path = tmp_path / "studio.yaml"
    config_path.write_text(
        """
schema_version: 1
default_image_engine_id: local-tiiny
default_writer_engine_id: local-tiiny
engines:
  - id: blueprint-local
    name: Blueprint Layout
    role: image
    adapter: blueprint
    enabled: true
  - id: local-tiiny
    name: Local Tiiny NPU
    role: both
    adapter: tiiny_ai
    enabled: true
    endpoint: http://127.0.0.1:8080
    default_model: orcarouter/Qwen4-35B-A3B-Uncensored
    extra:
      default_image_model: Tongyi-MAI/Z-Image-Turbo
""",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=config_path,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)
    r = client.post(
        "/api/projects",
        json={"slug": "cast-502", "title": "Cast 502", "default_image_engine_id": "local-tiiny"},
    )
    assert r.status_code in (200, 201)
    proj = app.state.project_store.get_project("cast-502")
    upsert_character_profile(
        proj,
        {
            "profile_id": "dante-mercer",
            "name": "Dante Mercer",
            "canonical_hair_lock": "messy dark espresso hair",
            "default_wardrobe": "cyan silk shirt, tan trousers",
        },
    )
    app.state.project_store.save_project(proj)

    tiiny_adapter = app.state.engine_registry.get_image_adapter("tiiny_ai")
    assert tiiny_adapter is not None
    with patch.object(tiiny_adapter, "render_panel", side_effect=RuntimeError("circuit open")):
        resp = client.post(
            "/api/projects/cast-502/cast/dante-mercer/sheet",
            json={"generate": True, "engine_id": "local-tiiny"},
        )
    assert resp.status_code == 502
    assert "circuit open" in resp.json()["detail"]


def test_location_sheet_reports_actual_adapter_model_name(tmp_path: Path) -> None:
    config_path = tmp_path / "studio.yaml"
    config_path.write_text(
        """
schema_version: 1
default_image_engine_id: local-tiiny
default_writer_engine_id: local-tiiny
engines:
  - id: blueprint-local
    name: Blueprint Layout
    role: image
    adapter: blueprint
    enabled: true
  - id: local-tiiny
    name: Local Tiiny NPU
    role: both
    adapter: tiiny_ai
    enabled: true
    endpoint: http://127.0.0.1:8080
    default_model: orcarouter/Qwen4-35B-A3B-Uncensored
    extra:
      default_image_model: Tongyi-MAI/Z-Image-Turbo
""",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=config_path,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    store = app.state.project_store
    registry = app.state.engine_registry
    svc = app.state.render_service

    proj = store.create_project(
        slug="loc-model-check",
        title="Loc Model Check",
        default_image_engine_id="local-tiiny",
    )
    proj.locations["rooftop-lounge"] = LocationProfile(
        id="rooftop-lounge",
        name="Rooftop Lounge",
        description="Sunset Art Deco rooftop deck",
    )
    store.save_project(proj)

    def fake_render(engine, req, emit_event=None):
        out = Path(req.out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_make_png_bytes(1024, 640))
        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=out,
            width=1024,
            height=640,
            seed=7,
            engine_id=engine.id,
            model="Tongyi-MAI/Z-Image-Turbo",
            elapsed_sec=0.1,
        )

    adapter = registry.get_image_adapter("tiiny_ai")
    assert adapter is not None
    with patch.object(adapter, "render_panel", side_effect=fake_render):
        res = svc.render_location_sheet("loc-model-check", "rooftop-lounge", engine_id="local-tiiny")

    assert res["ok"] is True
    assert res["model"] == "Tongyi-MAI/Z-Image-Turbo"


def test_tiiny_zimage_uses_compiled_prompt_hair_and_wardrobe_even_with_ref_labels(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "studio.yaml"
    config_path.write_text(
        """
schema_version: 1
default_image_engine_id: local-tiiny
default_writer_engine_id: local-tiiny
engines:
  - id: blueprint-local
    name: Blueprint Layout
    role: image
    adapter: blueprint
    enabled: true
  - id: local-tiiny
    name: Local Tiiny NPU
    role: both
    adapter: tiiny_ai
    enabled: true
    endpoint: http://127.0.0.1:8080
    default_model: orcarouter/Qwen4-35B-A3B-Uncensored
    extra:
      default_image_model: Tongyi-MAI/Z-Image-Turbo
""",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=config_path,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    store = app.state.project_store
    client = TestClient(app)

    proj = store.create_project(
        slug="zimage-hairlock",
        title="Hair Lock",
        default_image_engine_id="local-tiiny",
    )
    sheet = tmp_path / "projects" / "zimage-hairlock" / "cast" / "camila_sheet.png"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.write_bytes(_make_png_bytes(832, 1216))
    c1 = upsert_character_profile(
        proj,
        {
            "profile_id": "camila-reyes",
            "name": "Camila Reyes",
            "canonical_hair_lock": "wavy honey-blonde shoulder-length hair",
            "default_wardrobe": "coral satin crop top, white denim shorts",
        },
    )
    c1.sheet_paths = ["cast/camila_sheet.png"]
    upsert_character_profile(
        proj,
        {
            "profile_id": "dante-mercer",
            "name": "Dante Mercer",
            "canonical_hair_lock": "messy dark espresso hair",
            "default_wardrobe": "unbuttoned cyan silk Hawaiian shirt, tan trousers",
        },
    )
    slot = proj.pages[0].slots["s1"]
    assert isinstance(slot, Slot)
    slot.character_profile_ids = ["camila-reyes", "dante-mercer"]
    slot.chunks = [
        "Camila Reyes and Dante Mercer arguing on sunset terrace",
        "casual summer wear",
        "Camila glares while leaning over the railing",
        "golden-hour Ocean Drive rooftop",
    ]
    store.save_project(proj)

    base_url = "http://127.0.0.1:8080"
    captured_prompts: list[str] = []

    def fake_http_json(method: str, url: str, **kwargs):
        if "/api/v1/models/running" in url:
            return {"npu_used": 23, "models": [{"id": "Tongyi-MAI/Z-Image-Turbo", "npu_usage": 23}]}
        if "/api/v1/models/" in url:
            return {"data": [{"id": "Tongyi-MAI/Z-Image-Turbo", "npu_usage": 23}]}
        raise AssertionError(f"Unexpected _http_json URL: {url}")

    def fake_gen_image(*, prompt: str, out_path: Path, **kwargs):
        captured_prompts.append(prompt)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(_make_png_bytes(1024, 640))
        return {"render_size": [1024, 640], "reference_count": 0}

    tiiny_mod._clear_circuit(base_url)
    with (
        patch.object(tiiny_mod, "_http_json", side_effect=fake_http_json),
        patch.object(tiiny_mod, "generate_tiiny_image", side_effect=fake_gen_image),
    ):
        resp = client.post(
            "/api/projects/zimage-hairlock/slots/s1/render",
            json={
                "page_number": 1,
                "engine_id": "local-tiiny",
                "model": "Tongyi-MAI/Z-Image-Turbo",
                "ensure_cast_sheets": False,
            },
        )
    assert resp.status_code == 200

    assert len(captured_prompts) == 1
    sent = captured_prompts[0].lower()
    assert "honey-blonde" in sent
    assert "dark espresso hair" in sent


def test_koma_header_renames_mismatched_page_prefix_and_cover_warns_on_balloons(
    tmp_path: Path,
) -> None:
    import inspect

    out_png = tmp_path / "page_02.png"
    spec = {
        "page_number": 2,
        "template_id": "turning_point_4panel",
        "scene_header": "PAGE 1 -- THE ROOFTOP MEET",
        "panels": [{"slot_id": sid} for sid in ("s1", "s2", "s3", "s4")],
    }
    captured_labels: list[str] = []

    from PIL import ImageDraw

    orig_text = ImageDraw.ImageDraw.text

    def spy_text(self, xy, text, *args, **kwargs):
        captured_labels.append(str(text))
        return orig_text(self, xy, text, *args, **kwargs)

    with patch.object(ImageDraw.ImageDraw, "text", new=spy_text):
        render_koma_page(
            spec,
            out_png,
            comic_title="NEON HEAT",
            project_root=tmp_path,
        )
    assert any("SCENE 1 -- THE ROOFTOP MEET" in lbl for lbl in captured_labels)
    assert any("PAGE 02" in lbl for lbl in captured_labels)

    store = ProjectStore(tmp_path / "projects")
    proj = store.create_project(
        slug="cover-warn",
        title="Cover Warn",
        page_count=1,
        include_covers=True,
    )
    res = _apply_state_mutation_in_place(
        proj,
        "write_page_panels",
        {
            "page_number": 1,
            "panels": [
                {
                    "slot_id": "s1",
                    "chunks": ["Hero", "Jacket", "Smirking", "Sunset"],
                    "balloons": [{"speaker": "Hero", "text": "Cover talk", "style": "speech"}],
                },
                {"slot_id": "s2", "chunks": ["Hero", "Jacket", "Portrait", "Skyline"]},
            ],
        },
        project_dir=tmp_path / "projects" / "cover-warn",
    )
    assert "speech balloon(s)" in res["summary"]
    assert inspect.isfunction(_apply_state_mutation_in_place)
