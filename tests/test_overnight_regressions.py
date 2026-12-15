"""Permanent regression tests locking every bug & calibration fix from the overnight dogfooding run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress import charsheet_kit
from panelpress.adapters import drawthings_client, drawthings_grpc, tiiny
from panelpress.adapters.base import (
    AdapterRenderRequest,
    EngineProbeResult,
)
from panelpress.app import create_app
from panelpress.models import UNIVERSAL_NEGATIVE, CastMember, EngineConfig, ProjectState, Slot
from panelpress.qa_service import (
    _discover_vlm_candidates,
    audit_panel_image,
    build_vlm_critic_messages,
)
from panelpress.render_service import resolve_slot_reference_images
from panelpress.showrunner import _apply_slot_patch_to_slot, _ensure_cast_sheets_before_renders


def _make_studio_png(path: Path, size: tuple[int, int] = (768, 1024), bg=(252, 252, 252)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(im)
    cx = size[0] // 2
    draw.rectangle([cx - 80, size[1] // 6, cx + 80, int(size[1] * 0.85)], fill=(180, 70, 50))
    im.save(path, format="PNG")
    return path


def test_universal_negative_does_not_ban_hair_colors() -> None:
    low = UNIVERSAL_NEGATIVE.lower()
    assert "blonde hair" not in low
    assert "pink hair" not in low
    assert "blue hair" not in low
    assert "bad hands" in low
    assert "watermark" in low


def test_tiiny_dual_role_never_sends_chat_model_to_image_endpoint(
    monkeypatch, tmp_path: Path
) -> None:
    captured_models: list[str] = []

    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **_kw: {
            "up": True,
            "url": "http://127.0.0.1:8080",
            "chat_models": ["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"],
            "image_models": [
                tiiny.TIINY_QWEN_IMAGE_MODEL,
                tiiny.TIINY_CHARSHEET_MODEL,
                tiiny.TIINY_ZIMAGE_MODEL,
            ],
            "qwen_image_available": True,
            "charsheet_available": True,
            "zimage_available": True,
        },
    )

    @tiiny.contextlib.contextmanager
    def _noop_art(*_a, **_kw):
        yield

    monkeypatch.setattr(tiiny, "tiiny_art_mode", _noop_art)

    def _fake_gen(**kwargs):
        captured_models.append(str(kwargs["model_id"]))
        out_p = Path(kwargs["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (120, 140, 160)).save(out_p)
        return {"ok": True, "render_size": [kwargs["width"], kwargs["height"]], "reference_count": 0}

    monkeypatch.setattr(tiiny, "generate_tiiny_image", _fake_gen)

    eng = EngineConfig(
        id="tiiny-npu",
        name="Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:8080",
        default_model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
    )
    adapter = tiiny.TiinyAdapter()
    res = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren1",
            out_path=tmp_path / "p1_s1.png",
            width=768,
            height=896,
            chunks=("Grumpy orange tabby cat", "white apron", "whisking broth", "ramen stand"),
            model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
        ),
    )
    assert res.image_path.is_file()
    assert len(captured_models) == 1
    assert "Huihui-Ornith" not in captured_models[0]
    # Without reference images, Tiiny prefers fast Z-Image-Turbo over heavy Qwen-Image
    assert captured_models[0] == tiiny.TIINY_ZIMAGE_MODEL

    # With reference images, Tiiny routes to reference-capable Qwen-Image (still never chat LLM)
    ref_sheet = _make_studio_png(tmp_path / "cat_ref.png", (512, 768))
    res_ref = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j2",
            project_slug="demo",
            page_number=1,
            slot_id="s2",
            panel_id="p1_s2",
            render_id="ren2",
            out_path=tmp_path / "p1_s2.png",
            width=768,
            height=896,
            chunks=("Grumpy orange tabby cat", "white apron", "whisking broth", "ramen stand"),
            model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
            reference_images=[ref_sheet],
        ),
    )
    assert res_ref.image_path.is_file()
    assert captured_models[-1] == tiiny.TIINY_QWEN_IMAGE_MODEL


def test_tiiny_chat_prefers_abliterated_default_model(monkeypatch) -> None:
    chosen_models: list[str] = []

    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **_kw: {
            "up": True,
            "url": "http://127.0.0.1:8080",
            "chat_models": [
                "Qwen/Qwen3.6-35B-A3B-Turbo",
                "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
            ],
            "running_models": ["Qwen/Qwen3.6-35B-A3B-Turbo"],
            "running_chat_models": ["Qwen/Qwen3.6-35B-A3B-Turbo"],
            "model_npu_map": {},
        },
    )
    monkeypatch.setattr(
        tiiny,
        "ensure_tiiny_model_loaded",
        lambda _url, mid, **_kw: {"status": "ready", "model_id": mid},
    )

    def _fake_chat(**kwargs):
        chosen_models.append(str(kwargs["model"]))
        return {"model": kwargs["model"], "raw_content": "ok", "reasoning_field": "", "tool_calls": []}

    monkeypatch.setattr(tiiny, "call_tiiny_chat", _fake_chat)

    eng = EngineConfig(
        id="tiiny-npu",
        name="Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:8080",
        default_model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
    )
    adapter = tiiny.TiinyAdapter()
    out = adapter.chat(eng, [{"role": "user", "content": "hi"}])
    assert out["model"] == "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"
    assert chosen_models == ["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"]


def test_drawthings_dmd2_and_lightning_lora_knob_guards_and_sdxl_lora_filtering(
    monkeypatch, tmp_path: Path
) -> None:
    # 1. DMD2 4-step LoRA overrides DPM++ 2M AYS -> LCM, steps <= 4, CFG <= 1.0
    dmd = drawthings_client.normalize_drawthings_knobs(
        model="nova_anime_xl_f16.ckpt",
        sampler="DPM++ 2M AYS",
        steps=24,
        cfg_scale=5.5,
        loras=[{"file": "dmd2_sdxl_4_step_lora_f16.ckpt", "weight": 1.0}],
    )
    assert dmd["has_dmd2"] is True
    assert dmd["sampler"] == "LCM"
    assert dmd["steps"] == 4
    assert dmd["cfg_scale"] == 1.0

    # 2. SDXL Lightning 8-step LoRA overrides DPM++ 2M AYS -> Euler A Trailing, steps <= 8, CFG <= 1.5
    lt = drawthings_client.normalize_drawthings_knobs(
        model="nova_anime_xl_f16.ckpt",
        sampler="DPM++ 2M AYS",
        steps=24,
        cfg_scale=5.5,
        loras=[{"file": "sdxl_lightning_8_step_lora_f16.ckpt", "weight": 1.0}],
    )
    assert lt["has_lightning"] is True
    assert lt["sampler"] == "Euler A Trailing"
    assert lt["steps"] == 8
    assert lt["cfg_scale"] <= 1.5

    # 3. Rendering Qwen 2.1 strips SDXL-only LoRAs
    sent_loras: list[Any] = []
    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda *_a, **_kw: EngineProbeResult(
            engine_id="dt",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            models=["qwen_image_2.1_turbo_q8p.ckpt"],
            inventory={
                "models": [{"file": "qwen_image_2.1_turbo_q8p.ckpt", "version": "qwen_image_2.1"}],
                "loras": [{"file": "fix_hands_slider_lora_f16.ckpt", "version": "sdxl_base_v0.9"}],
            },
        ),
    )

    def _fake_gen(**kwargs):
        sent_loras.append(kwargs.get("loras"))
        out_p = Path(kwargs["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (100, 110, 120)).save(out_p)
        return out_p

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings", _fake_gen)
    eng = EngineConfig(
        id="dt",
        name="DT",
        role="image",
        adapter="draw_things_grpc",
        endpoint="127.0.0.1:7859",
        default_model="qwen_image_2.1_turbo_q8p.ckpt",
    )
    adp = drawthings_client.DrawThingsGrpcAdapter()
    adp.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j_q",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_q",
            out_path=tmp_path / "q.png",
            width=768,
            height=768,
            chunks=("hero", "", "", "bridge"),
            model="qwen_image_2.1_turbo_q8p.ckpt",
            loras=[{"file": "fix_hands_slider_lora_f16.ckpt", "weight": 1.0, "mode": "all"}],
        ),
    )
    assert sent_loras == [None]


def test_kontext_turnaround_crop_handles_1344x768_and_1920x1024_stitched_sheets(
    tmp_path: Path,
) -> None:
    # 1. 1344x768 (1.75 aspect) 3-view turnaround sheet
    turn_1344 = tmp_path / "lyra_sheet_turnaround.png"
    im = Image.new("RGB", (1344, 768), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([140, 60, 310, 720], fill=(170, 40, 40))
    d.rectangle([580, 60, 750, 720], fill=(170, 40, 40))
    d.rectangle([1020, 60, 1190, 720], fill=(170, 40, 40))
    im.save(turn_1344)

    crop1 = drawthings_grpc.extract_single_subject_ref_for_kontext(
        turn_1344, tmp_path / "cache1", portrait_only=False
    )
    assert crop1 != turn_1344
    with Image.open(crop1) as cim1:
        assert cim1.width < 500

    # 2. 1920x1024 (1.875 aspect) stitched turnaround WITH header/footer text and (230,232,236) dividers
    front = _make_studio_png(tmp_path / "front.png", (832, 1216))
    side = _make_studio_png(tmp_path / "side.png", (832, 1216))
    back = _make_studio_png(tmp_path / "back.png", (832, 1216))
    stitched = charsheet_kit.stitch_turnaround_sheet(
        front,
        side,
        back,
        tmp_path / "lyra_turnaround_ren_123.png",
        character_name="Captain Lyra Vance",
        canvas_size=(1920, 1024),
    )
    crop2 = drawthings_grpc.extract_single_subject_ref_for_kontext(
        stitched, tmp_path / "cache2", portrait_only=False
    )
    assert crop2 != stitched
    with Image.open(crop2) as cim2:
        assert cim2.width < 700


def test_resolve_slot_reference_images_dedupes_explicit_cast_sheet(tmp_path: Path) -> None:
    pdir = tmp_path / "proj"
    s_old = _make_studio_png(pdir / "cast" / "barnaby_puss_sheet_ren_old.png")
    s_new = _make_studio_png(pdir / "cast" / "barnaby_puss_turnaround_ren_new.png")

    proj = ProjectState(
        slug="cat-dedupe",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        cast={
            "barnaby_puss": CastMember(
                id="barnaby_puss",
                name="Sir Barnaby Puss",
                canonical_hair_lock="ginger tabby cat",
                sheet_paths=[
                    f"cast/{s_new.name}",
                    f"cast/{s_old.name}",
                ],
            )
        },
    )
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="character",
        character_profile_ids=["barnaby_puss"],
        reference_images=[f"cast/{s_old.name}"],
        chunks=("Sir Barnaby Puss leaping", "", "", "tavern"),
    )
    ref_paths, ref_labels = resolve_slot_reference_images(slot, proj, pdir)
    assert len(ref_paths) == 1
    assert ref_paths[0].name == s_old.name
    assert ref_labels == ["Sir Barnaby Puss"]


def test_non_human_cast_sheet_disables_human_openpose_and_1girl_tag() -> None:
    assert charsheet_kit.is_non_human_subject("Sir Barnaby Puss", "ginger tabby cat swordsman") is True
    assert charsheet_kit.is_non_human_subject("BEEP-9", "boxy brass retro robot with one blue eye") is True
    assert charsheet_kit.is_non_human_subject("Jessica Rabbit", "long wavy red hair, green eyes") is False

    cat_pos, _ = charsheet_kit.craft_charsheet_prompts(
        name="Sir Barnaby Puss",
        canonical_hair_lock="ginger tabby cat with green eyes",
        default_wardrobe="emerald velvet cape",
        family="illustrious",
        sheet_layout="portrait",
    )
    assert "1girl" not in cat_pos.lower()
    assert "solo, no humans" in cat_pos.lower()

    # Classify honesty: Illustrious/NoobAI don't run IP-Adapter in drawthings_grpc.py
    inv = {
        "models": [{"file": "nova_anime_xl_f16.ckpt", "version": "sdxl_base_v0.9"}],
        "control_nets": [
            {
                "file": "ip_adapter_plus_xl_base_open_clip_h14_f16.ckpt",
                "type": "ipadapterplus",
                "modifier": "shuffle",
                "version": "sdxl_base_v0.9",
            }
        ],
    }
    caps = charsheet_kit.classify_charsheet_model(
        "nova_anime_xl_f16.ckpt", "draw_things_grpc", probe_inventory=inv
    )
    assert caps["supports_reference"] is False


def test_vlm_qa_multi_character_refs_cast_bible_and_contradiction_enforcement(
    tmp_path: Path,
) -> None:
    pdir = tmp_path / "proj"
    panel = _make_studio_png(pdir / "panels" / "p1_s1.png", (768, 768), bg=(40, 48, 70))
    crop = _make_studio_png(pdir / "crops" / "p1_s1_crop.png", (512, 512), bg=(40, 48, 70))
    s1 = _make_studio_png(pdir / "cast" / "lyra_sheet.png", (512, 768))
    s2 = _make_studio_png(pdir / "cast" / "cat_sheet.png", (512, 768))

    proj = ProjectState(
        slug="qa-multi",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        cast={
            "lyra": CastMember(
                id="lyra",
                name="Captain Lyra",
                canonical_hair_lock="auburn braided ponytail",
                default_wardrobe="crimson pilot jacket",
                accessories="cybernetic left forearm",
                sheet_paths=["cast/lyra_sheet.png"],
            ),
            "cat": CastMember(
                id="cat",
                name="Barnaby Cat",
                canonical_hair_lock="ginger tabby cat",
                default_wardrobe="emerald cape",
                sheet_paths=["cast/cat_sheet.png"],
            ),
        },
    )
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="character",
        character_profile_ids=["lyra", "cat"],
        chunks=("Captain Lyra and Barnaby Cat", "", "", "starship hangar"),
    )

    msgs, img_count = build_vlm_critic_messages(
        panel,
        crop,
        slot,
        reference_sheets=[(s1, "Captain Lyra"), (s2, "Barnaby Cat")],
        project=proj,
    )
    assert img_count == 4  # panel + crop + BOTH cast sheets
    user_text = msgs[1]["content"][0]["text"]
    assert "Canonical Cast Bible" in user_text
    assert "auburn braided ponytail" in user_text
    assert "ginger tabby cat" in user_text

    # Contradiction enforcement: VLM reports split-screen / twin clone in defects while returning pass=true -> forced FAIL!
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: tiiny\n"
        "    name: Tiiny\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:8080\n"
        "    default_model: huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )

    class _FakeContradictoryVlm:
        adapter_type: ClassVar[str] = "tiiny_ai"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="tiiny_ai",
                status="online",
                online=True,
                models=[
                    "Qwen/Qwen3.6-35B-A3B-Turbo",
                    "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
                ],
                vlm_models=[
                    "Qwen/Qwen3.6-35B-A3B-Turbo",
                    "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
                ],
                loaded_models=["Qwen/Qwen3.6-35B-A3B-Turbo"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del engine, messages
            return {
                "model": kwargs.get("model"),
                "content": json.dumps(
                    {
                        "pass": True,
                        "score": 94,
                        "finger_anatomy_ok": True,
                        "facial_coherence_ok": True,
                        "prompt_adherence_ok": True,
                        "identity_match_ok": True,
                        "defects": [
                            "Prompt specifies a single character but the frame contains two identical ginger tabby cats (duplicated subject)."
                        ],
                        "reroll_recommended": False,
                        "notes": "Looks crisp",
                    }
                ),
                "mode": "tiiny_ai",
            }

    fake_vlm = _FakeContradictoryVlm()
    app.state.engine_registry.register_writer_adapter("tiiny_ai", fake_vlm)
    app.state.engine_registry.register_image_adapter("tiiny_ai", fake_vlm)
    cands, _, _ = _discover_vlm_candidates(app.state.config_manager, app.state.engine_registry)
    assert cands[0][1] == "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"

    report = audit_panel_image(
        image_path=panel,
        crop_path=crop,
        slot=slot,
        project=proj,
        project_dir=pdir,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        use_vlm=True,
    )
    assert report.prompt_adherence_ok is False
    assert report.passed is False
    assert report.reroll_recommended is True
    assert report.vlm_model == "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"


def test_cast_sheet_qa_audit_endpoint_and_cv_checks(tmp_path: Path) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    client = TestClient(app)
    assert client.post("/api/projects", json={"slug": "cs-qa", "title": "CS QA"}).status_code == 201
    pdir = app.state.project_store.project_dir("cs-qa")
    good_sheet = _make_studio_png(pdir / "cast" / "hero_good.png", (832, 1216), bg=(252, 252, 252))
    dark_sheet = _make_studio_png(pdir / "cast" / "hero_dark.png", (832, 1216), bg=(20, 24, 30))
    tiny_sheet = _make_studio_png(pdir / "cast" / "hero_tiny.png", (256, 256), bg=(252, 252, 252))

    assert (
        client.patch(
            "/api/projects/cs-qa",
            json={
                "cast": {
                    "hero": {
                        "id": "hero",
                        "name": "Hero",
                        "canonical_hair_lock": "red hair",
                        "sheet_paths": [f"cast/{good_sheet.name}"],
                    }
                }
            },
        ).status_code
        == 200
    )

    res_good = client.post("/api/projects/cs-qa/cast/hero/sheet/qa", json={"use_vlm": False})
    assert res_good.status_code == 200
    assert res_good.json()["qa_report"]["passed"] is True
    assert res_good.json()["qa_report"]["studio_bg_cv_ok"] is True

    res_dark = client.post(
        "/api/projects/cs-qa/cast/hero/sheet/qa",
        json={"sheet_path": f"cast/{dark_sheet.name}", "use_vlm": False},
    )
    assert res_dark.status_code == 200
    assert res_dark.json()["qa_report"]["passed"] is False
    assert "non_studio_background_corners" in res_dark.json()["qa_report"]["defects"]

    res_tiny = client.post(
        "/api/projects/cs-qa/cast/hero/sheet/qa",
        json={"sheet_path": f"cast/{tiny_sheet.name}", "use_vlm": False},
    )
    assert res_tiny.status_code == 422

    res_esc = client.post(
        "/api/projects/cs-qa/cast/hero/sheet/qa",
        json={"sheet_path": "../escape.png", "use_vlm": False},
    )
    assert res_esc.status_code == 400


def test_showrunner_partial_chunks_and_phantom_sheet_guard(tmp_path: Path) -> None:
    slot = Slot(slot_id="s1", panel_id="p1_s1")
    patched1, _ = _apply_slot_patch_to_slot(slot, {"chunks": ["Only one chunk"]})
    assert list(patched1.chunks) == ["Only one chunk", "", "", ""]

    patched2, _ = _apply_slot_patch_to_slot(slot, {"chunks": "String prompt chunk"})
    assert list(patched2.chunks) == ["String prompt chunk", "", "", ""]

    # Phantom sheet_paths that don't exist on disk must NOT bypass _ensure_cast_sheets_before_renders
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: dt-img\n"
        "    name: DT\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    from panelpress.models import PlannedAction
    from panelpress.render_service import RenderService

    render_svc = RenderService(
        config_manager=app.state.config_manager,
        project_store=app.state.project_store,
        sse_bus=app.state.sse_bus,
        engine_registry=app.state.engine_registry,
    )

    proj = ProjectState(
        slug="phantom-test",
        default_image_engine_id="dt-img",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        cast={"mira": CastMember(id="mira", name="Mira", canonical_hair_lock="green bob")},
    )
    proj.pages[0].slots["s1"].character_profile_ids = ["mira"]
    proj.pages[0].slots["s1"].chunks = ("Mira in alley", "", "", "rainy street")
    pdir = tmp_path / "projects" / "phantom-test"
    pdir.mkdir(parents=True, exist_ok=True)

    actions = [
        PlannedAction(
            action_id="a1",
            kind="edit_cast",
            summary="Upsert mira",
            tool_name="manage_character_profile",
            tool_args={"action": "upsert", "profile_id": "mira", "sheet_paths": ["cast/phantom.png"]},
        ),
        PlannedAction(
            action_id="a2",
            kind="render_empty_or_draft",
            target_page=1,
            target_slot_id="s1",
            summary="Render s1",
            tool_name="render_and_composite",
            tool_args={"action": "render_slot", "page_number": 1, "slot_id": "s1"},
        ),
    ]
    ordered = _ensure_cast_sheets_before_renders(
        actions,
        working_project=proj,
        project_dir=pdir,
        config_manager=app.state.config_manager,
        render_service=render_svc,
    )
    assert any(
        a.tool_name == "render_and_composite"
        and (a.tool_args or {}).get("action") == "render_cast_sheet"
        and (a.tool_args or {}).get("profile_id") == "mira"
        for a in ordered
    )


def test_kontext_ref_preserves_3view_turnaround_for_canonical_wardrobe_and_crops_real_overrides(
    monkeypatch, tmp_path: Path
) -> None:
    """Wide/medium canonical-outfit shots keep full 3-view turnarounds; close-ups & real swaps crop cleanly."""
    from panelpress.adapters.base import AdapterRenderRequest, EngineProbeResult

    # Build a synthetic 1920x1024 3-view stitched turnaround sheet
    stitched_path = tmp_path / "lyra_turnaround_1920.png"
    sheet = Image.new("RGB", (1920, 1024), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    dr.rectangle([150, 90, 480, 930], fill=(160, 45, 55))
    dr.rectangle([790, 90, 1120, 930], fill=(160, 45, 55))
    dr.rectangle([1430, 90, 1760, 930], fill=(160, 45, 55))
    sheet.save(stitched_path)

    # Also build a legacy 1024x1024 square turnaround sheet
    sq_path = tmp_path / "cat_sheet_1024.png"
    sq = Image.new("RGB", (1024, 1024), (255, 255, 255))
    dr2 = ImageDraw.Draw(sq)
    dr2.rectangle([70, 90, 260, 920], fill=(180, 110, 40))
    dr2.rectangle([420, 90, 610, 920], fill=(180, 110, 40))
    dr2.rectangle([760, 90, 950, 920], fill=(180, 110, 40))
    sq.save(sq_path)

    captured_refs: list[list[Path]] = []

    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda engine, **_kw: EngineProbeResult(
            engine_id=engine.id,
            adapter="draw_things_grpc",
            status="online",
            online=True,
            models=["qwen_image_2.1_turbo_q8p.ckpt"],
            inventory={
                "models": [
                    {"file": "qwen_image_2.1_turbo_q8p.ckpt", "version": "qwen_image"}
                ]
            },
        ),
    )

    def _fake_grpc_gen(**kwargs):
        captured_refs.append(list(kwargs.get("reference_images") or []))
        out_p: Path = kwargs["out_path"]
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (100, 110, 120)).save(out_p)
        return {"ok": True, "path": str(out_p), "model": kwargs.get("model"), "seed": kwargs.get("seed", 1)}

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings_grpc", _fake_grpc_gen)

    eng = EngineConfig(
        id="dt-mac",
        name="DT Mac",
        role="image",
        adapter="draw_things_grpc",
        endpoint="127.0.0.1:7859",
        default_model="qwen_image_2.1_turbo_q8p.ckpt",
    )
    adapter = drawthings_client.DrawThingsGrpcAdapter()

    # 1. Medium shot mentioning canonical "jacket" MUST keep the full 1920x1024 turnaround uncropped
    adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j1",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r1",
            out_path=tmp_path / "panels" / "p1_s1.png",
            width=768,
            height=768,
            chunks=("Captain Lyra", "crimson leather flight jacket", "facing right", "hangar"),
            prompt="Captain Lyra wearing her crimson leather flight jacket facing right in hangar",
            shot_scale="medium_shot",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            reference_images=[stitched_path],
            canonical_wardrobes=["crimson leather flight jacket, dark charcoal flightsuit"],
        ),
    )
    assert captured_refs[-1] == [stitched_path]

    # 2. Close-up shot crops the 1920x1024 turnaround to upper-bust portrait
    adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j2",
            project_slug="demo",
            page_number=1,
            slot_id="s2",
            panel_id="p1_s2",
            render_id="r2",
            out_path=tmp_path / "panels" / "p1_s2.png",
            width=768,
            height=768,
            chunks=("Captain Lyra", "crimson leather flight jacket", "smirking", "hangar"),
            prompt="Captain Lyra wearing her crimson leather flight jacket smirking",
            shot_scale="close_up",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            reference_images=[stitched_path],
            canonical_wardrobes=["crimson leather flight jacket, dark charcoal flightsuit"],
        ),
    )
    assert captured_refs[-1][0] != stitched_path
    assert "_portrait_" in captured_refs[-1][0].name

    # 3. Genuine outfit swap ("dress" not in canonical jacket/flightsuit) crops to head_only
    adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j3",
            project_slug="demo",
            page_number=1,
            slot_id="s3",
            panel_id="p1_s3",
            render_id="r3",
            out_path=tmp_path / "panels" / "p1_s3.png",
            width=768,
            height=768,
            chunks=("Captain Lyra", "emerald gala dress", "dancing", "ballroom"),
            prompt="Captain Lyra in an emerald gala dress dancing in a ballroom",
            shot_scale="medium_shot",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            reference_images=[stitched_path],
            canonical_wardrobes=["crimson leather flight jacket, dark charcoal flightsuit"],
        ),
    )
    assert captured_refs[-1][0] != stitched_path
    assert "_head_" in captured_refs[-1][0].name

    # 4. Legacy 1024x1024 square sheet still crops to single front figure on medium shot
    adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j4",
            project_slug="demo",
            page_number=1,
            slot_id="s4",
            panel_id="p1_s4",
            render_id="r4",
            out_path=tmp_path / "panels" / "p1_s4.png",
            width=768,
            height=768,
            chunks=("Barnaby Cat", "emerald cape", "walking", "tavern"),
            prompt="Barnaby Cat walking in tavern",
            shot_scale="medium_shot",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            reference_images=[sq_path],
            canonical_wardrobes=["emerald cape"],
        ),
    )
    assert captured_refs[-1][0] != sq_path
    assert "_front_" in captured_refs[-1][0].name


def test_render_slot_auto_upgrades_sdxl_default_to_qwen_when_cast_sheets_exist(
    tmp_path: Path,
) -> None:
    """Character slots with cast sheets on Draw Things auto-upgrade from SDXL default to Qwen 2.1."""
    from panelpress.adapters.base import AdapterRenderResult, EngineProbeResult

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: dt-mac\n"
        "    name: Mac Draw Things\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    default_model: nova_anime_xl_f16.ckpt\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    seen_models: list[str | None] = []

    class _FakeDT:
        adapter_type = "draw_things_grpc"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="draw_things_grpc",
                status="online",
                online=True,
                models=["nova_anime_xl_f16.ckpt", "qwen_image_2.1_turbo_q8p.ckpt"],
                inventory={
                    "models": [
                        {"file": "nova_anime_xl_f16.ckpt", "version": "sdxl_base_v0.9"},
                        {"file": "qwen_image_2.1_turbo_q8p.ckpt", "version": "qwen_image"},
                    ]
                },
            )

        def render_panel(
            self, eng: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            seen_models.append(req.model)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (120, 120, 120)).save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=eng.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or "",
            )

    with TestClient(app) as client:
        app.state.engine_registry.register_image_adapter("draw_things_grpc", _FakeDT())
        # Populate cached probe with both SDXL default and installed Qwen 2.1 Turbo
        eng = app.state.config_manager.load().engines[0]
        app.state.engine_registry.probe(eng)

        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "auto-ref-upgrade",
                    "title": "Auto Ref Upgrade",
                    "default_image_engine_id": "dt-mac",
                },
            ).status_code
            == 201
        )
        pdir = tmp_path / "projects" / "auto-ref-upgrade"
        _make_studio_png(pdir / "cast" / "red_sheet.png", (1344, 768))
        assert (
            client.patch(
                "/api/projects/auto-ref-upgrade",
                json={
                    "cast": {
                        "red": {
                            "id": "red",
                            "name": "Red",
                            "canonical_hair_lock": "spunky girl with freckles",
                            "default_wardrobe": "bright red hoodie",
                            "sheet_paths": ["cast/red_sheet.png"],
                        }
                    }
                },
            ).status_code
            == 200
        )
        assert (
            client.patch(
                "/api/projects/auto-ref-upgrade/pages/1",
                json={
                    "slots": {
                        "s1": {
                            "panel_type": "character",
                            "character_profile_ids": ["red"],
                            "chunks": ["Red", "bright red hoodie", "riding scooter", "neon street"],
                        }
                    }
                },
            ).status_code
            == 200
        )

        # 1. Implicit model -> automatically upgrades from nova_anime_xl_f16.ckpt to qwen_image_2.1_turbo_q8p.ckpt
        r_auto = client.post(
            "/api/projects/auto-ref-upgrade/slots/s1/render?page_number=1",
            json={"engine_id": "dt-mac"},
        )
        assert r_auto.status_code == 200, r_auto.text
        assert seen_models[-1] == "qwen_image_2.1_turbo_q8p.ckpt"

        # 2. Explicit model request MUST still be respected verbatim
        r_explicit = client.post(
            "/api/projects/auto-ref-upgrade/slots/s1/render?page_number=1",
            json={"engine_id": "dt-mac", "model": "nova_anime_xl_f16.ckpt"},
        )
        assert r_explicit.status_code == 200, r_explicit.text
        assert seen_models[-1] == "nova_anime_xl_f16.ckpt"


def test_zimage_charsheet_single_row_and_nonhuman_prose_paws() -> None:
    """Z-Image turnaround bans 2x3 grids and barefoot non-human prose views say paws, not shoes."""
    zi_pos, zi_neg = charsheet_kit.craft_charsheet_prompts(
        name="Mochi Cat",
        canonical_hair_lock="chubby ginger tabby cat chef",
        default_wardrobe="white apron",
        family="zimage_charsheet",
        sheet_layout="turnaround",
    )
    assert "single row only" in zi_pos.lower()
    assert "2x3 grid" in zi_neg.lower()

    side_pos, _ = charsheet_kit.craft_charsheet_prompts(
        name="Wolf Inspector",
        canonical_hair_lock="scruffy grey wolf",
        default_wardrobe="hi-vis safety vest",
        family="qwen_image",
        sheet_layout="portrait",
        view_angle="side",
        has_reference=True,
    )
    assert "feet and paws" in side_pos.lower()
    assert "shoes" not in side_pos.lower()


def test_manage_character_profile_rejects_phantom_sheet_paths_and_preserves_real_sheets(
    tmp_path: Path,
) -> None:
    """When project_dir is passed, invented non-existent sheet_paths are ignored instead of causing 404s or wiping real sheets."""
    from panelpress.showrunner import _apply_state_mutation_in_place

    pdir = tmp_path / "proj"
    _make_studio_png(pdir / "cast" / "red_real.png", (512, 768))

    proj = ProjectState(
        slug="phantom-reject",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        cast={
            "red": CastMember(
                id="red",
                name="Red",
                canonical_hair_lock="spunky girl with freckles",
                default_wardrobe="bright red hoodie",
                sheet_paths=["cast/red_real.png"],
            )
        },
    )
    res = _apply_state_mutation_in_place(
        proj,
        "manage_character_profile",
        {
            "action": "upsert",
            "profile_id": "red",
            "sheet_paths": ["cast/red.png"],  # invented phantom path!
        },
        project_dir=pdir,
    )
    assert res["ok"] is True
    assert proj.cast["red"].sheet_paths == ["cast/red_real.png"]
    assert res["diff_preview"]["phantom_sheets_ignored"] == ["cast/red.png"]

    # New cast member with only phantom path gets empty sheet_paths + missing_cast_sheet hint
    res_wolf = _apply_state_mutation_in_place(
        proj,
        "manage_character_profile",
        {
            "action": "upsert",
            "profile_id": "wolf",
            "name": "Wolf",
            "canonical_hair_lock": "scruffy grey wolf",
            "sheet_paths": ["cast/wolf.png"],
        },
        project_dir=pdir,
    )
    assert res_wolf["ok"] is True
    assert proj.cast["wolf"].sheet_paths == []
    assert res_wolf["missing_cast_sheet"] is True
    assert res_wolf["diff_preview"]["phantom_sheets_ignored"] == ["cast/wolf.png"]


def test_cast_sheet_qa_cv_figure_counter_catches_4view_and_2row_and_passes_stitched_turnaround(
    tmp_path: Path,
) -> None:
    """Deterministic CV figure counter catches 4-view & 2-row sheets and infers turnaround on 1920x1024."""
    from panelpress.qa_service import audit_cast_sheet_image

    member_portrait_setting = CastMember(
        id="lyra",
        name="Captain Lyra",
        canonical_hair_lock="auburn braid",
        default_wardrobe="crimson jacket",
        sheet_layout="portrait",  # Stage 1 setting must NOT falsely fail Stage 2 1920x1024 turnaround!
    )

    # 1. Clean 1920x1024 3-view stitched turnaround -> PASS with cv_figure_count=3
    t3 = tmp_path / "lyra_turnaround_ren_1.png"
    im3 = Image.new("RGB", (1920, 1024), (255, 255, 255))
    d3 = ImageDraw.Draw(im3)
    for x0, x1 in ((150, 480), (790, 1120), (1430, 1760)):
        d3.rectangle([x0, 90, x1, 930], fill=(160, 40, 50))
    im3.save(t3)
    rep3 = audit_cast_sheet_image(sheet_path=t3, member=member_portrait_setting, use_vlm=False)
    assert rep3["effective_layout"] == "turnaround"
    assert rep3["cv_figure_count"] == 3
    assert rep3["cv_row_count"] == 1
    assert rep3["layout_ok"] is True
    assert rep3["passed"] is True

    # 2. Broken 1344x768 4-view sheet (like Marcus Raccoon!) -> FAIL with cv_figure_count=4
    t4 = tmp_path / "marcus_sheet_4view.png"
    im4 = Image.new("RGB", (1344, 768), (255, 255, 255))
    d4 = ImageDraw.Draw(im4)
    for x0, x1 in ((40, 260), (360, 580), (700, 920), (1040, 1280)):
        d4.rectangle([x0, 70, x1, 700], fill=(70, 70, 80))
    im4.save(t4)
    rep4 = audit_cast_sheet_image(sheet_path=t4, member=member_portrait_setting, use_vlm=False)
    assert rep4["cv_figure_count"] == 4
    assert rep4["layout_ok"] is False
    assert rep4["passed"] is False
    assert rep4["reroll_recommended"] is True

    # 3. Broken 1024x1024 2-row 6-figure sheet (like Ramen Cat!) -> FAIL with cv_row_count=2
    t6 = tmp_path / "cat_sheet_6fig.png"
    im6 = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d6 = ImageDraw.Draw(im6)
    for y0, y1 in ((60, 420), (560, 940)):
        for x0, x1 in ((60, 260), (410, 610), (760, 960)):
            d6.rectangle([x0, y0, x1, y1], fill=(210, 130, 50))
    im6.save(t6)
    rep6 = audit_cast_sheet_image(sheet_path=t6, member=member_portrait_setting, use_vlm=False)
    assert rep6["cv_row_count"] == 2
    assert rep6["cv_figure_count"] == 6
    assert rep6["layout_ok"] is False
    assert rep6["passed"] is False


def test_showrunner_normalizes_5_chunks_and_prepends_render_before_empty_composite(
    tmp_path: Path,
) -> None:
    """Showrunner merges 5+ chunks instead of failing, and never composites an unrendered page when user asked to render."""
    from panelpress.models import PlannedAction
    from panelpress.showrunner import (
        _apply_state_mutation_in_place,
        _ensure_renders_before_composite,
    )

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: tiiny-npu\n"
        "    name: Tiiny NPU\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:8080\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    proj = ProjectState(
        slug="render-before-comp",
        default_image_engine_id="tiiny-npu",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
    )

    # 1. 5-element chunks normalize cleanly into 4 elements
    res = _apply_state_mutation_in_place(
        proj,
        "update_panel_slot",
        {
            "page_number": 1,
            "slot_id": "s1",
            "chunks": ["Cinderella", "blue gown", "tapping phone", "midnight hall", "warm lamp"],
        },
    )
    assert res["ok"] is True
    assert len(proj.pages[0].slots["s1"].chunks) == 4
    assert "warm lamp" in proj.pages[0].slots["s1"].chunks[3]

    # 2. composite_page on unrendered scripted page auto-prepends render_slot(slot_id='all') when user asked to render
    actions = [
        PlannedAction(
            action_id="c1",
            kind="edit_layout",
            target_page=1,
            summary="Composite B5 page 1",
            tool_name="render_and_composite",
            tool_args={"action": "composite_page", "page_number": 1},
        )
    ]
    out = _ensure_renders_before_composite(
        actions,
        user_text="go ahead and render page 1 and put the page together!",
        working_project=proj,
        config_manager=app.state.config_manager,
    )
    assert len(out) == 2
    assert out[0].tool_name == "render_and_composite"
    assert (out[0].tool_args or {}).get("action") == "render_slot"
    assert (out[0].tool_args or {}).get("slot_id") == "all"
    assert (out[1].tool_args or {}).get("action") == "composite_page"

    # 3. If user said "don't render yet", do NOT auto-prepend render_slot
    out_no = _ensure_renders_before_composite(
        actions,
        user_text="dont render panels yet, just composite layout",
        working_project=proj,
        config_manager=app.state.config_manager,
    )
    assert len(out_no) == 1


def test_tiiny_qwen_reference_timeout_falls_back_to_zimage_and_uses_character_mode(
    monkeypatch, tmp_path: Path
) -> None:
    """When Qwen-Image times out on implicit Tiiny render, TiinyAdapter falls back to Z-Image-Turbo in character mode."""
    import contextlib

    from panelpress.adapters.base import AdapterRenderRequest

    ref_img = _make_studio_png(tmp_path / "cinderella_sheet.png", (832, 1216))
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **_kw: {
            "up": True,
            "url": "http://127.0.0.1:8080",
            "image_models": [tiiny.TIINY_QWEN_IMAGE_MODEL, tiiny.TIINY_ZIMAGE_MODEL],
            "qwen_image_available": True,
            "zimage_available": True,
            "charsheet_available": True,
        },
    )

    @contextlib.contextmanager
    def _noop_art(*_a, **_kw):
        yield {}

    monkeypatch.setattr(tiiny, "tiiny_art_mode", _noop_art)

    def _fake_gen(**kwargs):
        calls.append({"model_id": kwargs["model_id"], "prompt": kwargs["prompt"], "timeout": kwargs.get("timeout")})
        if kwargs["model_id"] == tiiny.TIINY_QWEN_IMAGE_MODEL:
            raise RuntimeError("Tiiny image connection error: The read operation timed out")
        out_p: Path = kwargs["out_path"]
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (180, 200, 220)).save(out_p)
        return {"ok": True, "render_size": [kwargs["width"], kwargs["height"]], "reference_count": 0}

    monkeypatch.setattr(tiiny, "generate_tiiny_image", _fake_gen)

    eng = EngineConfig(
        id="tiiny-npu",
        name="Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:8080",
        default_model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
    )
    res = tiiny.TiinyAdapter().render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j_fb",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r_fb",
            out_path=tmp_path / "p1_s1.png",
            width=768,
            height=768,
            chunks=("Cinderella", "blue gown", "tapping smartphone", "midnight hall"),
            panel_type="character",
            model=None,
            model_explicit=False,
            reference_images=[ref_img],
        ),
    )
    assert len(calls) == 2
    assert calls[0]["model_id"] == tiiny.TIINY_QWEN_IMAGE_MODEL
    assert calls[0]["timeout"] == 420.0
    assert calls[1]["model_id"] == tiiny.TIINY_ZIMAGE_MODEL
    assert "comic panel illustration" in str(calls[1]["prompt"]).lower()
    assert "background art" not in str(calls[1]["prompt"]).lower()
    assert res.model == tiiny.TIINY_ZIMAGE_MODEL


def test_zimage_charsheet_turnaround_stays_1024x1024_and_tiiny_crops_5view_ref_sheets(
    monkeypatch, tmp_path: Path
) -> None:
    """Z-Image charsheet stays 1024x1024 even on turnaround layout; Tiiny crops defective 5-view sheets before Qwen."""
    import contextlib

    from panelpress.adapters.base import AdapterRenderRequest

    # 1. Z-Image-Turbo-CharacterDesignSheet turnaround preview stays 1024x1024 (prevents 4-5 clone stretching)
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: tiiny-npu\n"
        "    name: Tiiny NPU\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:8080\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/projects",
                json={"slug": "zimg-dim", "title": "ZImg Dim", "default_image_engine_id": "tiiny-npu"},
            ).status_code
            == 201
        )
        assert (
            client.patch(
                "/api/projects/zimg-dim",
                json={
                    "cast": {
                        "deck": {
                            "id": "deck",
                            "name": "Detective Deck",
                            "canonical_hair_lock": "tired detective with scruffy beard",
                            "default_wardrobe": "dark trenchcoat",
                            "sheet_layout": "turnaround",
                        }
                    }
                },
            ).status_code
            == 200
        )
        prev = client.post(
            "/api/projects/zimg-dim/cast/deck/sheet/preview",
            json={
                "engine_id": "tiiny-npu",
                "model": tiiny.TIINY_CHARSHEET_MODEL,
                "sheet_layout": "turnaround",
            },
        )
        assert prev.status_code == 200, prev.text
        assert prev.json()["width"] == 1024
        assert prev.json()["height"] == 1024

    # 2. Defective 5-view 1344x768 sheet passed to Tiiny Qwen-Image gets cropped to single front subject
    bad5 = tmp_path / "deck_sheet_5view.png"
    im5 = Image.new("RGB", (1344, 768), (255, 255, 255))
    d5 = ImageDraw.Draw(im5)
    for x0 in (40, 300, 560, 820, 1080):
        d5.rectangle([x0, 70, x0 + 180, 700], fill=(40, 45, 65))
    im5.save(bad5)

    seen_refs: list[list[Path]] = []
    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **_kw: {
            "up": True,
            "url": "http://127.0.0.1:8080",
            "image_models": [tiiny.TIINY_QWEN_IMAGE_MODEL, tiiny.TIINY_ZIMAGE_MODEL],
            "qwen_image_available": True,
            "zimage_available": True,
        },
    )

    @contextlib.contextmanager
    def _noop_art(*_a, **_kw):
        yield {}

    monkeypatch.setattr(tiiny, "tiiny_art_mode", _noop_art)

    def _fake_gen(**kwargs):
        seen_refs.append([Path(p) for p in (kwargs.get("reference_image_paths") or [])])
        out_p: Path = kwargs["out_path"]
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (100, 100, 100)).save(out_p)
        return {"ok": True, "render_size": [kwargs["width"], kwargs["height"]], "reference_count": 1}

    monkeypatch.setattr(tiiny, "generate_tiiny_image", _fake_gen)

    eng = EngineConfig(
        id="tiiny-npu",
        name="Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:8080",
    )
    tiiny.TiinyAdapter().render_panel(
        eng,
        AdapterRenderRequest(
            job_id="j5",
            project_slug="zimg-dim",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r5",
            out_path=tmp_path / "panels" / "p1_s1.png",
            width=768,
            height=768,
            chunks=("Detective Deck", "dark trenchcoat", "standing alone in rain", "neon alley"),
            panel_type="character",
            reference_images=[bad5],
        ),
    )
    assert len(seen_refs) == 1
    assert seen_refs[0][0] != bad5
    assert "_front_" in seen_refs[0][0].name


def test_showrunner_catches_hallucinated_rendered_and_composited_claims() -> None:
    """Zero-tool replies claiming panels were 'rendered and composited' trigger the hallucination nudge."""
    from panelpress.showrunner import _reply_claims_unexecuted_mutation

    assert _reply_claims_unexecuted_mutation(
        "All 4 panels rendered and composited into a finished page."
    ) is True
    assert _reply_claims_unexecuted_mutation(
        "Page 1 is fully rendered and composed!"
    ) is True
    assert _reply_claims_unexecuted_mutation(
        "I've rendered the cast sheet and composited the page."
    ) is True
    assert _reply_claims_unexecuted_mutation(
        "Here are two funny angles we could try before we render anything!"
    ) is False


def test_showrunner_system_prompt_exposes_default_image_engine_and_paused_plan_banner(
    tmp_path: Path,
) -> None:
    """System prompt includes default_image_engine and paused protected-node plans prepend a clear banner."""
    import json

    from panelpress.adapters.base import EngineProbeResult
    from panelpress.showrunner import _build_system_prompt

    proj = ProjectState(
        slug="coffee-eng",
        title="Starship Coffee",
        default_image_engine_id="tiiny-npu",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
    )
    prompt_txt = _build_system_prompt(proj, autonomy=5, active_page=1, active_slot="s1")
    assert "default_image_engine=tiiny-npu" in prompt_txt

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: mac-dt\n"
        "    name: Mac DT\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    enabled: true\n"
        "    guard_policy:\n"
        "      require_human_approval: true\n"
        "  - id: w1\n"
        "    name: Fake Writer\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: fake-writer\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )

    class _FakeW:
        adapter_type = "lm_studio"

        def __init__(self) -> None:
            self.calls = 0

        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id, adapter="lm_studio", status="online", online=True, models=["fake-writer"]
            )

        def chat(self, eng, messages, **kwargs):
            del eng, messages, kwargs
            self.calls += 1
            if self.calls == 1:
                return {
                    "model": "fake-writer",
                    "content": "",
                    "raw_content": "",
                    "mode": "lm_studio",
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "render_and_composite",
                                "arguments": json.dumps(
                                    {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "mac-dt"}
                                ),
                            },
                        }
                    ],
                }
            return {
                "model": "fake-writer",
                "content": "Done! Page 1 is fully rendered!",
                "raw_content": "Done! Page 1 is fully rendered!",
                "mode": "lm_studio",
                "tool_calls": [],
            }

    with TestClient(app) as client:
        app.state.engine_registry.register_writer_adapter("lm_studio", _FakeW())
        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "coffee-banner",
                    "title": "Coffee Banner",
                    "default_image_engine_id": "mac-dt",
                    "default_writer_engine_id": "w1",
                    "autonomy_level": 5,
                },
            ).status_code
            == 201
        )
        assert (
            client.patch(
                "/api/projects/coffee-banner/pages/1",
                json={"slots": {"s1": {"chunks": ["Captain", "gold shirt", "yelling", "bridge"]}}},
            ).status_code
            == 200
        )
        res = client.post(
            "/api/projects/coffee-banner/showrunner/turn",
            json={"prompt": "render s1", "engine_id": "w1", "autonomy_level": 5},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["plan"]["status"] == "proposed"
        assert body["content"].startswith("⏸️ Plan staged & paused awaiting human approval")


def test_kontext_crop_splits_2row_grid_to_single_top_left_figure_and_shared_helper_parity(
    monkeypatch, tmp_path: Path
) -> None:
    """
    2-row sheets (e.g. 2x3 chubby-character grids) must crop to Row-1 Col-1 ONLY (not a 1024px tall
    2-figure strip), Draw Things must crop defective 5-view landscape sheets, and Tiiny must apply
    head_only cropping on real wardrobe swaps via the shared prepare_kontext_reference_images helper.
    """
    import contextlib

    from panelpress.adapters.base import EngineProbeResult

    # 1. 2-row x 3-col 1024x1024 grid crops to single top-left figure (height < 520, not 1024!)
    p_2x3 = tmp_path / "barnaby_sheet_2x3.png"
    im = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for ry in (60, 560):
        for rx in (70, 400, 730):
            d.rectangle([rx, ry, rx + 210, ry + 380], fill=(220, 140, 150))
    im.save(p_2x3)

    front_crop = drawthings_grpc.extract_single_subject_ref_for_kontext(
        p_2x3, tmp_path / "cache_2x3", portrait_only=False, head_only=False
    )
    assert front_crop != p_2x3
    with Image.open(front_crop) as fim:
        assert fim.width < 360
        assert fim.height < 520  # Must isolate Row 1 only, never 1024px tall!

    bust_crop = drawthings_grpc.extract_single_subject_ref_for_kontext(
        p_2x3, tmp_path / "cache_2x3", portrait_only=True, head_only=False
    )
    with Image.open(bust_crop) as bim:
        assert bim.height < 220  # 30% of Row-1 figure height, not 30% of 2 stacked rows

    # 2. 2-row x 1-col stacked sheet also crops cleanly to Row 1
    p_2x1 = tmp_path / "stacked_sheet_2x1.png"
    im2 = Image.new("RGB", (768, 1024), (255, 255, 255))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([220, 60, 540, 430], fill=(60, 90, 160))
    d2.rectangle([220, 570, 540, 950], fill=(60, 90, 160))
    im2.save(p_2x1)
    row1_crop = drawthings_grpc.extract_single_subject_ref_for_kontext(
        p_2x1, tmp_path / "cache_2x1", portrait_only=False, head_only=False
    )
    assert row1_crop != p_2x1
    with Image.open(row1_crop) as r1im:
        assert r1im.height < 520

    # 3. Draw Things MUST crop defective 5-view 1344x768 landscape sheets (no blind landscape bypass)
    bad5 = tmp_path / "deck_sheet_5view.png"
    im5 = Image.new("RGB", (1344, 768), (255, 255, 255))
    d5 = ImageDraw.Draw(im5)
    for x0 in (40, 300, 560, 820, 1080):
        d5.rectangle([x0, 70, x0 + 180, 700], fill=(40, 45, 65))
    im5.save(bad5)

    dt_refs: list[list[Path]] = []
    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda engine, **_kw: EngineProbeResult(
            engine_id=engine.id,
            adapter="draw_things_grpc",
            status="online",
            online=True,
            models=["qwen_image_2.1_turbo_q8p.ckpt"],
            inventory={"models": [{"file": "qwen_image_2.1_turbo_q8p.ckpt", "version": "qwen_image"}]},
        ),
    )

    def _fake_dt_gen(**kwargs):
        dt_refs.append(list(kwargs.get("reference_images") or []))
        out_p: Path = kwargs["out_path"]
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (100, 110, 120)).save(out_p)
        return {"ok": True, "path": str(out_p), "model": kwargs.get("model"), "seed": kwargs.get("seed", 1)}

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings_grpc", _fake_dt_gen)
    dt_eng = EngineConfig(
        id="dt-mac",
        name="DT Mac",
        role="image",
        adapter="draw_things_grpc",
        endpoint="127.0.0.1:7859",
        default_model="qwen_image_2.1_turbo_q8p.ckpt",
    )
    drawthings_client.DrawThingsGrpcAdapter().render_panel(
        dt_eng,
        AdapterRenderRequest(
            job_id="jdt5",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="rdt5",
            out_path=tmp_path / "panels" / "dt_p1_s1.png",
            width=768,
            height=768,
            chunks=("Detective Deck", "dark trenchcoat", "standing in rain", "neon alley"),
            prompt="Detective Deck in dark trenchcoat standing in rain",
            shot_scale="medium_shot",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            reference_images=[bad5],
            canonical_wardrobes=["dark trenchcoat"],
        ),
    )
    assert dt_refs[-1][0] != bad5
    assert "_front_" in dt_refs[-1][0].name

    # 4. Tiiny Qwen-Image MUST apply head_only cropping on real wardrobe swaps (parity with Draw Things)
    clean3 = tmp_path / "lyra_turnaround_1920.png"
    im3 = Image.new("RGB", (1920, 1024), (255, 255, 255))
    d3 = ImageDraw.Draw(im3)
    d3.rectangle([150, 90, 480, 930], fill=(160, 45, 55))
    d3.rectangle([790, 90, 1120, 930], fill=(160, 45, 55))
    d3.rectangle([1430, 90, 1760, 930], fill=(160, 45, 55))
    im3.save(clean3)

    tiiny_refs: list[list[Path]] = []
    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **_kw: {
            "up": True,
            "url": "http://127.0.0.1:8080",
            "image_models": [tiiny.TIINY_QWEN_IMAGE_MODEL, tiiny.TIINY_ZIMAGE_MODEL],
            "qwen_image_available": True,
            "zimage_available": True,
        },
    )

    @contextlib.contextmanager
    def _noop_art(*_a, **_kw):
        yield {}

    monkeypatch.setattr(tiiny, "tiiny_art_mode", _noop_art)

    def _fake_tiiny_gen(**kwargs):
        tiiny_refs.append([Path(p) for p in (kwargs.get("reference_image_paths") or [])])
        out_p: Path = kwargs["out_path"]
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (100, 100, 100)).save(out_p)
        return {"ok": True, "render_size": [kwargs["width"], kwargs["height"]], "reference_count": 1}

    monkeypatch.setattr(tiiny, "generate_tiiny_image", _fake_tiiny_gen)
    tiiny_eng = EngineConfig(
        id="tiiny-npu",
        name="Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:8080",
    )
    tiiny.TiinyAdapter().render_panel(
        tiiny_eng,
        AdapterRenderRequest(
            job_id="jt_swap",
            project_slug="demo",
            page_number=1,
            slot_id="s2",
            panel_id="p1_s2",
            render_id="rt_swap",
            out_path=tmp_path / "panels" / "t_p1_s2.png",
            width=768,
            height=768,
            chunks=("Captain Lyra", "emerald gala dress", "dancing", "ballroom"),
            prompt="Captain Lyra wearing an emerald gala dress dancing in a ballroom",
            shot_scale="medium_shot",
            reference_images=[clean3],
            canonical_wardrobes=["crimson leather flight jacket, dark charcoal flightsuit"],
        ),
    )
    assert tiiny_refs[-1][0] != clean3
    assert "_head_" in tiiny_refs[-1][0].name


def test_cast_sheet_qa_portrait_geometry_overrides_stale_turnaround_layout(tmp_path: Path) -> None:
    """An 832x1216 1-view Hero Portrait passes QA even when stale member.sheet_layout='turnaround'."""
    from panelpress.qa_service import _infer_cast_sheet_layout, audit_cast_sheet_image

    portrait = _make_studio_png(tmp_path / "cinderella_sheet_ren_1.png", (832, 1216))
    assert _infer_cast_sheet_layout(portrait, 832, 1216, expected_layout="turnaround") == "portrait"
    member = CastMember(
        id="cinderella",
        name="Cinderella",
        canonical_hair_lock="golden blonde messy bun",
        default_wardrobe="sparkly blue gown",
        sheet_layout="turnaround",
    )
    rep = audit_cast_sheet_image(
        sheet_path=portrait,
        member=member,
        use_vlm=False,
        expected_layout="turnaround",
    )
    assert rep["effective_layout"] == "portrait"
    assert rep["layout_ok"] is True
    assert rep["passed"] is True


def test_drawthings_auto_reference_upgrade_works_on_cold_probe_cache_and_qa_reroll(
    tmp_path: Path,
) -> None:
    """Both cold-cache render_slot and run_slot_qa auto-reroll upgrade SDXL default to Qwen before prompt compilation."""
    from panelpress.adapters.base import AdapterRenderResult, EngineProbeResult
    from panelpress.models import SlotQaRequest
    from panelpress.qa_service import run_slot_qa

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: dt-mac\n"
        "    name: Mac Draw Things\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    default_model: nova_anime_xl_f16.ckpt\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    seen_calls: list[tuple[str | None, bool, str]] = []

    class _FakeDT:
        adapter_type = "draw_things_grpc"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="draw_things_grpc",
                status="online",
                online=True,
                models=["nova_anime_xl_f16.ckpt", "qwen_image_2.1_turbo_q8p.ckpt"],
                inventory={
                    "models": [
                        {"file": "nova_anime_xl_f16.ckpt", "version": "sdxl_base_v0.9"},
                        {"file": "qwen_image_2.1_turbo_q8p.ckpt", "version": "qwen_image"},
                    ]
                },
            )

        def render_panel(
            self, eng: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            seen_calls.append((req.model, req.model_explicit, req.prompt))
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            # First render blank/flat to force auto-reroll; second render textured
            if len(seen_calls) == 1:
                Image.new("RGB", (req.width, req.height), (128, 128, 128)).save(req.out_path)
            else:
                im = Image.new("RGB", (req.width, req.height), (40, 55, 85))
                dr = ImageDraw.Draw(im)
                dr.rectangle([120, 80, 560, 620], fill=(210, 80, 90))
                im.save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=eng.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or "",
            )

    with TestClient(app) as client:
        app.state.engine_registry.register_image_adapter("draw_things_grpc", _FakeDT())
        # Deliberately do NOT warm cached_probe(eng) before render_slot!
        assert (
            client.post(
                "/api/projects",
                json={"slug": "cold-qwen", "title": "Cold Qwen", "default_image_engine_id": "dt-mac"},
            ).status_code
            == 201
        )
        pdir = tmp_path / "projects" / "cold-qwen"
        _make_studio_png(pdir / "cast" / "red_sheet.png", (1344, 768))
        assert (
            client.patch(
                "/api/projects/cold-qwen",
                json={
                    "cast": {
                        "red": {
                            "id": "red",
                            "name": "Red",
                            "canonical_hair_lock": "spunky girl with freckles",
                            "default_wardrobe": "bright red hoodie",
                            "sheet_paths": ["cast/red_sheet.png"],
                        }
                    }
                },
            ).status_code
            == 200
        )
        assert (
            client.patch(
                "/api/projects/cold-qwen/pages/1",
                json={
                    "slots": {
                        "s1": {
                            "panel_type": "character",
                            "character_profile_ids": ["red"],
                            "chunks": ["Red", "bright red hoodie", "riding scooter", "neon street"],
                        }
                    }
                },
            ).status_code
            == 200
        )
        # Cold-cache render_slot upgrades to Qwen BEFORE prompt compilation
        r1 = client.post("/api/projects/cold-qwen/slots/s1/render?page_number=1", json={"engine_id": "dt-mac"})
        assert r1.status_code == 200, r1.text
        assert seen_calls[0][0] == "qwen_image_2.1_turbo_q8p.ckpt"
        assert seen_calls[0][1] is False

        # Auto-reroll via run_slot_qa ALSO upgrades to Qwen BEFORE prompt compilation
        qa_res = run_slot_qa(
            project_store=app.state.project_store,
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            render_service=app.state.render_service,
            slug="cold-qwen",
            slot_id_or_panel_id="s1",
            req=SlotQaRequest(page_number=1, use_vlm=False, auto_reroll=True, max_rerolls=2),
        )
        assert qa_res["rerolled"] is True
        assert len(seen_calls) == 2
        assert seen_calls[1][0] == "qwen_image_2.1_turbo_q8p.ckpt"
        assert seen_calls[1][1] is False


def test_paused_plan_banner_not_bypassed_by_story_word_approval(tmp_path: Path) -> None:
    """Mentioning story words like 'HOA approval' must NOT suppress the paused-plan banner."""
    import json

    from panelpress.adapters.base import EngineProbeResult

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: mac-dt\n"
        "    name: Mac DT\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    enabled: true\n"
        "    guard_policy:\n"
        "      require_human_approval: true\n"
        "  - id: w1\n"
        "    name: Fake Writer\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: fake-writer\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )

    class _FakeW:
        adapter_type = "lm_studio"

        def __init__(self) -> None:
            self.calls = 0

        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id, adapter="lm_studio", status="online", online=True, models=["fake-writer"]
            )

        def chat(self, eng, messages, **kwargs):
            del eng, messages, kwargs
            self.calls += 1
            if self.calls == 1:
                return {
                    "model": "fake-writer",
                    "content": "",
                    "raw_content": "",
                    "mode": "lm_studio",
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "render_and_composite",
                                "arguments": json.dumps(
                                    {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "mac-dt"}
                                ),
                            },
                        }
                    ],
                }
            return {
                "model": "fake-writer",
                "content": "Done! The HOA approval comic is fully rendered!",
                "raw_content": "Done! The HOA approval comic is fully rendered!",
                "mode": "lm_studio",
                "tool_calls": [],
            }

    with TestClient(app) as client:
        app.state.engine_registry.register_writer_adapter("lm_studio", _FakeW())
        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "hoa-banner",
                    "title": "HOA Banner",
                    "default_image_engine_id": "mac-dt",
                    "default_writer_engine_id": "w1",
                    "autonomy_level": 5,
                },
            ).status_code
            == 201
        )
        assert (
            client.patch(
                "/api/projects/hoa-banner/pages/1",
                json={"slots": {"s1": {"chunks": ["Wolf", "polo shirt", "fining pig", "cottage"]}}},
            ).status_code
            == 200
        )
        res = client.post(
            "/api/projects/hoa-banner/showrunner/turn",
            json={"prompt": "render s1", "engine_id": "w1", "autonomy_level": 5},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["plan"]["status"] == "proposed"
        assert body["content"].startswith("⏸️ Plan staged & paused awaiting human approval")


def test_compositor_strips_markdown_emphasis_in_balloons_without_breaking_censors() -> None:
    """Speech balloons strip markdown *italic* / **bold** / _emphasis_ without mangling f*** or snake_case."""
    from panelpress.compositor.lettering import sanitize_comic_text

    assert sanitize_comic_text("*BEEP.* **PROTOCOL 7-B** _engaged_!") == "BEEP. PROTOCOL 7-B engaged!"
    assert sanitize_comic_text("What the f*** is protocol_7b? 2 * 3 = 6") == "What the f*** is protocol_7b? 2 * 3 = 6"


def test_non_human_subject_handles_raccoons_rabbits_and_human_surnames() -> None:
    """Raccoons/rabbits/creatures are detected as non-human while human surnames like Rabbit/Fox stay human."""
    assert charsheet_kit.is_non_human_subject("Marcus Raccoon", "grumpy raccoon in a flat cap") is True
    assert charsheet_kit.is_non_human_subject("Mr. Bunny", "white rabbit with pocket watch") is True
    assert charsheet_kit.is_non_human_subject("Sir Barnaby Puss", "ginger tabby cat swordsman") is True
    assert charsheet_kit.is_non_human_subject("BEEP-9", "boxy brass retro robot with one blue eye") is True
    assert charsheet_kit.is_non_human_subject("Jessica Rabbit", "long wavy red hair, green eyes") is False
    assert charsheet_kit.is_non_human_subject("Peter Fox", "short brown hair, hazel eyes, leather jacket") is False


def test_prefers_portrait_charsheet_auto_selects_portrait_for_compact_non_humans(
    tmp_path: Path,
) -> None:
    """Compact/short non-humans auto-select 1-view portrait on zimage_charsheet to avoid 2x3 grid collapse."""
    assert charsheet_kit.prefers_portrait_charsheet("Barnaby Pig", "plump pink piglet in overalls") is True
    assert charsheet_kit.prefers_portrait_charsheet("BEEP-9", "stubby yellow brass droid with blue eye") is True
    assert charsheet_kit.prefers_portrait_charsheet(
        "CRUMB-4",
        "",
        default_wardrobe="stubby rusty-orange spherical astromech droid on rubber treads",
    ) is True
    assert charsheet_kit.prefers_portrait_charsheet("Whiskers", "ginger tabby cat with scarf") is True
    # Tall bipedal non-humans and humans keep turnaround default
    assert charsheet_kit.prefers_portrait_charsheet("Marcus Wolf", "tall lean grey wolf in HOA polo") is False
    assert charsheet_kit.prefers_portrait_charsheet("Papa Bear", "tall brown grizzly bear") is False
    assert charsheet_kit.prefers_portrait_charsheet("Cinderella", "blonde woman in blue gown") is False

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: npu-box\n"
        "    name: Local NPU\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:8080\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )

    class _FakeTiinyPreview:
        adapter_type = "tiiny_ai"

        def resolve_charsheet_model(self, _eng: EngineConfig) -> str:
            return tiiny.TIINY_CHARSHEET_MODEL

    app.state.engine_registry.register_image_adapter("tiiny_ai", _FakeTiinyPreview())
    with TestClient(app) as client:
        assert client.post(
            "/api/projects",
            json={"slug": "pig-portrait", "title": "Pig Portrait", "default_image_engine_id": "npu-box"},
        ).status_code == 201
        assert client.patch(
            "/api/projects/pig-portrait",
            json={
                "cast": {
                    "barnaby_pig": {
                        "id": "barnaby_pig",
                        "name": "Barnaby Pig",
                        "canonical_hair_lock": "plump cheerful pink piglet",
                        "default_wardrobe": "blue overalls, yellow hard hat",
                    },
                    "marcus_wolf": {
                        "id": "marcus_wolf",
                        "name": "Marcus Wolf",
                        "canonical_hair_lock": "tall lean grey wolf",
                        "default_wardrobe": "navy HOA polo shirt",
                    },
                }
            },
        ).status_code == 200

        pig_prev = client.post(
            "/api/projects/pig-portrait/cast/barnaby_pig/sheet/preview",
            json={"engine_id": "npu-box"},
        )
        assert pig_prev.status_code == 200, pig_prev.text
        pb = pig_prev.json()
        assert pb["sheet_layout"] == "portrait"
        assert pb["width"] == 832 and pb["height"] == 1216
        assert pb["model"] == tiiny.TIINY_ZIMAGE_MODEL
        assert any("2x3" in w.lower() for w in pb["warnings"])

        wolf_prev = client.post(
            "/api/projects/pig-portrait/cast/marcus_wolf/sheet/preview",
            json={"engine_id": "npu-box"},
        )
        assert wolf_prev.status_code == 200
        wb = wolf_prev.json()
        assert wb["model"] == tiiny.TIINY_CHARSHEET_MODEL
        assert wb["width"] == 1024 and wb["height"] == 1024


def test_render_cast_sheet_auto_qa_self_heals_broken_2x3_grid_and_persists_report(
    tmp_path: Path,
) -> None:
    """When render_cast_sheet emits a 2x3 6-figure grid, auto-QA catches it, falls back to portrait, replaces active sheet, and persists latest_sheet_qa."""
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: npu-box\n"
        "    name: Local NPU\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:8080\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    seen_reqs: list[AdapterRenderRequest] = []

    class _FakeSelfHealTiiny:
        adapter_type = "tiiny_ai"

        def resolve_charsheet_model(self, _eng: EngineConfig) -> str:
            return tiiny.TIINY_CHARSHEET_MODEL

        def render_panel(self, eng: EngineConfig, req: AdapterRenderRequest, emit_event=None):
            del emit_event
            seen_reqs.append(req)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            im = Image.new("RGB", (req.width, req.height), (252, 252, 252))
            draw = ImageDraw.Draw(im)
            if len(seen_reqs) == 1:
                # Broken 2x3 6-figure grid on studio white
                for row_y0, row_y1 in ((40, 440), (580, 980)):
                    for col_x0, col_x1 in ((60, 260), (400, 600), (740, 940)):
                        draw.rectangle([col_x0, row_y0, col_x1, row_y1], fill=(55, 95, 160))
            else:
                # Clean 1-view Hero Portrait
                cx = req.width // 2
                draw.rectangle([cx - 120, 120, cx + 120, req.height - 120], fill=(60, 110, 170))
            im.save(req.out_path, format="PNG")
            from panelpress.adapters.base import AdapterRenderResult

            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=eng.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model,
            )

    app.state.engine_registry.register_image_adapter("tiiny_ai", _FakeSelfHealTiiny())
    with TestClient(app) as client:
        assert client.post(
            "/api/projects",
            json={"slug": "heal-sheet", "title": "Heal Sheet", "default_image_engine_id": "npu-box"},
        ).status_code == 201
        assert client.patch(
            "/api/projects/heal-sheet",
            json={
                "cast": {
                    "deck": {
                        "id": "deck",
                        "name": "Detective Deck",
                        "canonical_hair_lock": "tall weathered detective with dark trenchcoat",
                        "default_wardrobe": "charcoal trenchcoat",
                    }
                }
            },
        ).status_code == 200

        res = client.post(
            "/api/projects/heal-sheet/cast/deck/sheet",
            json={"generate": True, "engine_id": "npu-box", "use_vlm_qa": False},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert len(seen_reqs) == 2
        # Attempt 1 was 1024x1024 charsheet; Attempt 2 auto-healed to 832x1216 portrait on Z-Image-Turbo
        assert seen_reqs[0].width == 1024 and seen_reqs[0].height == 1024
        assert seen_reqs[1].width == 832 and seen_reqs[1].height == 1216
        assert seen_reqs[1].model == tiiny.TIINY_ZIMAGE_MODEL
        assert body["auto_healed"] is True
        assert body["heal_action"] and "fallback_portrait" in body["heal_action"]
        assert body["qa_report"]["passed"] is True
        assert body["qa_report"]["auto_healed"] is True
        assert body["sheet_layout"] == "portrait"
        # Broken initial file was removed and only clean healed sheet is active
        assert len(body["cast_member"]["sheet_paths"]) == 1
        assert body["cast_member"]["latest_sheet_qa"]["passed"] is True
        assert body["cast_member"]["latest_sheet_qa"]["auto_healed"] is True

        # Persists on reload & clears when active sheet is deleted
        proj_reload = client.get("/api/projects/heal-sheet").json()["project"]
        assert proj_reload["cast"]["deck"]["latest_sheet_qa"]["auto_healed"] is True
        del_r = client.delete(
            f"/api/projects/heal-sheet/cast/deck/sheet?image_path={body['sheet_path']}"
        )
        assert del_r.status_code == 200
        assert del_r.json()["cast_member"]["latest_sheet_qa"] is None


def test_balloon_placement_stays_near_speaker_head_and_separates_two_speakers() -> None:
    """Speech balloons stay near the speaker's head (never knees/far corner) and assign distinct tails in 2-speaker panels."""
    from panelpress.compositor.koma import compute_fit_crop_window, remap_panel_faces_for_crop
    from panelpress.compositor.lettering import render_panel_lettering
    from panelpress.models import Balloon

    # 1. Full-body character with head near top (reproduces Wolf HOA p1_s2)
    wolf_canvas = Image.new("RGB", (660, 920), (80, 145, 220))
    # Dark pants in lower half (low visual edge energy that previously lured balloons to bottom_center!)
    d_w = ImageDraw.Draw(wolf_canvas)
    d_w.rectangle([160, 500, 500, 910], fill=(22, 28, 44))
    wolf_slot = {
        "bbox": [0, 0, 660, 920],
        "polygon": [[0, 0], [660, 0], [660, 920], [0, 920]],
    }
    wolf_res = render_panel_lettering(
        wolf_canvas,
        wolf_slot,
        {
            "panel_type": "character",
            "shot_scale": "medium_shot",
            "face_bbox": [0.39, 0.02, 0.63, 0.33],
            "dialogue": [
                {
                    "speaker": "Marcus",
                    "text": "HOA inspection. Step aside. This property is under my scrutiny.",
                    "position": "top",
                }
            ],
        },
    )
    wb = wolf_res["resolved_balloons"][0]["local_bbox"]
    assert wb[3] < 920 * 0.55, f"Wolf balloon dropped too low (knees bug): {wb}"

    # 2. Wide panel with centered-right face (reproduces Cinderella p1_s1)
    cind_canvas = Image.new("RGB", (1200, 640), (45, 52, 72))
    cind_slot = {
        "bbox": [0, 0, 1200, 640],
        "polygon": [[0, 0], [1200, 0], [1200, 640], [0, 640]],
    }
    cind_res = render_panel_lettering(
        cind_canvas,
        cind_slot,
        {
            "panel_type": "character",
            "shot_scale": "medium_shot",
            "face_bbox": [0.40, 0.05, 0.72, 0.42],
            "dialogue": [
                {"speaker": "Cinderella", "text": "Pick up, pick up, pick up...", "position": "top"}
            ],
        },
    )
    cb = cind_res["resolved_balloons"][0]["local_bbox"]
    assert cb[3] < 640 * 0.60, f"Cinderella balloon dropped to far bottom corner: {cb}"

    # 3. 2-speaker shared panel assigns Speaker A to left face and Speaker B to right face with distinct tails
    duo_canvas = Image.new("RGB", (1024, 640), (40, 48, 66))
    duo_slot = {
        "bbox": [0, 0, 1024, 640],
        "polygon": [[0, 0], [1024, 0], [1024, 640], [0, 640]],
    }
    duo_res = render_panel_lettering(
        duo_canvas,
        duo_slot,
        Slot(
            slot_id="s1",
            panel_id="p1_s1",
            panel_type="character",
            shot_scale="medium_shot",
            balloons=[
                Balloon(speaker="Hansel", text="That chimney smells like burnt sugar!", position="auto"),
                Balloon(speaker="Gretel", text="Don't touch the frosting yet!", position="auto"),
            ],
        ).model_dump()
        | {
            "face_bboxes": [[0.18, 0.14, 0.36, 0.44], [0.64, 0.14, 0.82, 0.44]],
        },
    )
    b_left, b_right = duo_res["resolved_balloons"]
    assert b_left["tail_target_norm"][0] < 0.40
    assert b_right["tail_target_norm"][0] > 0.60
    # Each balloon sits on its own speaker's side
    cx_left = (b_left["local_bbox"][0] + b_left["local_bbox"][2]) * 0.5
    cx_right = (b_right["local_bbox"][0] + b_right["local_bbox"][2]) * 0.5
    assert cx_left < cx_right

    # 4. Crop-window remapping accurately translates raw face_bbox through ImageOps.fit vertical crop
    cw = compute_fit_crop_window((1024, 1024), (1232, 680), (0.5, 0.35))
    assert cw[0] == 0.0 and cw[2] == 1.0 and cw[1] > 0.1 and cw[3] < 0.8
    remapped = remap_panel_faces_for_crop({"face_bbox": [0.40, 0.25, 0.60, 0.50]}, cw)
    # y=0.25 in raw image shifts upward in the vertically cropped slot viewport
    assert remapped["face_bbox"][1] < 0.25

    # 5. Head-crown guard prevents balloon from sitting directly on top of a character's hat/crown
    pig_canvas = Image.new("RGB", (1200, 740), (140, 175, 130))
    pig_slot = {"bbox": [0, 0, 1200, 740], "polygon": [[0, 0], [1200, 0], [1200, 740], [0, 740]]}
    pig_res = render_panel_lettering(
        pig_canvas,
        pig_slot,
        {
            "panel_type": "character",
            "shot_scale": "medium_shot",
            "face_bbox": [0.30, 0.20, 0.70, 0.62],
            "dialogue": [{"speaker": "Barnaby", "text": "This cottage is finally done!", "position": "top"}],
        },
    )
    pb = pig_res["resolved_balloons"][0]["local_bbox"]
    pb_cx = (pb[0] + pb[2]) * 0.5
    # Balloon moves beside the head rather than stamped dead-center on top of his hard hat (x=360..840)
    assert pb_cx < 380 or pb_cx > 820, f"Balloon landed on character hat/crown: {pb}"

    # 6. Merged skin+gold-shirt blob on a medium shot isolates the upper head instead of covering full torso
    from panelpress.compositor.lettering import detect_face_and_eye_regions

    shirt_im = Image.new("RGB", (1024, 640), (18, 22, 34))
    ds = ImageDraw.Draw(shirt_im)
    # Face at top center (x=420..580, y=50..230) connected to wide gold uniform + arms (x=220..920, y=220..580)
    ds.ellipse([420, 50, 580, 230], fill=(215, 165, 130))
    ds.rectangle([220, 220, 920, 580], fill=(182, 138, 86))
    s_det = detect_face_and_eye_regions(shirt_im, {"panel_type": "character", "shot_scale": "medium_shot"})
    assert s_det["face_bbox"] is not None
    assert s_det["face_bbox"][3] < 0.58, f"Torso/shirt merged into face_bbox: {s_det['face_bbox']}"
    assert (s_det["face_bbox"][2] - s_det["face_bbox"][0]) < 0.45


def test_vlm_panel_qa_preserves_multi_character_face_bboxes(tmp_path: Path) -> None:
    """audit_panel_image parses VLM face_bboxes array so 2-character panels retain both faces."""
    panel_p = tmp_path / "duo.png"
    _make_studio_png(panel_p, size=(1024, 640), bg=(40, 48, 66))

    class _FakeCfg:
        def load(self):
            from panelpress.models import StudioConfig

            return StudioConfig(
                engines=[
                    EngineConfig(
                        id="w-vlm",
                        name="Fake VLM",
                        role="writer",
                        adapter="lm_studio",
                        endpoint="http://127.0.0.1:1234",
                        default_model="abliterated-vlm",
                        enabled=True,
                    )
                ]
            )

        def get_engine(self, eid: str):
            return self.load().engines[0] if eid == "w-vlm" else None

    class _FakeWriter:
        def chat(self, *_a, **_kw):
            return {
                "model": "abliterated-vlm",
                "content": json.dumps(
                    {
                        "pass": True,
                        "score": 91,
                        "subject_count": 2,
                        "twin_clone_detected": False,
                        "finger_anatomy_ok": True,
                        "facial_coherence_ok": True,
                        "prompt_adherence_ok": True,
                        "identity_match_ok": True,
                        "face_bbox": [0.18, 0.12, 0.34, 0.40],
                        "face_bboxes": [
                            [0.18, 0.12, 0.34, 0.40],
                            [0.64, 0.14, 0.82, 0.42],
                        ],
                        "defects": [],
                        "reroll_recommended": False,
                        "notes": "Two distinct speakers framed cleanly.",
                    }
                ),
            }

    class _FakeReg:
        def get_writer_adapter(self, _name: str):
            return _FakeWriter()

        def probe(self, eng: EngineConfig):
            return EngineProbeResult(
                engine_id=eng.id,
                adapter=eng.adapter,
                status="online",
                online=True,
                vlm_models=["abliterated-vlm"],
                loaded_models=["abliterated-vlm"],
            )

    rep = audit_panel_image(
        image_path=panel_p,
        slot=Slot(slot_id="s1", panel_id="p1_s1", character_profile_ids=["a", "b"]),
        config_manager=_FakeCfg(),  # type: ignore[arg-type]
        engine_registry=_FakeReg(),  # type: ignore[arg-type]
        use_vlm=True,
    )
    assert rep.passed is True
    assert len(rep.all_face_bboxes) == 2
    assert rep.all_face_bboxes[0][0] < 0.25
    assert rep.all_face_bboxes[1][0] > 0.60


def test_speaker_face_bboxes_override_swapped_prerender_left_right_balloons(tmp_path: Path) -> None:
    """When Beast renders on the LEFT and Belle on the RIGHT, VLM speaker_face_bboxes overrides stale pre-render left/right guesses."""
    from panelpress.compositor.lettering import render_panel_lettering
    from panelpress.models import Balloon

    panel_p = tmp_path / "beast_belle.png"
    _make_studio_png(panel_p, size=(1024, 640), bg=(35, 40, 55))

    class _FakeCfg:
        def load(self):
            from panelpress.models import StudioConfig

            return StudioConfig(
                engines=[
                    EngineConfig(
                        id="w-vlm",
                        name="Fake VLM",
                        role="writer",
                        adapter="lm_studio",
                        endpoint="http://127.0.0.1:1234",
                        default_model="abliterated-vlm",
                        enabled=True,
                    )
                ]
            )

        def get_engine(self, eid: str):
            return self.load().engines[0] if eid == "w-vlm" else None

    class _FakeWriter:
        def chat(self, *_a, **_kw):
            return {
                "model": "abliterated-vlm",
                "content": json.dumps(
                    {
                        "pass": True,
                        "score": 94,
                        "subject_count": 2,
                        "twin_clone_detected": False,
                        "finger_anatomy_ok": True,
                        "facial_coherence_ok": True,
                        "prompt_adherence_ok": True,
                        "identity_match_ok": True,
                        "face_bbox": [0.08, 0.08, 0.40, 0.48],
                        "face_bboxes": [
                            [0.08, 0.08, 0.40, 0.48],
                            [0.62, 0.12, 0.90, 0.44],
                        ],
                        "speaker_faces": {
                            "Beast": [0.08, 0.08, 0.40, 0.48],
                            "Belle": [0.62, 0.12, 0.90, 0.44],
                        },
                        "defects": [],
                        "reroll_recommended": False,
                        "notes": "Beast on left, Belle on right.",
                    }
                ),
            }

    class _FakeReg:
        def get_writer_adapter(self, _name: str):
            return _FakeWriter()

        def probe(self, eng: EngineConfig):
            return EngineProbeResult(
                engine_id=eng.id,
                adapter=eng.adapter,
                status="online",
                online=True,
                vlm_models=["abliterated-vlm"],
                loaded_models=["abliterated-vlm"],
            )

    rep = audit_panel_image(
        image_path=panel_p,
        slot=Slot(slot_id="s3", panel_id="p1_s3", character_profile_ids=["beast", "belle"]),
        config_manager=_FakeCfg(),  # type: ignore[arg-type]
        engine_registry=_FakeReg(),  # type: ignore[arg-type]
        use_vlm=True,
    )
    assert rep.speaker_face_bboxes["Beast"][0] < 0.15
    assert rep.speaker_face_bboxes["Belle"][0] > 0.55

    # Showrunner pre-guessed Belle="left" and Beast="right" BEFORE seeing Beast rendered on the left!
    from panelpress.models import PanelRender

    slot_obj = Slot(
        slot_id="s3",
        panel_id="p1_s3",
        panel_type="character",
        shot_scale="medium_close_up",
        character_profile_ids=["beast", "belle"],
        active_render_id="r_qa",
        renders=[
            PanelRender(
                render_id="r_qa",
                image_path="panels/p1_s3.png",
                width=1024,
                height=640,
                seed=1,
                engine_id="tiiny-npu",
                qa_report=rep,
            )
        ],
        balloons=[
            Balloon(speaker="Belle", text="It's a novel, Beast!", position="left"),
            Balloon(speaker="Beast", text="Eighty gold coins.", position="right"),
        ],
    )
    canvas = Image.new("RGB", (1024, 640), (35, 40, 55))
    summary = render_panel_lettering(
        canvas,
        {"bbox": [0, 0, 1024, 640], "polygon": [[0, 0], [1024, 0], [1024, 640], [0, 640]]},
        slot_obj,
    )
    by_spk = {b["speaker"]: b for b in summary["resolved_balloons"]}
    # Belle's tail MUST point RIGHT (> 0.60) and Beast's tail MUST point LEFT (< 0.40)!
    assert by_spk["Belle"]["tail_target_norm"][0] > 0.60
    assert by_spk["Beast"]["tail_target_norm"][0] < 0.40
    belle_cx = (by_spk["Belle"]["local_bbox"][0] + by_spk["Belle"]["local_bbox"][2]) * 0.5
    beast_cx = (by_spk["Beast"]["local_bbox"][0] + by_spk["Beast"]["local_bbox"][2]) * 0.5
    assert belle_cx > beast_cx


def test_multichar_missing_cast_injected_and_tiiny_multiref_budget_scales(
    monkeypatch, tmp_path: Path
) -> None:
    """Multi-character slots inject missing cast members into chunks, and Tiiny scales ref_max_dim & tokens for 2-3 refs."""
    from panelpress.adapters.base import AdapterRenderResult

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: npu-box\n"
        "    name: Local NPU\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:8080\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    captured_reqs: list[AdapterRenderRequest] = []

    class _CapAdapter:
        adapter_type = "tiiny_ai"

        def render_panel(self, eng: EngineConfig, req: AdapterRenderRequest, emit_event=None):
            del emit_event
            captured_reqs.append(req)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (60, 80, 100)).save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=eng.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or tiiny.TIINY_QWEN_IMAGE_MODEL,
            )

    app.state.engine_registry.register_image_adapter("tiiny_ai", _CapAdapter())
    with TestClient(app) as client:
        assert client.post(
            "/api/projects",
            json={"slug": "mc-guard", "title": "MC Guard", "default_image_engine_id": "npu-box"},
        ).status_code == 201
        pdir = app.state.project_store.project_dir("mc-guard")
        _make_studio_png(pdir / "cast" / "belle.png")
        _make_studio_png(pdir / "cast" / "beast.png")
        assert client.patch(
            "/api/projects/mc-guard",
            json={
                "cast": {
                    "belle": {
                        "id": "belle",
                        "name": "Belle",
                        "canonical_hair_lock": "brown ponytail with blue ribbon",
                        "default_wardrobe": "blue village dress",
                        "sheet_paths": ["cast/belle.png"],
                    },
                    "beast": {
                        "id": "beast",
                        "name": "Beast",
                        "canonical_hair_lock": "horned shaggy brown beast",
                        "default_wardrobe": "burgundy velvet smoking jacket",
                        "sheet_paths": ["cast/beast.png"],
                    },
                }
            },
        ).status_code == 200
        # Slot lists BOTH belle and beast, but chunks ONLY describe Belle!
        assert client.patch(
            "/api/projects/mc-guard/pages/1",
            json={
                "slots": {
                    "s1": {
                        "character_profile_ids": ["belle", "beast"],
                        "chunks": [
                            "Belle slamming her hands on the library desk",
                            "blue village dress",
                            "outraged expression",
                            "candlelit castle library",
                        ],
                    }
                }
            },
        ).status_code == 200
        r = client.post("/api/projects/mc-guard/slots/p1_s1/render", json={"engine_id": "npu-box"})
        assert r.status_code == 200, r.text
        assert len(captured_reqs) == 1
        assert "beast" in captured_reqs[0].chunks[0].lower()
        assert "burgundy velvet smoking jacket" in captured_reqs[0].chunks[0].lower()

    # Verify Tiiny multi-ref Qwen prompt explicitly reinforces keeping ALL characters distinct
    multi_prompt = tiiny.adapt_chunks_to_qwen_image_prompt(
        ["Belle and Beast arguing across a desk", "library"],
        reference_labels=["Belle", "Beast"],
        panel_type="character",
        shot_scale="medium_shot",
    )
    assert "show all 2 characters together" in multi_prompt.lower()
    assert "never omit a referenced character" in multi_prompt.lower()

    # Verify Tiiny multi-ref ref_max_dim and token scaling for 3 refs (384px / 6144 tokens)
    r1 = _make_studio_png(tmp_path / "r1.png", size=(832, 1216))
    r2 = _make_studio_png(tmp_path / "r2.png", size=(832, 1216))
    r3 = _make_studio_png(tmp_path / "r3.png", size=(832, 1216))
    captured_dims: list[int] = []
    captured_sizes: list[str] = []

    orig_enc = tiiny._encode_reference_image_data_uri

    def _spy_enc(path: Path, max_dim: int = 1024) -> str:
        captured_dims.append(max_dim)
        return orig_enc(path, max_dim=max_dim)

    monkeypatch.setattr(tiiny, "_encode_reference_image_data_uri", _spy_enc)

    def _fake_http(method: str, url: str, payload=None, **_kw):
        del method, url
        captured_sizes.append(str((payload or {}).get("size")))
        import base64
        import io

        buf = io.BytesIO()
        Image.new("RGB", (512, 512), (90, 100, 120)).save(buf, format="PNG")
        return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]}

    monkeypatch.setattr(tiiny, "_http_json", _fake_http)
    tiiny.generate_tiiny_image(
        base_url="http://127.0.0.1:8080",
        prompt="three characters in cantina",
        out_path=tmp_path / "out_3ref.png",
        model_id=tiiny.TIINY_QWEN_IMAGE_MODEL,
        width=1024,
        height=768,
        reference_image_paths=[r1, r2, r3],
        ensure_loaded=False,
    )
    assert captured_dims == [384, 384, 384]
    w_sent, h_sent = (int(v) for v in captured_sizes[0].split("x"))
    assert ((w_sent // 16) * (h_sent // 16)) <= 6144


def test_compact_panel_balloon_never_overlaps_caption_text() -> None:
    """In compact ~468x406 panels with a face + bottom caption + speech balloon, balloon never covers caption text."""
    from panelpress.compositor.lettering import _rect_intersection_area, render_panel_lettering
    from panelpress.models import Balloon, Caption

    canvas = Image.new("RGB", (468, 406), (32, 36, 48))
    slot_obj = Slot(
        slot_id="s3",
        panel_id="p1_s3",
        panel_type="character",
        shot_scale="close_up",
        captions=[Caption(text="Kira's hand drifts to her blaster. The air goes still.", position="bottom")],
        balloons=[
            Balloon(
                speaker="Kira Vance",
                text="One wrong move, smuggler. I peel that helmet off you myself.",
                position="top",
            )
        ],
    )
    summary = render_panel_lettering(
        canvas,
        {"bbox": [0, 0, 468, 406], "polygon": [[0, 0], [468, 0], [468, 406], [0, 406]]},
        slot_obj.model_dump() | {"face_bbox": [0.22, 0.04, 0.72, 0.48]},
    )
    cap_box = tuple(summary["resolved_balloons"][0]["canvas_bbox"])
    bal_box = tuple(summary["resolved_balloons"][1]["canvas_bbox"])
    assert _rect_intersection_area(cap_box, bal_box) == 0.0


def test_showrunner_write_page_panels_flags_empty_chunks_and_breaks_duplicate_loop(
    tmp_path: Path,
) -> None:
    """Omitting visual chunks in write_page_panels returns ok=False and breaks out of identical retry loops."""
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: w1\n"
        "    name: Fake Writer\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: fake-writer\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    calls = {"n": 0}

    class _LoopingWriter:
        def probe(self, eng: EngineConfig):
            return EngineProbeResult(
                engine_id=eng.id, adapter=eng.adapter, status="online", online=True, models=["fake-writer"]
            )

        def chat(self, *_a, **_kw):
            calls["n"] += 1
            if calls["n"] <= 6:
                return {
                    "model": "fake-writer",
                    "content": "",
                    "raw_content": "",
                    "mode": "lm_studio",
                    "tool_calls": [
                        {
                            "id": f"tc_{calls['n']}",
                            "type": "function",
                            "function": {
                                "name": "write_page_panels",
                                "arguments": json.dumps(
                                    {
                                        "page_number": 1,
                                        "panels": {
                                            "s1": {
                                                "panel_type": "character",
                                                "balloons": [{"speaker": "Ella", "text": "Hi"}],
                                            }
                                        },
                                    }
                                ),
                            },
                        }
                    ],
                }
            return {
                "model": "fake-writer",
                "content": "Done.",
                "raw_content": "Done.",
                "mode": "lm_studio",
                "tool_calls": [],
            }

    with TestClient(app) as client:
        app.state.engine_registry.register_writer_adapter("lm_studio", _LoopingWriter())
        assert client.post(
            "/api/projects",
            json={"slug": "empty-chunks-loop", "title": "Loop", "default_writer_engine_id": "w1", "autonomy_level": 5},
        ).status_code == 201
        r = client.post(
            "/api/projects/empty-chunks-loop/showrunner/turn",
            json={"prompt": "write page 1", "engine_id": "w1", "autonomy_level": 5},
        )
        assert r.status_code == 200, r.text
        trace = r.json()["tool_trace"]
        assert trace[0]["ok"] is False
        assert "EMPTY visual prompt" in trace[0]["summary"]
        # Breaks out of identical duplicate loop well before 6+ steps
        assert calls["n"] <= 5


def test_write_page_panels_schema_requires_chunks_and_avoids_negative_prompt_quoting() -> None:
    """write_page_panels schema marks chunks required and avoids quoting 'no humans' in negative_prompt docs."""
    from panelpress.showrunner import SHOWRUNNER_TOOLS

    tool = next(t for t in SHOWRUNNER_TOOLS if t["function"]["name"] == "write_page_panels")
    panel_schema = tool["function"]["parameters"]["properties"]["panels"]["additionalProperties"]
    assert "chunks" in panel_schema.get("required", [])
    neg_desc = panel_schema["properties"]["negative_prompt"]["description"].lower()
    assert "no humans" not in neg_desc


def test_per_character_wardrobe_swap_crops_only_swapping_character_to_head_only(tmp_path: Path) -> None:
    """Mid-story gown/apron swaps trigger head_only only for the character changing outfits, never false-matching 'suitable'."""
    from panelpress.adapters.drawthings_grpc import prepare_kontext_reference_images

    ella_sheet = tmp_path / "ella_sheet.png"
    tremaine_sheet = tmp_path / "tremaine_sheet.png"
    for p, col in ((ella_sheet, (140, 90, 50)), (tremaine_sheet, (95, 35, 95))):
        im = Image.new("RGB", (832, 1216), (255, 255, 255))
        ImageDraw.Draw(im).rectangle([260, 120, 570, 1100], fill=col)
        im.save(p)

    cache = tmp_path / "cache"
    ella_w = "soot-smudged brown linen kitchen work apron over patched beige peasant blouse"
    tremaine_w = "plum velvet Victorian floor-length gown with high collar, emerald brooch"

    # 1. Solo Ella swapping from apron -> evening gown MUST trigger head_only crop
    out_solo = prepare_kontext_reference_images(
        [ella_sheet],
        cache,
        shot_scale="medium_shot",
        prompt="Ella in a shimmering midnight-silver evening gown with sapphire sash",
        canonical_wardrobes=[ella_w],
    )
    assert "_head_" in out_solo[0].name

    # 2. Word-boundary checks: "suitable" must NOT trigger "suit", and
    #    "vibrant / braided / brass / library" must NOT trigger "bra" explicit override!
    out_word = prepare_kontext_reference_images(
        [ella_sheet],
        cache,
        shot_scale="medium_shot",
        prompt=(
            "Ella with golden-blonde braided updo in brown linen apron over beige blouse, "
            "vibrant graphic novel style in a brass library looking for a suitable hiding spot"
        ),
        canonical_wardrobes=[ella_w],
    )
    assert "_head_" not in out_word[0].name

    # 2b. Genuine standalone explicit override ("lacy bra") MUST still trigger head_only
    out_explicit = prepare_kontext_reference_images(
        [ella_sheet],
        cache,
        shot_scale="medium_shot",
        prompt="Ella in a lacy black bra in a dimly lit dressing room",
        canonical_wardrobes=[ella_w],
    )
    assert "_head_" in out_explicit[0].name

    # 3. 2-char non-swap (Page 1): both in canonical attire -> NEITHER cropped to head_only
    out_p1 = prepare_kontext_reference_images(
        [ella_sheet, tremaine_sheet],
        cache,
        shot_scale="medium_shot",
        prompt="Ella in soot-smudged brown linen apron facing Lady Tremaine in plum velvet Victorian gown",
        canonical_wardrobes=[ella_w, tremaine_w],
    )
    assert "_head_" not in out_p1[0].name
    assert "_head_" not in out_p1[1].name

    # 4. 2-char mid-story swap (Page 2): Ella swaps to evening gown while Lady Tremaine keeps plum gown
    # -> ONLY Ella gets head_only crop; Lady Tremaine retains full-body gown reference!
    out_p2 = prepare_kontext_reference_images(
        [ella_sheet, tremaine_sheet],
        cache,
        shot_scale="medium_shot",
        prompt="Ella in shimmering midnight-silver evening gown confronting Lady Tremaine in plum velvet Victorian gown",
        canonical_wardrobes=[ella_w, tremaine_w],
    )
    assert "_head_" in out_p2[0].name
    assert "_head_" not in out_p2[1].name


def test_showrunner_routes_caption_and_narrator_speaker_balloons_to_captions() -> None:
    """Balloons with speaker='Caption' or 'Narrator' are automatically converted into narration captions."""
    from panelpress.showrunner import _apply_state_mutation_in_place

    proj = ProjectState(
        slug="caption-speaker-test",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
    )
    res = _apply_state_mutation_in_place(
        proj,
        "write_page_panels",
        {
            "page_number": 1,
            "panels": {
                "s1": {
                    "chunks": ["Ella", "brown apron", "creeping down hall", "shadowy mansion"],
                    "balloons": [
                        {"speaker": "Caption", "text": "The mansion was asleep. Or close enough."},
                        {"speaker": "Ella", "text": "Almost there."},
                    ],
                },
                "s2": {
                    "chunks": ["Ella", "silver gown", "entering ballroom", "golden chandeliers"],
                    "balloons": [{"speaker": "Narrator", "text": "At the stroke of midnight..."}],
                },
            },
        },
    )
    assert res["ok"] is True
    s1 = proj.pages[0].slots["s1"]
    assert [b.speaker for b in s1.balloons] == ["Ella"]
    assert [c.text for c in s1.captions] == ["The mansion was asleep. Or close enough."]
    s2 = proj.pages[0].slots["s2"]
    assert s2.balloons == []
    assert [c.text for c in s2.captions] == ["At the stroke of midnight..."]


def test_showrunner_composite_page_honors_all_pages_true(tmp_path: Path) -> None:
    """render_and_composite(action='composite_page', all_pages=True) composites EVERY page of a multi-page issue."""
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: w1\n"
        "    name: Fake Writer\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: fake-writer\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    calls = {"n": 0}

    class _CompAllWriter:
        def probe(self, eng: EngineConfig):
            return EngineProbeResult(
                engine_id=eng.id, adapter=eng.adapter, status="online", online=True, models=["fake-writer"]
            )

        def chat(self, *_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "model": "fake-writer",
                    "content": "",
                    "raw_content": "",
                    "mode": "lm_studio",
                    "tool_calls": [
                        {
                            "id": "tc_comp_all",
                            "type": "function",
                            "function": {
                                "name": "render_and_composite",
                                "arguments": json.dumps({"action": "composite_page", "all_pages": True}),
                            },
                        }
                    ],
                }
            return {
                "model": "fake-writer",
                "content": "Both pages composited.",
                "raw_content": "Both pages composited.",
                "mode": "lm_studio",
                "tool_calls": [],
            }

    with TestClient(app) as client:
        app.state.engine_registry.register_writer_adapter("lm_studio", _CompAllWriter())
        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "comp-all-pages",
                    "title": "Two Page",
                    "default_writer_engine_id": "w1",
                    "autonomy_level": 5,
                },
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/projects/comp-all-pages/pages/2",
                json={"template_id": "climax_resolution_spread"},
            ).status_code
            in (200, 201)
        )
        r = client.post(
            "/api/projects/comp-all-pages/showrunner/turn",
            json={"prompt": "composite both pages", "engine_id": "w1", "autonomy_level": 5},
        )
        assert r.status_code == 200, r.text
        proj = r.json()["project"]
        assert proj["pages"][0]["composite_path"] == "pages/page_001.png"
        assert proj["pages"][1]["composite_path"] == "pages/page_002.png"
        pdir = tmp_path / "projects" / "comp-all-pages"
        assert (pdir / "pages" / "page_001.png").is_file()
        assert (pdir / "pages" / "page_002.png").is_file()


def test_wardrobe_swap_avoids_non_swap_false_positive_and_detects_rags_to_gown(tmp_path: Path) -> None:
    """Normal multi-char panels never false-crop Character 1 when only Character 2's canonical coat is mentioned; rags->gown swaps still crop Character 1."""
    from panelpress.adapters.drawthings_grpc import prepare_kontext_reference_images

    s1 = tmp_path / "char1.png"
    s2 = tmp_path / "char2.png"
    for p, col in ((s1, (60, 80, 140)), (s2, (160, 160, 160))):
        im = Image.new("RGB", (832, 1216), (255, 255, 255))
        ImageDraw.Draw(im).rectangle([260, 120, 570, 1100], fill=col)
        im.save(p)

    cache = tmp_path / "cache"
    # 1. Non-swap 2-char panel mentioning ONLY Bob's canonical lab coat -> NEITHER Alice nor Bob gets head_only!
    out_nonswap = prepare_kontext_reference_images(
        [s1, s2],
        cache,
        shot_scale="medium_shot",
        prompt="Alice and Bob arguing across a desk, Bob adjusts his white lab coat while Alice points at a hologram",
        canonical_wardrobes=["navy blue jacket and jeans", "white lab coat"],
        reference_labels=["Alice", "Bob"],
    )
    assert "_head_" not in out_nonswap[0].name
    assert "_head_" not in out_nonswap[1].name

    # 2. Same non-swap without reference_labels -> still NO false-positive head crop
    out_nonswap_nolbl = prepare_kontext_reference_images(
        [s1, s2],
        cache,
        shot_scale="medium_shot",
        prompt="Alice and Bob arguing across a desk, Bob adjusts his white lab coat while Alice points at a hologram",
        canonical_wardrobes=["navy blue jacket and jeans", "white lab coat"],
    )
    assert "_head_" not in out_nonswap_nolbl[0].name
    assert "_head_" not in out_nonswap_nolbl[1].name

    # 3. Ella swapping from "tattered brown rags" -> "silver evening gown" beside Tremaine's "plum velvet gown"
    out_rags = prepare_kontext_reference_images(
        [s1, s2],
        cache,
        shot_scale="medium_shot",
        prompt="Ella in a shimmering silver evening gown confronting Lady Tremaine in her plum velvet gown",
        canonical_wardrobes=["tattered brown rags", "plum velvet gown"],
        reference_labels=["Ella", "Lady Tremaine"],
    )
    assert "_head_" in out_rags[0].name
    assert "_head_" not in out_rags[1].name


def test_cast_sheet_stale_qa_cleared_on_pin_or_unchecked_render_and_explicit_charsheet_heals(
    tmp_path: Path,
) -> None:
    """Pinning or rendering without QA clears stale latest_sheet_qa; explicit zimage_charsheet 2x3 grid heals to Z-Image portrait."""
    from panelpress.adapters.base import AdapterRenderResult, EngineProbeResult

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n"
        "  - id: npu-box\n"
        "    name: Local NPU\n"
        "    role: both\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:8080\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    render_calls: list[dict[str, object]] = []

    class _BlankThenCleanAdapter:
        adapter_type = "tiiny_ai"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="tiiny_ai",
                status="online",
                online=True,
                models=[tiiny.TIINY_CHARSHEET_MODEL, tiiny.TIINY_ZIMAGE_MODEL],
                details={"charsheet_available": True, "zimage_available": True},
            )

        def render_panel(self, eng: EngineConfig, req: AdapterRenderRequest, emit_event=None) -> AdapterRenderResult:
            del emit_event
            render_calls.append({"model": req.model, "seed": req.seed, "size": (req.width, req.height)})
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            if len(render_calls) == 1:
                # 1st attempt: broken 2x3 6-figure grid on explicit zimage_charsheet -> must heal to Z-Image portrait!
                im = Image.new("RGB", (req.width, req.height), (255, 255, 255))
                d = ImageDraw.Draw(im)
                for y0, y1 in ((60, 420), (560, 940)):
                    for x0, x1 in ((60, 260), (410, 610), (760, 960)):
                        d.rectangle([x0, y0, x1, y1], fill=(75, 110, 175))
                im.save(req.out_path)
            else:
                im = Image.new("RGB", (req.width, req.height), (255, 255, 255))
                ImageDraw.Draw(im).rectangle([260, 120, 570, 1080], fill=(75, 110, 175))
                im.save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=eng.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or tiiny.TIINY_ZIMAGE_MODEL,
            )

    with TestClient(app) as client:
        app.state.engine_registry.register_image_adapter("tiiny_ai", _BlankThenCleanAdapter())
        assert client.post(
            "/api/projects",
            json={"slug": "qa-stale-check", "title": "QA Stale", "default_image_engine_id": "npu-box"},
        ).status_code == 201
        assert client.patch(
            "/api/projects/qa-stale-check",
            json={
                "cast": {
                    "nova": {
                        "id": "nova",
                        "name": "Nova",
                        "canonical_hair_lock": "short teal bob",
                        "default_wardrobe": "white jumpsuit",
                        "sheet_layout": "turnaround",
                    }
                }
            },
        ).status_code == 200

        # 1. Explicit zimage_charsheet 2x3 grid heals to TIINY_ZIMAGE_MODEL portrait (832x1216) and persists passing QA
        r_gen = client.post(
            "/api/projects/qa-stale-check/cast/nova/sheet",
            json={
                "generate": True,
                "engine_id": "npu-box",
                "model": tiiny.TIINY_CHARSHEET_MODEL,
                "use_vlm_qa": False,
            },
        )
        assert r_gen.status_code == 200, r_gen.text
        data = r_gen.json()
        assert len(render_calls) == 2
        assert render_calls[0]["model"] == tiiny.TIINY_CHARSHEET_MODEL
        assert render_calls[1]["model"] == tiiny.TIINY_ZIMAGE_MODEL
        assert data["auto_healed"] is True
        assert data["cast_member"]["latest_sheet_qa"]["passed"] is True

        # 2. Pinning a DIFFERENT sheet clears stale latest_sheet_qa
        pdir = tmp_path / "projects" / "qa-stale-check"
        alt_sheet = pdir / "cast" / "nova_alt.png"
        _make_studio_png(alt_sheet, size=(832, 1216))
        r_pin = client.post(
            "/api/projects/qa-stale-check/cast/nova/sheet",
            json={"generate": False, "image_path": "cast/nova_alt.png"},
        )
        assert r_pin.status_code == 200, r_pin.text
        assert r_pin.json()["cast_member"]["sheet_paths"][0] == "cast/nova_alt.png"
        assert r_pin.json()["cast_member"]["latest_sheet_qa"] is None

        # 3. Re-audit alt sheet, then generate a new sheet with auto_qa=False -> clears stale QA
        r_aud = client.post(
            "/api/projects/qa-stale-check/cast/nova/sheet/qa",
            json={"use_vlm": False},
        )
        assert r_aud.status_code == 200
        assert r_aud.json()["cast_member"]["latest_sheet_qa"] is not None

        r_noqa = client.post(
            "/api/projects/qa-stale-check/cast/nova/sheet",
            json={"generate": True, "engine_id": "npu-box", "auto_qa": False},
        )
        assert r_noqa.status_code == 200
        assert r_noqa.json()["cast_member"]["latest_sheet_qa"] is None


def test_speaker_face_matching_ignores_title_stopwords_and_reserves_used_face_index() -> None:
    """Title stopwords ('Lady', 'Captain', 'The') never misroute speakers; explicit matches reserve their face index."""
    from panelpress.compositor.lettering import render_panel_lettering
    from panelpress.models import Balloon

    canvas = Image.new("RGB", (900, 700), (40, 40, 60))

    # 1. "Lady Ella" must NOT collide with "lady_tremaine" via shared title token "lady"
    slot_titles = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        balloons=[
            Balloon(speaker="Lady Ella", text="Tonight changes everything.", position="top_left"),
            Balloon(speaker="Lady Tremaine", text="How dare you!", position="top_right"),
        ],
    )
    res_titles = render_panel_lettering(
        canvas,
        {"bbox": [0, 0, 900, 700], "polygon": [[0, 0], [900, 0], [900, 700], [0, 700]]},
        slot_titles.model_dump()
        | {
            "speaker_face_bboxes": {
                "lady_tremaine": [0.65, 0.10, 0.88, 0.45],
                "lady_ella": [0.10, 0.10, 0.33, 0.45],
            }
        },
    )
    assert res_titles["resolved_balloons"][0]["tail_target_norm"][0] < 0.35
    assert res_titles["resolved_balloons"][1]["tail_target_norm"][0] > 0.60

    # 2. Partial speaker_face_bboxes: Speaker 1 matches face 0 explicitly -> Speaker 2 gets unused face 1
    slot_partial = Slot(
        slot_id="s2",
        panel_id="p1_s2",
        balloons=[
            Balloon(speaker="Ella", text="Wait!", position="top_left"),
            Balloon(speaker="Stepmother", text="Never!", position="top_left"),
        ],
    )
    res_partial = render_panel_lettering(
        canvas,
        {"bbox": [0, 0, 900, 700], "polygon": [[0, 0], [900, 0], [900, 700], [0, 700]]},
        slot_partial.model_dump()
        | {
            "face_bboxes": [[0.10, 0.10, 0.33, 0.45], [0.65, 0.10, 0.88, 0.45]],
            "speaker_face_bboxes": {"ella": [0.10, 0.10, 0.33, 0.45]},
        },
    )
    assert res_partial["resolved_balloons"][0]["tail_target_norm"][0] < 0.35
    assert res_partial["resolved_balloons"][1]["tail_target_norm"][0] > 0.60


def test_ensure_renders_before_composite_all_pages_prepends_every_unrendered_page(tmp_path: Path) -> None:
    """composite_page(all_pages=True) auto-prepends render_slot for EVERY unrendered scripted page, not just Page 1."""
    from panelpress.models import PlannedAction
    from panelpress.showrunner import _ensure_renders_before_composite

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    proj = ProjectState(
        slug="all-pages-pre-render",
        default_image_engine_id="blueprint-local",
        pages=[
            {"page_number": 1, "template_id": "turning_point_4panel"},
            {"page_number": 2, "template_id": "climax_resolution_spread"},
        ],
    )
    proj.pages[0].slots["s1"].chunks = ["Ella", "apron", "creeping", "hallway"]
    proj.pages[1].slots["s1"].chunks = ["Ella", "silver gown", "entering", "ballroom"]
    actions = [
        PlannedAction(
            action_id="c_all",
            kind="edit_layout",
            target_page=None,
            summary="Composite all 2 B5 pages",
            tool_name="render_and_composite",
            tool_args={"action": "composite_page", "all_pages": True},
        )
    ]
    out = _ensure_renders_before_composite(
        actions,
        user_text="render and composite all pages please!",
        working_project=proj,
        config_manager=app.state.config_manager,
    )
    assert [(a.tool_args.get("action"), a.tool_args.get("page_number")) for a in out] == [
        ("render_slot", 1),
        ("render_slot", 2),
        ("composite_page", None),
    ]


def test_vlm_panel_qa_retries_missing_multichar_speaker_faces(tmp_path: Path) -> None:
    """When first VLM QA call on a 2-character panel drops speaker_faces & misses a face, one targeted retry recovers both."""
    from panelpress.qa_service import audit_panel_image

    panel_p = tmp_path / "duo_retry.png"
    _make_studio_png(panel_p, size=(1024, 640), bg=(35, 42, 58))

    class _FakeCfg:
        def load(self):
            from panelpress.models import StudioConfig

            return StudioConfig(
                engines=[
                    EngineConfig(
                        id="w-vlm",
                        name="Fake VLM",
                        role="writer",
                        adapter="lm_studio",
                        endpoint="http://127.0.0.1:1234",
                        default_model="abliterated-vlm",
                        enabled=True,
                    )
                ]
            )

        def get_engine(self, eid: str):
            return self.load().engines[0] if eid == "w-vlm" else None

    vlm_calls = {"n": 0}

    class _RetryWriter:
        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id,
                adapter=eng.adapter,
                status="online",
                online=True,
                models=["abliterated-vlm"],
                vlm_models=["abliterated-vlm"],
            )

        def chat(self, *_a, **_kw):
            vlm_calls["n"] += 1
            if vlm_calls["n"] == 1:
                return {
                    "model": "abliterated-vlm",
                    "content": json.dumps(
                        {
                            "pass": True,
                            "score": 92,
                            "subject_count": 2,
                            "twin_clone_detected": False,
                            "finger_anatomy_ok": True,
                            "facial_coherence_ok": True,
                            "prompt_adherence_ok": True,
                            "identity_match_ok": True,
                            "face_bbox": [0.08, 0.08, 0.36, 0.46],
                            "face_bboxes": [[0.08, 0.08, 0.36, 0.46]],
                            "speaker_faces": {},
                            "defects": [],
                            "reroll_recommended": False,
                            "notes": "Clean ballroom scene.",
                        }
                    ),
                }
            return {
                "model": "abliterated-vlm",
                "content": json.dumps(
                    {
                        "face_bboxes": [
                            [0.08, 0.08, 0.36, 0.46],
                            [0.60, 0.06, 0.84, 0.46],
                        ],
                        "speaker_faces": {
                            "Ella": [0.08, 0.08, 0.36, 0.46],
                            "Lady Tremaine": [0.60, 0.06, 0.84, 0.46],
                        },
                    }
                ),
            }

    from panelpress.adapters.registry import EngineRegistry

    reg = EngineRegistry()
    reg.register_writer_adapter("lm_studio", _RetryWriter())
    proj = ProjectState(
        slug="retry-faces",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        cast={
            "ella": CastMember(id="ella", name="Ella"),
            "lady_tremaine": CastMember(id="lady_tremaine", name="Lady Tremaine"),
        },
    )
    slot = Slot(
        slot_id="s1",
        panel_id="p2_s1",
        panel_type="character",
        character_profile_ids=["ella", "lady_tremaine"],
        chunks=["Ella and Lady Tremaine facing off", "gowns", "staring", "ballroom"],
    )
    rep = audit_panel_image(
        image_path=panel_p,
        slot=slot,
        project=proj,
        config_manager=_FakeCfg(),
        engine_registry=reg,
        use_vlm=True,
    )
    assert vlm_calls["n"] == 2
    assert set(rep.speaker_face_bboxes.keys()) == {"Ella", "Lady Tremaine"}
    assert len(rep.all_face_bboxes) == 2


def test_tiiny_model_list_classifies_router_and_chat_separately_and_honors_extra_image_default(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """Dual-role Tiiny models list must exclude router/chat LLMs from image checkpoints, and render_image must honor extra.default_image_model."""
    from panelpress.adapters.registry import EngineRegistry
    from panelpress.adapters.tiiny import TiinyAdapter
    from panelpress.model_manager import list_engine_models

    eng = EngineConfig(
        id="local-tiiny",
        name="Local Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:8080",
        default_model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
        extra={"default_image_model": "Tongyi-MAI/Z-Image-Turbo"},
        enabled=True,
    )
    probe_res = EngineProbeResult(
        engine_id=eng.id,
        adapter="tiiny_ai",
        status="online",
        online=True,
        active_model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
        models=[
            "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
            "openai/gpt-oss-20b",
            "Tongyi-MAI/Z-Image-Turbo",
            "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
            "YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet",
        ],
        vlm_models=["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"],
        loaded_models=[
            "Qwen/Qwen3-Embedding-0.6B",
            "PaddlePaddle/PP-OCRv6-Medium",
            "vllm-sr/d3-lite",
            "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
        ],
        details={
            "chat_models": [
                "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
                "openai/gpt-oss-20b",
            ],
            "image_models": [
                "Tongyi-MAI/Z-Image-Turbo",
                "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
                "YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet",
            ],
        },
    )

    reg = EngineRegistry()
    reg._probe_cache[eng.id] = probe_res
    listed = list_engine_models(eng, registry=reg, include_catalog=False, include_video=False)
    by_file = {m["file"]: m for m in listed["models"]}

    # Router and resident services must be support/protected, never selectable image checkpoints
    assert by_file["vllm-sr/d3-lite"]["asset_kind"] == "support"
    assert by_file["vllm-sr/d3-lite"]["protected"] is True
    # Chat / VLM models must carry media_type="text" and vlm/llm family
    assert by_file["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"]["media_type"] == "text"
    assert by_file["huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"]["family"] == "vlm"
    assert by_file["openai/gpt-oss-20b"]["media_type"] == "text"
    assert by_file["openai/gpt-oss-20b"]["family"] == "llm"
    # Image checkpoints stay asset_kind="checkpoint" and media_type="image"
    for img_id in (
        "Tongyi-MAI/Z-Image-Turbo",
        "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
        "YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet",
    ):
        assert by_file[img_id]["asset_kind"] == "checkpoint"
        assert by_file[img_id]["media_type"] == "image"

    # Verify render_image honors extra.default_image_model without touching engine.default_model
    captured_models: list[str] = []

    def _fake_probe(*_a, **_kw):
        return {
            "up": True,
            "url": "http://127.0.0.1:8080",
            "image_models": [
                "Tongyi-MAI/Z-Image-Turbo",
                "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
            ],
            "qwen_image_available": True,
            "zimage_available": True,
        }

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_art_mode(_url, *, target_model, **_kw):
        captured_models.append(target_model)
        return _DummyCtx()

    def _fake_generate(*_a, **kw):
        model = kw.get("model") or "Tongyi-MAI/Z-Image-Turbo"
        out_path = kw.get("output_path") or (_a[2] if len(_a) > 2 else out_png)
        captured_models.append(f"gen:{model}")
        Image.new("RGB", (512, 512), (40, 80, 120)).save(out_path)
        return {"ok": True, "path": str(out_path), "model": model}

    monkeypatch.setattr("panelpress.adapters.tiiny.discover_tiiny", _fake_probe)
    monkeypatch.setattr("panelpress.adapters.tiiny.tiiny_art_mode", _fake_art_mode)
    monkeypatch.setattr("panelpress.adapters.tiiny.generate_tiiny_image", _fake_generate)

    out_png = tmp_path / "out.png"
    res = TiinyAdapter().render_panel(
        eng,
        AdapterRenderRequest(
            job_id="job_test_extra_img",
            project_slug="demo-tiiny",
            render_id="ren_test_extra_img",
            slot_id="s1",
            panel_id="p1_s1",
            page_number=1,
            chunks=["Neon rain street", "", "", "night city"],
            prompt="Neon rain street",
            width=512,
            height=512,
            out_path=out_png,
            model=None,
        ),
    )
    assert res.model == "Tongyi-MAI/Z-Image-Turbo"
    assert "gen:Tongyi-MAI/Z-Image-Turbo" in captured_models
    assert eng.default_model == "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"


def test_blueprint_reticle_detector_ignores_cyberpunk_neon_signs_and_still_detects_real_blueprint(
    tmp_path: Path,
) -> None:
    """Neon cyan + pink signs in real comic panels must never trigger blueprint_reticle, while real Blueprint cards still match."""
    from PIL import ImageDraw

    from panelpress.adapters.blueprint import BlueprintAdapter
    from panelpress.compositor.lettering import detect_face_and_eye_regions

    # 1. Cyberpunk neon panel: glowing cyan box near center + hot-pink neon sign on far right + warm face on left
    neon_img = Image.new("RGB", (896, 896), (14, 20, 34))
    drw = ImageDraw.Draw(neon_img)
    drw.rectangle([420, 220, 560, 620], fill=(10, 210, 215))  # cyan booth light
    drw.rectangle([820, 180, 880, 360], fill=(235, 65, 145))  # magenta neon wall sign
    drw.ellipse([180, 160, 320, 330], fill=(225, 175, 145))   # human face on left
    det_neon = detect_face_and_eye_regions(neon_img, {"panel_type": "character", "shot_scale": "medium_shot"})
    assert det_neon["method"] != "blueprint_reticle"
    assert det_neon["face_bbox"] is not None
    # Must NOT anchor onto the far-right neon sign (x > 0.80)
    assert det_neon["face_bbox"][0] < 0.5

    # 2. Genuine Blueprint placeholder card still triggers blueprint_reticle accurately
    bp_out = tmp_path / "bp.png"
    eng = EngineConfig(id="blueprint-local", name="Blueprint", role="image", adapter="blueprint", enabled=True)
    BlueprintAdapter().render_panel(
        eng,
        AdapterRenderRequest(
            job_id="job_bp",
            project_slug="bp-demo",
            render_id="ren_bp",
            slot_id="s1",
            panel_id="p1_s1",
            page_number=1,
            chunks=["Hero", "coat", "standing", "street"],
            prompt="Hero standing",
            width=768,
            height=768,
            out_path=bp_out,
        ),
    )
    with Image.open(bp_out) as bp_im:
        det_bp = detect_face_and_eye_regions(bp_im.convert("RGB"), {"panel_type": "character"})
    assert det_bp["method"] == "blueprint_reticle"


def test_vlm_norm_rect_parses_qwen_1000_scale_percent_and_pixel_coords_and_retries_missing_speaker_faces(
    tmp_path: Path,
) -> None:
    """_parse_valid_norm_rect handles 0..1, 0..100, 0..1000 (Qwen-VL), and pixel boxes, and 2-char VLM QA retries empty speaker_faces."""
    from panelpress.adapters.registry import EngineRegistry
    from panelpress.models import StudioConfig
    from panelpress.qa_service import _parse_valid_norm_rect, audit_panel_image

    assert _parse_valid_norm_rect([0.1, 0.2, 0.4, 0.5]) == (0.1, 0.2, 0.4, 0.5)
    assert _parse_valid_norm_rect([150, 90, 380, 350]) == (0.15, 0.09, 0.38, 0.35)
    assert _parse_valid_norm_rect([15, 10, 40, 45]) == (0.15, 0.1, 0.4, 0.45)
    assert _parse_valid_norm_rect([1200, 100, 1600, 500], img_size=(2000, 1000)) == (0.6, 0.1, 0.8, 0.5)
    assert _parse_valid_norm_rect([-10, 0, 50, 50]) is None
    assert _parse_valid_norm_rect([500, 500, 400, 600]) is None

    panel_p = tmp_path / "p_qwen_scale.png"
    Image.new("RGB", (896, 896), (30, 40, 60)).save(panel_p)

    class _FakeCfg:
        def load(self):
            return StudioConfig(
                engines=[
                    EngineConfig(
                        id="w-vlm",
                        name="Fake VLM",
                        role="writer",
                        adapter="lm_studio",
                        endpoint="http://127.0.0.1:1234",
                        default_model="abliterated-vlm",
                        enabled=True,
                    )
                ]
            )

        def get_engine(self, eid: str):
            return self.load().engines[0] if eid == "w-vlm" else None

    calls = {"n": 0}

    class _QwenScaleWriter:
        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id,
                adapter=eng.adapter,
                status="online",
                online=True,
                models=["abliterated-vlm"],
                vlm_models=["abliterated-vlm"],
            )

        def chat(self, *_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                # 2 unnamed faces in Qwen-VL 0..1000 scale, empty speaker_faces -> must trigger retry!
                return {
                    "model": "abliterated-vlm",
                    "content": json.dumps(
                        {
                            "pass": True,
                            "score": 92,
                            "subject_count": 2,
                            "twin_clone_detected": False,
                            "finger_anatomy_ok": True,
                            "facial_coherence_ok": True,
                            "prompt_adherence_ok": True,
                            "identity_match_ok": True,
                            "face_bboxes": [[150, 120, 360, 380], [640, 110, 860, 370]],
                            "speaker_faces": {},
                            "defects": [],
                            "reroll_recommended": False,
                            "notes": "Two characters.",
                        }
                    ),
                }
            return {
                "model": "abliterated-vlm",
                "content": json.dumps(
                    {
                        "speaker_faces": {
                            "Professor Chronos": [150, 120, 360, 380],
                            "Officer Meter-9": [640, 110, 860, 370],
                        }
                    }
                ),
            }

    reg = EngineRegistry()
    reg.register_writer_adapter("lm_studio", _QwenScaleWriter())
    proj = ProjectState(
        slug="qwen-scale-faces",
        pages=[{"page_number": 1, "template_id": "climax_resolution_spread"}],
        cast={
            "professor_chronos": CastMember(id="professor_chronos", name="Professor Chronos"),
            "officer_meter-9": CastMember(id="officer_meter-9", name="Officer Meter-9"),
        },
    )
    slot = Slot(
        slot_id="s4",
        panel_id="p1_s4",
        panel_type="character",
        character_profile_ids=["professor_chronos", "officer_meter-9"],
        chunks=["Chronos and Meter-9 facing off", "coat and armor", "arguing", "rainy street"],
    )
    rep = audit_panel_image(
        image_path=panel_p,
        slot=slot,
        project=proj,
        config_manager=_FakeCfg(),
        engine_registry=reg,
        use_vlm=True,
    )
    assert calls["n"] == 2
    assert rep.speaker_face_bboxes["Professor Chronos"] == (0.15, 0.12, 0.36, 0.38)
    assert rep.speaker_face_bboxes["Officer Meter-9"] == (0.64, 0.11, 0.86, 0.37)


def test_showrunner_catches_passive_lettering_recomposite_hallucination_and_honors_dont_redraw() -> None:
    """Zero-tool passive lettering/re-composite claims must trigger hallucination retry, and 'dont redraw' forbids auto-render."""
    from panelpress.showrunner import (
        _USER_FORBIDS_RENDER_RE,
        _reply_claims_unexecuted_mutation,
    )

    assert _reply_claims_unexecuted_mutation(
        "All set! Both lettering fixes are done, and the page has been re-composited with the original art preserved."
    ) is True
    assert _reply_claims_unexecuted_mutation(
        "**Panel 4 — updated:** Officer Meter-9 line changed, then re-composited."
    ) is True
    assert _reply_claims_unexecuted_mutation(
        "Page 1 scene header shortened to 'THE TWO-VIOLATION INCIDENT'."
    ) is True
    # Normal conversational pitch must NOT false-trigger
    assert _reply_claims_unexecuted_mutation(
        "Here are two funny pitches: 1) Double-parked across centuries. Which one do you like?"
    ) is False

    assert _USER_FORBIDS_RENDER_RE.search("dont redraw ANY of the art, just update lettering") is not None
    assert _USER_FORBIDS_RENDER_RE.search("fix dialogue without re-rendering the panels") is not None
    assert _USER_FORBIDS_RENDER_RE.search("please render page 1 and composite it") is None


def test_vlm_qa_prompt_explains_mid_story_wardrobe_swap_precedence(tmp_path: Path) -> None:
    """Panel VLM QA system prompt instructs critic that explicit prompt outfit overrides default_wardrobe on swaps."""
    from panelpress.qa_service import build_vlm_critic_messages

    panel_p = tmp_path / "p_swap.png"
    Image.new("RGB", (512, 512), (40, 60, 80)).save(panel_p)
    proj = ProjectState(
        slug="swap-qa-prompt",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        cast={"rapunzel": CastMember(id="rapunzel", name="Rapunzel", default_wardrobe="lavender gown")},
    )
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="character",
        character_profile_ids=["rapunzel"],
        chunks=["Rapunzel", "charcoal technician jumpsuit", "crimping fiber", "server room"],
    )
    msgs, _ = build_vlm_critic_messages(panel_p, None, slot=slot, project=proj)
    sys_content = str(msgs[0]["content"])
    assert "Mid-Story Wardrobe Swaps" in sys_content
    assert "Panel Prompt's requested outfit takes precedence" in sys_content


def test_update_cover_typography_updates_scene_header_on_interior_pages() -> None:
    """Calling update_cover_typography(cover_title=...) on a non-cover interior page updates page.scene_header."""
    from panelpress.showrunner import _apply_state_mutation_in_place

    proj = ProjectState(
        slug="interior-header",
        pages=[{"page_number": 1, "template_id": "climax_resolution_spread", "scene_header": "VERY LONG OLD HEADER"}],
    )
    res = _apply_state_mutation_in_place(
        proj,
        "update_cover_typography",
        {"page_number": 1, "cover_title": "THE TWO-VIOLATION INCIDENT", "cover_role": "front"},
    )
    assert res["ok"] is True
    assert proj.pages[0].scene_header == "THE TWO-VIOLATION INCIDENT"


def test_ensure_renders_before_composite_prepends_targeted_slot_for_visual_nitpick_only(
    tmp_path: Path,
) -> None:
    """Targeted visual redraw on an already-rendered slot prepends render_slot ONLY for that slot, while dialogue-only edits skip rendering."""
    from panelpress.models import PanelRender, PlannedAction, StudioConfig
    from panelpress.showrunner import _ensure_renders_before_composite

    class _FakeCfg:
        def load(self):
            return StudioConfig(
                engines=[
                    EngineConfig(
                        id="local-gpu",
                        name="Mac Draw Things",
                        role="image",
                        adapter="draw_things_grpc",
                        endpoint="127.0.0.1:7859",
                        enabled=True,
                    ),
                    EngineConfig(
                        id="local-npu",
                        name="Local NPU",
                        role="both",
                        adapter="tiiny_ai",
                        endpoint="http://127.0.0.1:8080",
                        enabled=True,
                    ),
                ]
            )

        def get_engine(self, eid: str):
            return next((e for e in self.load().engines if e.id == eid), None)

    proj = ProjectState(
        slug="nitpick-slot",
        default_image_engine_id="local-npu",
        pages=[{"page_number": 1, "template_id": "climax_resolution_spread"}],
    )
    for sid in ("s1", "s2", "s3", "s4"):
        slot = proj.pages[0].slots[sid]
        slot.chunks = [f"Hero in {sid}", "tweed coat", "standing", "rainy street"]
        slot.renders = [
            PanelRender(
                render_id=f"ren_{sid}",
                image_path=f"panels/p1_{sid}.png",
                width=512,
                height=512,
                seed=1,
                engine_id="local-npu",
                model="zimage",
            )
        ]

    # Case 1: Visual nitpick on s3 ONLY + "redraw just panel 3 on mac draw things" -> prepends targeted render_slot(s3, engine_id="local-gpu")
    visual_actions = [
        PlannedAction(
            action_id="a1",
            kind="edit_text_prompt",
            target_page=1,
            target_slot_id="s3",
            summary="Updated p1_s3",
            tool_name="update_panel_slot",
            tool_args={"page_number": 1, "slot_id": "s3", "chunks": ["Chronos panicked with sonic screwdriver", "coat", "holding gadget", "wheel boot"]},
        ),
        PlannedAction(
            action_id="a2",
            kind="edit_layout",
            target_page=1,
            summary="Composite B5 page 1",
            tool_name="render_and_composite",
            tool_args={"action": "composite_page", "page_number": 1},
        ),
    ]
    patched_visual = _ensure_renders_before_composite(
        visual_actions,
        user_text="redraw just panel 3 on mac draw things with a glowing green sonic screwdriver!",
        working_project=proj,
        config_manager=_FakeCfg(),
    )
    render_acts = [a for a in patched_visual if (a.tool_args or {}).get("action") == "render_slot"]
    assert len(render_acts) == 1
    assert render_acts[0].target_slot_id == "s3"
    assert render_acts[0].tool_args["slot_id"] == "s3"
    assert render_acts[0].tool_args["engine_id"] == "local-gpu"
    assert render_acts[0].kind == "reroll_render"
    # render_slot MUST appear before composite_page
    assert patched_visual.index(render_acts[0]) < len(patched_visual) - 1

    # Case 2: Dialogue-only edit on s4 (no visual chunk edits) -> ZERO render_slot prepended!
    dialogue_actions = [
        PlannedAction(
            action_id="b1",
            kind="edit_layout",
            target_page=1,
            target_slot_id="s4",
            summary="Updated p1_s4 balloons",
            tool_name="update_panel_slot",
            tool_args={"page_number": 1, "slot_id": "s4", "balloons": [{"speaker": "Hero", "text": "New line!"}]},
        ),
        PlannedAction(
            action_id="b2",
            kind="edit_layout",
            target_page=1,
            summary="Composite B5 page 1",
            tool_name="render_and_composite",
            tool_args={"action": "composite_page", "page_number": 1},
        ),
    ]
    patched_dialogue = _ensure_renders_before_composite(
        dialogue_actions,
        user_text="redo the dialogue on panel 4 and update page 1",
        working_project=proj,
        config_manager=_FakeCfg(),
    )
    assert [a for a in patched_dialogue if (a.tool_args or {}).get("action") == "render_slot"] == []


def test_load_and_unload_tiiny_image_model_preserves_dual_role_default_llm(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Loading/unloading Tiiny image checkpoints with persist_default/clear_default must update extra.default_image_model without overwriting default_model LLM, and must not hijack cast-sheet auto-selection."""
    from panelpress.adapters.base import AdapterRenderRequest
    from panelpress.adapters.registry import EngineRegistry
    from panelpress.adapters.tiiny import TIINY_CHARSHEET_MODEL, TiinyAdapter
    from panelpress.config import ConfigManager
    from panelpress.model_manager import load_engine_model, unload_engine_model
    from panelpress.models import EngineModelLoadRequest, EngineModelUnloadRequest
    from panelpress.sse import SSEBus

    cfg = ConfigManager(tmp_path / "studio.yaml", local_config_path=tmp_path / "studio.local.yaml")
    cfg.upsert_engine(
        EngineConfig(
            id="local-npu",
            name="Local NPU",
            role="both",
            adapter="tiiny_ai",
            endpoint="http://127.0.0.1:8080",
            default_model="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
            enabled=True,
        )
    )
    eng = cfg.get_engine("local-npu")
    assert eng is not None
    reg = EngineRegistry()
    bus = SSEBus()

    load_engine_model(
        eng,
        EngineModelLoadRequest(model="Tongyi-MAI/Z-Image-Turbo", persist_default=True, prewarm=False),
        config_manager=cfg,
        registry=reg,
        sse_bus=bus,
    )
    after_load = cfg.get_engine("local-npu")
    assert after_load is not None
    assert after_load.default_model == "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"
    assert after_load.extra.get("default_image_model") == "Tongyi-MAI/Z-Image-Turbo"

    # Verify cast_* sheet generation with req.model=None still selects CharacterDesignSheet, not extra.default_image_model
    captured: list[str] = []

    def _fake_probe(*_a, **_kw):
        return {
            "up": True,
            "url": "http://127.0.0.1:8080",
            "image_models": [TIINY_CHARSHEET_MODEL, "Tongyi-MAI/Z-Image-Turbo"],
            "charsheet_available": True,
            "zimage_available": True,
        }

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_art_mode(_url, target_model, **_kw):
        captured.append(f"art:{target_model}")
        return _DummyCtx()

    def _fake_generate(*_a, **kw):
        model_id = kw.get("model_id") or kw.get("model") or ""
        out_path = kw.get("out_path") or (tmp_path / "cast_sheet.png")
        captured.append(f"gen:{model_id}")
        Image.new("RGB", (512, 512), (240, 240, 240)).save(out_path)
        return {"ok": True, "path": str(out_path), "model": model_id}

    monkeypatch.setattr("panelpress.adapters.tiiny.discover_tiiny", _fake_probe)
    monkeypatch.setattr("panelpress.adapters.tiiny.tiiny_art_mode", _fake_art_mode)
    monkeypatch.setattr("panelpress.adapters.tiiny.generate_tiiny_image", _fake_generate)

    out_cast = tmp_path / "cast_hero.png"
    res = TiinyAdapter().render_panel(
        after_load,
        AdapterRenderRequest(
            job_id="job_cast_auto",
            project_slug="demo-tiiny",
            render_id="ren_cast_auto",
            slot_id="cast_hero",
            panel_id="cast_hero",
            page_number=1,
            chunks=["Hero", "red scarf", "boots", "studio backdrop"],
            prompt="Hero character sheet",
            width=512,
            height=512,
            out_path=out_cast,
            model=None,
        ),
    )
    assert res.model == TIINY_CHARSHEET_MODEL
    assert f"gen:{TIINY_CHARSHEET_MODEL}" in captured

    # Unloading an image model with clear_default=True clears extra.default_image_model only, preserving LLM default_model
    monkeypatch.setattr(
        "panelpress.model_manager.discover_tiiny",
        lambda *_a, **_kw: {"up": True, "url": "http://127.0.0.1:8080", "running_models": []},
    )
    unload_engine_model(
        after_load,
        EngineModelUnloadRequest(model="Tongyi-MAI/Z-Image-Turbo", clear_default=True),
        config_manager=cfg,
        registry=reg,
        sse_bus=bus,
    )
    after_unload = cfg.get_engine("local-npu")
    assert after_unload is not None
    assert after_unload.default_model == "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"
    assert after_unload.extra.get("default_image_model") is None


def test_parse_valid_norm_rect_overshoot_and_batch_qwen_scale_hint() -> None:
    """Normalized >1.0 edge overshoots must never collapse via img_size pixel division, and small 0..1000 boxes share sibling scale_hint."""
    from panelpress.qa_service import _infer_vlm_bbox_scale_hint, _parse_valid_norm_rect

    # 1. Minor edge overshoot <= 1.02 clamps to 1.0 instead of dividing by 1024px into [0.0007, ...]
    assert _parse_valid_norm_rect([0.75, 0.20, 1.01, 0.45], img_size=(1024, 1024)) == (0.75, 0.2, 1.0, 0.45)
    # Larger invalid normalized overshoot (1.02 < max <= 1.5) returns None rather than dividing by img_size
    assert _parse_valid_norm_rect([0.50, 0.20, 1.25, 0.45], img_size=(1024, 1024)) is None

    # 2. Sibling 0..1000 face box infers scale_hint=1000.0 so a small top-left face (all coords <= 100) divides by 1000, not 100
    parsed_vlm = {
        "face_bboxes": [[20, 15, 95, 98], [640, 110, 860, 370]],
        "speaker_faces": {"Tiny": [20, 15, 95, 98], "Large": [640, 110, 860, 370]},
    }
    hint = _infer_vlm_bbox_scale_hint(parsed_vlm)
    assert hint == 1000.0
    assert _parse_valid_norm_rect([20, 15, 95, 98], img_size=(1024, 1024), scale_hint=hint) == (
        0.02,
        0.015,
        0.095,
        0.098,
    )
    assert _parse_valid_norm_rect([640, 110, 860, 370], img_size=(1024, 1024), scale_hint=hint) == (
        0.64,
        0.11,
        0.86,
        0.37,
    )


def test_ensure_renders_before_composite_unrendered_siblings_empty_visual_args_multipage_and_engine_boundaries() -> None:
    """Verify unrendered siblings aren't dropped, empty optional visual args don't clobber art, multi-page nitpicks work, and engine inference enforces word boundaries."""
    from panelpress.models import PanelRender, PlannedAction, StudioConfig
    from panelpress.showrunner import (
        _ensure_renders_before_composite,
        _infer_requested_engine_from_user_text,
    )

    class _FakeCfg:
        def load(self):
            return StudioConfig(
                engines=[
                    EngineConfig(
                        id="blueprint-local",
                        name="Blueprint Layout Engine",
                        role="image",
                        adapter="blueprint",
                        enabled=True,
                    ),
                    EngineConfig(
                        id="dt",
                        name="Local DT",
                        role="image",
                        adapter="draw_things_grpc",
                        endpoint="127.0.0.1:7859",
                        enabled=True,
                    ),
                    EngineConfig(
                        id="local-gpu",
                        name="Mac Draw Things",
                        role="image",
                        adapter="draw_things_grpc",
                        endpoint="127.0.0.1:7859",
                        enabled=True,
                    ),
                ]
            )

        def get_engine(self, eid: str):
            return next((e for e in self.load().engines if e.id == eid), None)

    # Case E: Word-boundary & non-blueprint priority in engine inference
    assert (
        _infer_requested_engine_from_user_text(
            "redraw the width of the blueprint on mac draw things", _FakeCfg()
        )
        == "local-gpu"
    )

    # Case A: All 4 slots unrendered + s1 edited -> must auto-render slot_id="all" (not drop s2..s4!)
    proj_unrendered = ProjectState(
        slug="unrendered-edit",
        default_image_engine_id="local-gpu",
        pages=[{"page_number": 1, "template_id": "climax_resolution_spread"}],
    )
    for sid in ("s1", "s2", "s3", "s4"):
        proj_unrendered.pages[0].slots[sid].chunks = [f"Hero {sid}", "coat", "action", "street"]
    acts_a = [
        PlannedAction(
            action_id="a1",
            kind="edit_text_prompt",
            target_page=1,
            target_slot_id="s1",
            summary="Update s1",
            tool_name="update_panel_slot",
            tool_args={"page_number": 1, "slot_id": "s1", "chunks": ["Rainy hero s1", "coat", "action", "street"]},
        ),
        PlannedAction(
            action_id="a2",
            kind="edit_layout",
            target_page=1,
            summary="Composite p1",
            tool_name="render_and_composite",
            tool_args={"action": "composite_page", "page_number": 1},
        ),
    ]
    res_a = _ensure_renders_before_composite(
        acts_a,
        user_text="change panel 1 to rainy night then render and composite page 1",
        working_project=proj_unrendered,
        config_manager=_FakeCfg(),
    )
    renders_a = [a for a in res_a if (a.tool_args or {}).get("action") == "render_slot"]
    assert len(renders_a) == 1
    assert renders_a[0].tool_args["slot_id"] == "all"

    # Case B: Partially rendered page (s2, s4 rendered; s1 edited, s3 unrendered) -> renders BOTH s1 and s3, preserving s2 & s4
    for sid in ("s2", "s4"):
        proj_unrendered.pages[0].slots[sid].renders = [
            PanelRender(
                render_id=f"ren_{sid}",
                image_path=f"panels/p1_{sid}.png",
                width=512,
                height=512,
                seed=1,
                engine_id="local-gpu",
                model="qwen",
            )
        ]
    res_b = _ensure_renders_before_composite(
        acts_a,
        user_text="fix panel 1 and render page 1",
        working_project=proj_unrendered,
        config_manager=_FakeCfg(),
    )
    renders_b = [a.tool_args["slot_id"] for a in res_b if (a.tool_args or {}).get("action") == "render_slot"]
    assert renders_b == ["s1", "s3"]

    # Case C: Dialogue-only edit with empty optional visual args -> ZERO render_slot prepended!
    for sid in ("s1", "s3"):
        proj_unrendered.pages[0].slots[sid].renders = [
            PanelRender(
                render_id=f"ren_{sid}",
                image_path=f"panels/p1_{sid}.png",
                width=512,
                height=512,
                seed=1,
                engine_id="local-gpu",
                model="qwen",
            )
        ]
    acts_c = [
        PlannedAction(
            action_id="c1",
            kind="edit_layout",
            target_page=1,
            target_slot_id="s4",
            summary="Edit s4 balloons",
            tool_name="update_panel_slot",
            tool_args={
                "page_number": 1,
                "slot_id": "s4",
                "balloons": [{"speaker": "Hero", "text": "Fresh line!"}],
                "negative_prompt": "",
                "reference_images": [],
                "chunk1_identity": "",
            },
        ),
        PlannedAction(
            action_id="c2",
            kind="edit_layout",
            target_page=1,
            summary="Composite p1",
            tool_name="render_and_composite",
            tool_args={"action": "composite_page", "page_number": 1},
        ),
    ]
    res_c = _ensure_renders_before_composite(
        acts_c,
        user_text="redo the dialogue on panel 4 and update page 1",
        working_project=proj_unrendered,
        config_manager=_FakeCfg(),
    )
    assert [a for a in res_c if (a.tool_args or {}).get("action") == "render_slot"] == []

    # Case D: Multi-page targeted visual nitpick (p1_s2 + p2_s3 + composite_page(all_pages=True))
    proj_multi = ProjectState(
        slug="multi-nitpick",
        default_image_engine_id="local-gpu",
        pages=[
            {"page_number": 1, "template_id": "climax_resolution_spread"},
            {"page_number": 2, "template_id": "climax_resolution_spread"},
        ],
    )
    for pg in proj_multi.pages:
        for sid, sl in pg.slots.items():
            sl.chunks = [f"Hero p{pg.page_number}_{sid}", "coat", "action", "street"]
            sl.renders = [
                PanelRender(
                    render_id=f"ren_p{pg.page_number}_{sid}",
                    image_path=f"panels/p{pg.page_number}_{sid}.png",
                    width=512,
                    height=512,
                    seed=1,
                    engine_id="local-gpu",
                    model="qwen",
                )
            ]
    acts_d = [
        PlannedAction(
            action_id="d1",
            kind="edit_text_prompt",
            target_page=1,
            target_slot_id="s2",
            summary="Edit p1_s2",
            tool_name="update_panel_slot",
            tool_args={"page_number": 1, "slot_id": "s2", "chunks": ["Hero holding umbrella", "coat", "rain", "street"]},
        ),
        PlannedAction(
            action_id="d2",
            kind="edit_text_prompt",
            target_page=2,
            target_slot_id="s3",
            summary="Edit p2_s3",
            tool_name="update_panel_slot",
            tool_args={"page_number": 2, "slot_id": "s3", "shot_scale": "close_up"},
        ),
        PlannedAction(
            action_id="d3",
            kind="edit_layout",
            target_page=1,
            summary="Composite all pages",
            tool_name="render_and_composite",
            tool_args={"action": "composite_page", "all_pages": True},
        ),
    ]
    res_d = _ensure_renders_before_composite(
        acts_d,
        user_text="redraw panel 2 on page 1 and panel 3 on page 2 then re-composite both pages",
        working_project=proj_multi,
        config_manager=_FakeCfg(),
    )
    renders_d = [
        (a.tool_args["page_number"], a.tool_args["slot_id"])
        for a in res_d
        if (a.tool_args or {}).get("action") == "render_slot"
    ]
    assert renders_d == [(1, "s2"), (2, "s3")]
    assert res_d[-1].tool_args.get("action") == "composite_page"












