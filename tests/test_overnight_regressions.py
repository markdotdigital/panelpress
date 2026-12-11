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
            "url": "http://127.0.0.1:18843",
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
        endpoint="http://127.0.0.1:18843",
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
            "url": "http://127.0.0.1:18843",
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
        endpoint="http://127.0.0.1:18843",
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
        "    endpoint: http://127.0.0.1:18843\n"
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
        "    endpoint: http://127.0.0.1:18843\n"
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
            "url": "http://127.0.0.1:18843",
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
        endpoint="http://127.0.0.1:18843",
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
        "    endpoint: http://127.0.0.1:18843\n"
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
            "url": "http://127.0.0.1:18843",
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
        endpoint="http://127.0.0.1:18843",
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
            "url": "http://127.0.0.1:18843",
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
        endpoint="http://127.0.0.1:18843",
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
