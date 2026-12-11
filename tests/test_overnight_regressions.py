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
        id="piper-tiiny",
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
    assert captured_models[0] == tiiny.TIINY_QWEN_IMAGE_MODEL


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
        id="piper-tiiny",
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
