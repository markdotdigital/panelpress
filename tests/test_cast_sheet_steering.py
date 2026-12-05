"""Tests for transparent & steerable Cast Bible sheets, preview endpoint, and non-turbo knob guards."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters import drawthings_client, tiiny
from panelpress.adapters.base import AdapterRenderRequest, AdapterRenderResult
from panelpress.app import create_app
from panelpress.models import EngineConfig


def _build_test_app(tmp_path: Path) -> tuple[TestClient, list[AdapterRenderRequest]]:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: dt-mac\n"
        "    name: Mac Draw Things\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    default_model: wai_shuffle_noob_f16.ckpt\n"
        "    enabled: true\n"
        "  - id: npu-box\n"
        "    name: Local Tiiny NPU\n"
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
    captured: list[AdapterRenderRequest] = []

    class _FakeDrawThings:
        adapter_type = "draw_things_grpc"

        def render_panel(
            self, eng: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            captured.append(req)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (240, 240, 240)).save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=eng.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or eng.default_model or "",
            )

    class _FakeTiiny:
        adapter_type = "tiiny_ai"

        def resolve_charsheet_model(self, _eng: EngineConfig) -> str:
            return tiiny.TIINY_CHARSHEET_MODEL

        def render_panel(
            self, eng: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del emit_event
            captured.append(req)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (255, 255, 255)).save(req.out_path)
            return AdapterRenderResult(
                render_id=req.render_id,
                engine_id=eng.id,
                image_path=req.out_path,
                seed=req.seed,
                width=req.width,
                height=req.height,
                model=req.model or "",
            )

    app.state.engine_registry.register_image_adapter("draw_things_grpc", _FakeDrawThings())
    app.state.engine_registry.register_image_adapter("tiiny_ai", _FakeTiiny())
    return TestClient(app), captured


def test_cast_sheet_preview_steering_reference_and_monotonic_seed(tmp_path: Path) -> None:
    client, captured = _build_test_app(tmp_path)

    res_create = client.post(
        "/api/projects",
        json={
            "slug": "jessica-noir",
            "title": "Jessica Noir",
            "default_image_engine_id": "dt-mac",
        },
    )
    assert res_create.status_code == 201, res_create.text

    res_patch = client.patch(
        "/api/projects/jessica-noir",
        json={
            "cast": {
                "jessica_rabbit": {
                    "id": "jessica_rabbit",
                    "name": "Jessica Rabbit",
                    "canonical_hair_lock": "long wavy red hair covering one eye, green eyes",
                    "default_wardrobe": "sparkling red sequined gown",
                    "accessories": "gold clutch purse",
                    "negative_hair_bans": ["blonde hair"],
                    "art_style": "1980s hand-drawn cel animation, film noir lighting",
                    "sheet_layout": "portrait",
                    "sheet_notes": "confident stage stance",
                }
            }
        },
    )
    assert res_patch.status_code == 200, res_patch.text

    # 1. Preview endpoint returns exact compiled prompt, 832x1216 portrait dims, and source_fields
    prev_portrait = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet/preview",
        json={"engine_id": "dt-mac", "model": "wai_shuffle_noob_f16.ckpt"},
    )
    assert prev_portrait.status_code == 200, prev_portrait.text
    p_body = prev_portrait.json()
    assert p_body["width"] == 832
    assert p_body["height"] == 1216
    assert p_body["seed"] == 888201
    assert p_body["source_fields"]["accessories"] == "gold clutch purse"
    assert p_body["source_fields"]["art_style"] == "1980s hand-drawn cel animation, film noir lighting"
    assert "gold clutch purse" in p_body["positive_prompt"]
    assert "1980s hand-drawn cel animation" in p_body["positive_prompt"]
    assert p_body["warnings"] == []

    # 2. Turbo model preview warns about CFG 1.0 & turnaround layout yields 1344x768 without banning turnaround
    prev_turnaround = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet/preview",
        json={
            "engine_id": "dt-mac",
            "model": "qwen_image_2.1_turbo_q8p.ckpt",
            "sheet_layout": "turnaround",
            "member_override": {"accessories": "vintage silver microphone"},
        },
    )
    assert prev_turnaround.status_code == 200, prev_turnaround.text
    t_body = prev_turnaround.json()
    assert t_body["width"] == 1344
    assert t_body["height"] == 768
    assert "vintage silver microphone" in t_body["positive_prompt"]
    assert "rich atmospheric environment" not in t_body["positive_prompt"].lower()
    assert "turnaround" not in t_body["negative_prompt"].lower()
    assert any("cfg 1.0" in w.lower() for w in t_body["warnings"])

    # 3. Selecting Tiiny without model never passes chat LLM default_model; Qwen uses clean sheet prompt
    prev_tiiny_qwen = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet/preview",
        json={
            "engine_id": "npu-box",
            "model": tiiny.TIINY_QWEN_IMAGE_MODEL,
            "sheet_layout": "portrait",
        },
    )
    assert prev_tiiny_qwen.status_code == 200
    tq_body = prev_tiiny_qwen.json()
    assert "comic panel" not in tq_body["positive_prompt"].lower()
    assert "1980s hand-drawn cel animation" in tq_body["positive_prompt"]
    assert any("art mode" in w.lower() for w in tq_body["warnings"])

    prev_tiiny_auto = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet/preview",
        json={"engine_id": "npu-box"},
    )
    assert prev_tiiny_auto.status_code == 200
    assert prev_tiiny_auto.json()["model"] == tiiny.TIINY_CHARSHEET_MODEL

    # 4. Generate first sheet (turnaround on WAI-SHUFFLE-NOOB)
    gen1 = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet",
        json={
            "generate": True,
            "engine_id": "dt-mac",
            "model": "wai_shuffle_noob_f16.ckpt",
            "sheet_layout": "turnaround",
        },
    )
    assert gen1.status_code == 200, gen1.text
    g1_body = gen1.json()
    sheet1_path = g1_body["sheet_path"]
    assert g1_body["width"] == 1344
    assert g1_body["height"] == 768
    assert g1_body["seed"] == 888201
    assert g1_body["cast_member"]["sheet_generation_count"] == 1
    assert "turnaround" not in captured[-1].negative_prompt.lower()

    # 5. Delete sheet1 and re-roll -> seed must NOT revert to 888201!
    del_res = client.delete(
        f"/api/projects/jessica-noir/cast/jessica_rabbit/sheet?image_path={sheet1_path}"
    )
    assert del_res.status_code == 200
    gen2 = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet",
        json={
            "generate": True,
            "engine_id": "dt-mac",
            "model": "wai_shuffle_noob_f16.ckpt",
        },
    )
    assert gen2.status_code == 200, gen2.text
    g2_body = gen2.json()
    assert g2_body["seed"] == 888201 + 97
    assert g2_body["cast_member"]["sheet_generation_count"] == 2
    sheet2_path = g2_body["sheet_path"]

    # 6. 2-stage Refine / Turnaround From Sheet passes reference_images and honors custom_prompt verbatim
    gen_ref = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet",
        json={
            "generate": True,
            "engine_id": "dt-mac",
            "model": "qwen_image_2.1_q8p.ckpt",
            "sheet_layout": "turnaround",
            "reference_image_path": sheet2_path,
            "custom_prompt": "EXACT OVERRIDE PROMPT: keep her green eyes and gold clutch",
        },
    )
    assert gen_ref.status_code == 200, gen_ref.text
    last_req = captured[-1]
    assert last_req.raw_prompt_override is True
    assert last_req.prompt == "EXACT OVERRIDE PROMPT: keep her green eyes and gold clutch"
    assert len(last_req.reference_images) == 1
    assert str(last_req.reference_images[0]).endswith(sheet2_path)

    # 7. Path traversal in reference_image_path is rejected with 400
    bad_ref = client.post(
        "/api/projects/jessica-noir/cast/jessica_rabbit/sheet",
        json={
            "generate": True,
            "engine_id": "dt-mac",
            "reference_image_path": "../secret.png",
        },
    )
    assert bad_ref.status_code == 400


def test_non_turbo_qwen_and_zimage_knobs_not_clamped_and_tiiny_cast_sheet_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    # 1. Non-turbo Qwen Image 2.1 and Z-Image Base keep real CFG and >= 24 steps
    q_base = drawthings_client.normalize_drawthings_knobs(
        model="qwen_image_2.1_q8p.ckpt",
        steps=26,
        cfg_scale=4.5,
    )
    assert q_base["is_qwen21"] is True
    assert q_base["is_qwen21_turbo"] is False
    assert q_base["steps"] == 26
    assert q_base["cfg_scale"] == 4.5
    assert q_base["sampler"] == "DDIM Trailing"

    z_base = drawthings_client.normalize_drawthings_knobs(
        model="z_image_1.0_f16.ckpt",
        steps=30,
        cfg_scale=3.8,
    )
    assert z_base["is_zimage_base"] is True
    assert z_base["is_zimage_turbo"] is False
    assert z_base["steps"] == 30
    assert z_base["cfg_scale"] == 3.8
    assert z_base["sampler"] == "Euler A Trailing"

    # 2. TiinyAdapter Qwen 2.1 cast sheet formats clean reference sheet without comic-panel boilerplate
    captured_prompts: list[str] = []
    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **_kw: {
            "up": True,
            "url": "http://127.0.0.1:18843",
            "qwen_image_available": True,
            "charsheet_available": True,
            "zimage_available": True,
        },
    )

    @tiiny.contextlib.contextmanager
    def _noop_art_mode(*_args, **_kwargs):
        yield

    monkeypatch.setattr(tiiny, "tiiny_art_mode", _noop_art_mode)

    def _fake_gen_tiiny(**kwargs):
        captured_prompts.append(kwargs["prompt"])
        out_p: Path = kwargs["out_path"]
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (kwargs["width"], kwargs["height"]), (255, 255, 255)).save(out_p)
        return {"ok": True, "render_size": [kwargs["width"], kwargs["height"]], "reference_count": 0}

    monkeypatch.setattr(tiiny, "generate_tiiny_image", _fake_gen_tiiny)

    adapter = tiiny.TiinyAdapter()
    eng = EngineConfig(
        id="npu-box",
        name="Local Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:18843",
    )
    adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="job_cs",
            project_slug="jessica-noir",
            page_number=1,
            slot_id="s1",
            panel_id="cast_jessica_rabbit",
            render_id="ren_cs",
            out_path=tmp_path / "sheet.png",
            width=832,
            height=1216,
            chunks=("Jessica Rabbit, red hair", "red sequined gown", "gold clutch", ""),
            model=tiiny.TIINY_QWEN_IMAGE_MODEL,
            art_style="1980s hand-drawn cel animation",
            sheet_layout="portrait",
        ),
    )
    assert len(captured_prompts) == 1
    assert "comic panel" not in captured_prompts[0].lower()
    assert "1980s hand-drawn cel animation" in captured_prompts[0]
    assert "solid white studio background" in captured_prompts[0].lower()


def test_charsheet_kit_classifier_warnings_prompts_and_openpose(tmp_path: Path) -> None:
    from panelpress import charsheet_kit

    probe_inv = {
        "models": [
            {"file": "wai_shuffle_noob_f16.ckpt", "version": "sdxl_base_v0.9"},
            {"file": "qwen_image_2.1_q8p.ckpt", "version": "qwen_image"},
        ],
        "control_nets": [
            {
                "file": "controlnet_xinsir_union_promax_sdxl_1.0_f16.ckpt",
                "name": "Union ProMax",
                "type": "controlnetunion",
                "version": "sdxl_base_v0.9",
            },
            {
                "file": "controlnet_sd15_openpose_f16.ckpt",
                "name": "SD1.5 OpenPose",
                "type": "pose",
                "version": "v1",
            },
        ],
    }

    noob = charsheet_kit.classify_charsheet_model(
        "wai_shuffle_noob_f16.ckpt", "draw_things_grpc", probe_inventory=probe_inv
    )
    assert noob["family"] == "noobai"
    assert noob["sufficiency"] == "recommended"
    assert noob["supports_pose_controlnet"] is True
    assert noob["pose_controlnet_file"] == "controlnet_xinsir_union_promax_sdxl_1.0_f16.ckpt"

    illu = charsheet_kit.classify_charsheet_model(
        "nova_anime_xl_il_v6_q8p.ckpt", "draw_things_grpc"
    )
    assert illu["family"] == "illustrious"
    assert illu["sufficiency"] == "recommended"

    qwen = charsheet_kit.classify_charsheet_model(
        "qwen_image_2.1_q8p.ckpt", "draw_things_grpc", probe_inventory=probe_inv
    )
    assert qwen["family"] == "qwen_image"
    assert qwen["supports_reference"] is True
    assert qwen["sufficiency"] == "recommended"

    kontext = charsheet_kit.classify_charsheet_model("flux_2_klein_9b_q8p.ckpt", "draw_things_grpc")
    assert kontext["family"] == "flux_kontext"
    assert kontext["supports_reference"] is True
    assert kontext["sufficiency"] == "recommended"

    zsheet = charsheet_kit.classify_charsheet_model("CharacterDesignSheet.ckpt", "tiiny_ai")
    assert zsheet["family"] == "zimage_charsheet"
    assert zsheet["sufficiency"] == "limited"

    cloud = charsheet_kit.classify_charsheet_model("gpt-image-1", "openai_image")
    assert cloud["family"] == "cloud_image"
    assert cloud["supports_reference"] is True
    assert cloud["sufficiency"] == "usable"

    bp = charsheet_kit.classify_charsheet_model("blueprint-v1", "blueprint")
    assert bp["family"] == "blueprint"
    assert bp["sufficiency"] == "insufficient"

    unknown = charsheet_kit.classify_charsheet_model(
        "mystery_custom_v1.ckpt", "draw_things_grpc", probe_models=["wai_shuffle_noob_f16.ckpt"]
    )
    assert unknown["family"] == "unknown"
    assert unknown["sufficiency"] == "insufficient"

    # Monochrome art style + explicit colored hair/dress triggers actionable warning
    warns = charsheet_kit.detect_charsheet_warnings(
        capabilities=noob,
        adapter="draw_things_grpc",
        model_name="wai_shuffle_noob_f16.ckpt",
        art_style="Black and white manga ink with screentones",
        canonical_hair_lock="long wavy red hair, green eyes",
        default_wardrobe="crimson sequined gown",
    )
    assert any("style conflict" in w.lower() and "monochrome" in w.lower() for w in warns)

    # Danbooru tags for NoobAI vs structured prose for Qwen/Cloud
    noob_pos, noob_neg = charsheet_kit.craft_charsheet_prompts(
        name="Jessica Rabbit",
        canonical_hair_lock="long wavy red hair covering one eye, green eyes",
        default_wardrobe="red sequined gown",
        accessories="gold clutch",
        negative_hair_bans=["blonde hair"],
        family="noobai",
        sheet_layout="portrait",
        pose_preset="a_pose",
    )
    assert "very awa, masterpiece" in noob_pos
    assert "1girl, solo" in noob_pos
    assert "a-pose" in noob_pos
    assert "blonde hair" in noob_neg
    assert "simple background" not in noob_neg.lower()
    assert "transparent background" not in noob_neg.lower()

    qwen_pos, _ = charsheet_kit.craft_charsheet_prompts(
        name="Jessica Rabbit",
        canonical_hair_lock="long wavy red hair covering one eye",
        default_wardrobe="red sequined gown",
        family="qwen_image",
        sheet_layout="turnaround",
        pose_preset="a_pose",
    )
    assert "Display strictly 3 full-body views arranged horizontally" in qwen_pos
    assert "NO floating heads" in qwen_pos

    z_clean = tiiny.adapt_chunks_to_zimage_prompt(
        ["Jessica Rabbit, red hair", "red sequined gown", "gold clutch", ""],
        mode="character_sheet",
        character_name="Jessica Rabbit",
        art_style="1980s cel animation",
    )
    assert "strictly 3 consistent full-body views" in z_clean.lower()
    assert "no color palette swatches" in z_clean.lower()
    assert "no floating heads" in z_clean.lower()

    # OpenPose guide draws non-empty RGB skeletons for both layouts
    p_pose = charsheet_kit.render_openpose_sheet_guide(
        tmp_path / "pose_portrait.png", width=832, height=1216, layout="portrait", pose_preset="a_pose"
    )
    t_pose = charsheet_kit.render_openpose_sheet_guide(
        tmp_path / "pose_turn.png", width=1344, height=768, layout="turnaround", pose_preset="a_pose"
    )
    with Image.open(p_pose) as im_p:
        assert im_p.size == (832, 1216)
        assert im_p.getbbox() is not None
    with Image.open(t_pose) as im_t:
        assert im_t.size == (1344, 768)
        assert im_t.getbbox() is not None


def test_openai_image_adapter_probe_and_reference_generation(monkeypatch, tmp_path: Path) -> None:
    import base64
    import io
    import json

    from panelpress.adapters.openai_image import OpenAIImageAdapter

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (180, 40, 60)).save(buf, format="PNG")
    out_png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    ref_file = tmp_path / "hero.png"
    Image.new("RGB", (64, 64), (30, 120, 200)).save(ref_file)

    requests_seen: list[dict[str, object]] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, object]):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=0):
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        requests_seen.append({"url": req.full_url, "headers": headers, "body": body})
        if req.full_url.endswith("/models"):
            return _FakeResp({"data": [{"id": "flux-kontext-pro"}, {"id": "gpt-image-1"}]})
        return _FakeResp({"data": [{"b64_json": out_png_b64}]})

    monkeypatch.setenv("TEST_CLOUD_IMAGE_KEY", "sk-test-token")
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    adapter = OpenAIImageAdapter()
    eng = EngineConfig(
        id="cloud-img",
        name="Cloud Image Endpoint",
        role="image",
        adapter="openai_image",
        endpoint="https://cloud.example.invalid/v1",
        default_model="flux-kontext-pro",
        api_key_env="TEST_CLOUD_IMAGE_KEY",
    )

    probe = adapter.probe(eng)
    assert probe.status == "online"
    assert probe.models == ["flux-kontext-pro", "gpt-image-1"]
    assert requests_seen[0]["headers"]["authorization"] == "Bearer sk-test-token"

    out_path = tmp_path / "cloud_out.png"
    res = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="job_cloud",
            project_slug="jessica-noir",
            page_number=1,
            slot_id="s1",
            panel_id="cast_jessica",
            render_id="ren_cloud",
            out_path=out_path,
            width=832,
            height=1216,
            chunks=("Jessica Rabbit", "red gown", "", ""),
            model="flux-kontext-pro",
            reference_images=(ref_file,),
            prompt="Full body side view matching reference.",
            raw_prompt_override=True,
        ),
    )
    assert res.image_path == out_path
    assert out_path.exists()
    gen_body = requests_seen[1]["body"]
    assert isinstance(gen_body, dict)
    assert gen_body["model"] == "flux-kontext-pro"
    assert isinstance(gen_body["images"], list) and len(gen_body["images"]) == 1
    assert str(gen_body["images"][0]).startswith("data:image/png;base64,")


def test_stitched_3view_turnaround_endpoint_and_override(tmp_path: Path) -> None:
    client, captured = _build_test_app(tmp_path)

    res_create = client.post(
        "/api/projects",
        json={
            "slug": "noir-turnaround",
            "title": "Noir Turnaround",
            "default_image_engine_id": "dt-mac",
        },
    )
    assert res_create.status_code == 201, res_create.text
    res_patch = client.patch(
        "/api/projects/noir-turnaround",
        json={
            "cast": {
                "jessica_rabbit": {
                    "id": "jessica_rabbit",
                    "name": "Jessica Rabbit",
                    "canonical_hair_lock": "long wavy red hair covering one eye, green eyes",
                    "default_wardrobe": "sparkling red sequined gown",
                    "accessories": "long purple gloves",
                    "art_style": "1980s hand-drawn cel animation",
                }
            }
        },
    )
    assert res_patch.status_code == 200, res_patch.text

    # 1. Attempting 2-stage turnaround before any Hero Front sheet exists fails with HTTP 400
    res_no_hero = client.post(
        "/api/projects/noir-turnaround/cast/jessica_rabbit/sheet/turnaround",
        json={"engine_id": "dt-mac", "model": "qwen_image_2.1_q8p.ckpt"},
    )
    assert res_no_hero.status_code == 400

    # Generate Hero Front sheet first
    res_hero = client.post(
        "/api/projects/noir-turnaround/cast/jessica_rabbit/sheet",
        json={
            "generate": True,
            "engine_id": "dt-mac",
            "model": "wai_shuffle_noob_f16.ckpt",
            "sheet_layout": "portrait",
        },
    )
    assert res_hero.status_code == 200, res_hero.text

    # 2. Attempting 2-stage turnaround on blueprint without override fails with HTTP 400
    res_bad = client.post(
        "/api/projects/noir-turnaround/cast/jessica_rabbit/sheet/turnaround",
        json={"engine_id": "blueprint-local"},
    )
    assert res_bad.status_code == 400

    # 3. Override allows running even on blueprint engine when explicitly requested
    res_override = client.post(
        "/api/projects/noir-turnaround/cast/jessica_rabbit/sheet/turnaround",
        json={"engine_id": "blueprint-local", "allow_insufficient_override": True},
    )
    assert res_override.status_code == 200, res_override.text

    # 4. Full 2-stage flow with qwen_image renders Side + Back from Hero Front -> 1920x1024 PNG
    captured.clear()
    res_ok = client.post(
        "/api/projects/noir-turnaround/cast/jessica_rabbit/sheet/turnaround",
        json={
            "engine_id": "dt-mac",
            "model": "qwen_image_2.1_q8p.ckpt",
            "pose_preset": "a_pose",
        },
    )
    assert res_ok.status_code == 200, res_ok.text
    body = res_ok.json()
    assert body["width"] == 1920
    assert body["height"] == 1024
    assert len(body["views"]) == 3
    assert len(captured) == 2  # side ref-locked + back ref-locked
    assert len(captured[0].reference_images) == 1
    assert len(captured[1].reference_images) == 1
    stitched_file = tmp_path / "projects" / "noir-turnaround" / body["sheet_path"]
    assert stitched_file.exists()
    with Image.open(stitched_file) as im:
        assert im.size == (1920, 1024)
    assert body["cast_member"]["variant_sheets"].get("turnaround_views") == body["views"]


def test_stitch_turnaround_sheet_normalizes_offwhite_studio_borders(tmp_path: Path) -> None:
    from PIL import ImageDraw

    from panelpress.charsheet_kit import stitch_turnaround_sheet

    views = []
    for name in ("front.png", "side.png", "back.png"):
        im = Image.new("RGB", (320, 480), (246, 246, 246))
        draw = ImageDraw.Draw(im)
        draw.rectangle([90, 90, 230, 390], fill=(190, 30, 30))
        # Interior off-white highlight enclosed inside figure must stay intact
        draw.rectangle([140, 140, 170, 170], fill=(247, 247, 247))
        p = tmp_path / name
        im.save(p)
        views.append(p)

    out_p = tmp_path / "stitched.png"
    stitch_turnaround_sheet(
        views[0], views[1], views[2], out_p, character_name="Jessica Rabbit", canvas_size=(1920, 1024)
    )
    with Image.open(out_p) as res:
        assert res.size == (1920, 1024)
        # Edge inside the middle ("SIDE") column must be pure #ffffff, not (246,246,246)
        assert res.getpixel((700, 120)) == (255, 255, 255)
        # Center of Side figure should retain crimson color (not blown out)
        side_center = res.getpixel((960, 420))
        assert side_center[0] > 150 and side_center[1] < 80
        # Enclosed off-white highlight inside figure stays ~247, not erased by flood-fill
        inner_hi = res.getpixel((955, 360))
        assert inner_hi[0] >= 240 and inner_hi != (255, 255, 255)
