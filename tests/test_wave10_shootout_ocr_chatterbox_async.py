"""Wave 10 verification suite:
- 27 styles (+woodcut_linocut_noir, +claymation_stopmotion), 12 print finishes, 20 borders, 28 templates (61 aliases)
- DreamShaper XL v2.1 Turbo & Hyper SDXL 8-Step / Expression Slider LoRA registry & knob guards
- Deep Chatterbox expressive voice routing (per-character engine, exaggeration, cfg_weight, cache keys)
- Self-healing Tiiny PP-OCRv6 baked-text auto-polish (Directive-5 targeted inpaint + reroll fallback)
- Async Motion Comic MP4 export with progress streaming, SSE events, cancellation & animated title-card intro
- Interactive A/B Style & Model Shootout Lab (sync/async REST, non-destructive rollback, 1-click promote, MCP #63-#64)
"""

from __future__ import annotations

import io
import json
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.cloud_tts import (
    OpenAITTSAdapter,
    compute_chatterbox_expressive_params,
    is_chatterbox_compat_engine,
)
from panelpress.adapters.drawthings_client import normalize_drawthings_knobs
from panelpress.adapters.drawthings_grpc import PACK_MODEL_SPECS
from panelpress.app import create_app
from panelpress.audio_service import (
    audio_cache_key,
    build_playback_script,
    export_audio_drama_mix,
)
from panelpress.compositor.koma import apply_style_print_finish, render_koma_page
from panelpress.mcp_server import MCP_TOOLS
from panelpress.model_registry import recommend_models
from panelpress.models import (
    Balloon,
    EngineConfig,
    PageChromeConfig,
    PanelRender,
    SfxItem,
    VlmQaReport,
)
from panelpress.page_critic import (
    audit_composited_page,
    build_ocr_erase_mask_png,
    classify_polish_issue,
)
from panelpress.style_presets import GENRE_STYLE_PRESETS, resolve_style_preset
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W, TEMPLATE_ALIASES, resolve_template_id


def _make_panel(path: Path, color: tuple[int, int, int] = (54, 88, 128)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (640, 640), color=color)
    draw = ImageDraw.Draw(im)
    draw.rectangle([70, 80, 570, 550], fill=(210, 170, 130), outline=(22, 22, 28), width=6)
    draw.ellipse([210, 150, 430, 380], fill=(242, 208, 180), outline=(20, 20, 24), width=4)
    im.save(path, "PNG")
    im.close()
    return path


def _make_wav_bytes(duration_sec: float = 0.25, sr: int = 24000) -> bytes:
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (np.sin(2.0 * np.pi * 220.0 * t) * 0.25 * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())
    return buf.getvalue()


def _make_app(tmp_path: Path, extra_engines_yaml: str = "") -> tuple[TestClient, Any]:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "version: 1\nengines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        + extra_engines_yaml,
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app), app


# ---------------------------------------------------------------------------
# 1. Styles (27), Print Finishes (12), Borders (20), Templates (28, 61 aliases)
# ---------------------------------------------------------------------------


def test_wave10_styles_finishes_borders_and_templates(tmp_path: Path) -> None:
    assert len(GENRE_STYLE_PRESETS) == 31
    assert len(KOMA_TEMPLATES) == 32
    assert len(TEMPLATE_ALIASES) == 73

    wc = resolve_style_preset("linocut")
    cl = resolve_style_preset("claymation")
    assert wc is not None and wc["id"] == "woodcut_linocut_noir"
    assert wc["page_chrome"]["border_style"] == "woodcut_carved"
    assert wc["page_chrome"]["print_finish"] == "woodcut_relief"
    assert cl is not None and cl["id"] == "claymation_stopmotion"
    assert cl["page_chrome"]["border_style"] == "clay_diorama"
    assert cl["page_chrome"]["print_finish"] == "miniature_tiltshift"

    src = Image.new("RGB", (256, 256), color=(140, 120, 100))
    draw = ImageDraw.Draw(src)
    draw.rectangle([40, 40, 216, 216], fill=(235, 225, 210))
    draw.ellipse([90, 90, 166, 166], fill=(25, 22, 20))
    wood = apply_style_print_finish(src, "woodcut_relief", seed_key="wc1")
    clay = apply_style_print_finish(src, "miniature_tiltshift", seed_key="cl1")
    assert wood.size == src.size and wood.mode == "RGB"
    assert clay.size == src.size and clay.mode == "RGB"
    # Woodcut relief dramatically stretches luminance contrast between ink and warm rag paper
    w_arr = np.asarray(wood, dtype=np.float32)
    assert float(w_arr.std()) > 45.0
    src.close()
    wood.close()
    clay.close()

    assert resolve_template_id("reveal_triptych") == "dramatic_reveal_triptych_3panel"
    assert resolve_template_id("kinetic_shatter") == "kinetic_shatter_6panel"

    panel_png = _make_panel(tmp_path / "sample.png")
    for tpl_id, border_style, finish in (
        ("dramatic_reveal_triptych_3panel", "woodcut_carved", "woodcut_relief"),
        ("kinetic_shatter_6panel", "clay_diorama", "miniature_tiltshift"),
    ):
        meta = KOMA_TEMPLATES[tpl_id]
        for s in meta["slots"]:
            nw, nh = s["native_size"]
            assert nw >= 512 and nh >= 512 and nw % 64 == 0 and nh % 64 == 0
            x0, y0, x1, y1 = s["bbox"]
            assert 0 <= x0 < x1 <= PAGE_W and 0 <= y0 < y1 <= PAGE_H
        out_png = tmp_path / f"{tpl_id}.png"
        render_koma_page(
            {
                "page_number": 1,
                "template_id": tpl_id,
                "scene_header": "WAVE 10 LAYOUT",
                "panels": [
                    {"panel_id": f"p1_{sid}", "image_path": str(panel_png)}
                    for sid in meta["slot_ids"]
                ],
            },
            out_png,
            comic_title="WAVE 10 TEST",
            page_chrome=PageChromeConfig(border_style=border_style, print_finish=finish),
        )
        with Image.open(out_png) as rendered:
            assert rendered.size == (PAGE_W, PAGE_H)
            assert rendered.mode == "RGB"


# ---------------------------------------------------------------------------
# 2. Newly Downloaded Draw Things Models & Knob Guards
# ---------------------------------------------------------------------------


def test_wave10_new_models_specs_knobs_and_recommendations() -> None:
    assert "dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt" in PACK_MODEL_SPECS["models"]
    for lf in (
        "hyper_sdxl_8_step_lora_f16.ckpt",
        "smiling_slider_lora_f16.ckpt",
        "surprised_look_slider_lora_f16.ckpt",
        "age_slider_lora_f16.ckpt",
    ):
        assert lf in PACK_MODEL_SPECS["loras"]

    ds_knobs = normalize_drawthings_knobs(model="dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt")
    assert ds_knobs["steps"] == 8
    assert ds_knobs["cfg_scale"] == pytest.approx(2.0)
    assert ds_knobs["sampler"] == "DPM++ SDE Karras"

    hyper_knobs = normalize_drawthings_knobs(
        model="nova_anime_xl_f16.ckpt",
        loras=[{"file": "hyper_sdxl_8_step_lora_f16.ckpt", "weight": 0.9}],
    )
    assert hyper_knobs["steps"] == 8
    assert hyper_knobs["cfg_scale"] == pytest.approx(1.5)
    assert hyper_knobs["sampler"] == "Euler A Trailing"

    recs = recommend_models(
        genre="stained_glass_gothic",
        runtime="draw_things_grpc",
        installed_models=["dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt", "flux_3_klein_q8p.ckpt"],
        include_uninstalled=False,
    )
    assert recs and recs[0].spec_id == "dreamshaper_xl_v2_1_turbo"

    # Empirically benchmarked RunPod A40 checkpoints resolve cleanly for cloud runtimes
    cloud_wc = recommend_models(
        genre="woodcut_linocut_noir",
        runtime="runpod_serverless",
        installed_models=["playgroundai/playground-v2.5-1024px-aesthetic"],
        include_uninstalled=False,
    )
    assert cloud_wc and cloud_wc[0].spec_id == "playground_v2_5"

    cloud_bp = recommend_models(
        genre="blueprint_cyber_manual",
        runtime="runpod_serverless",
        installed_models=["PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"],
        include_uninstalled=False,
    )
    assert cloud_bp and cloud_bp[0].spec_id == "pixart_sigma_1024"


# ---------------------------------------------------------------------------
# 3. Expressive Character Voices (Chatterbox + Per-Character Engine Routing)
# ---------------------------------------------------------------------------


def test_chatterbox_expressive_params_and_per_character_engine_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cb_eng = EngineConfig(
        id="local-chatterbox",
        name="Local Chatterbox TTS",
        role="tts",
        adapter="openai_tts",
        endpoint="http://127.0.0.1:5050/v1",
        default_model="chatterbox",
        enabled=True,
    )
    kk_eng = EngineConfig(
        id="local-kokoro",
        name="Local Kokoro TTS",
        role="tts",
        adapter="openai_tts",
        endpoint="http://127.0.0.1:5050/v1",
        default_model="kokoro",
        enabled=True,
    )
    assert is_chatterbox_compat_engine(cb_eng) is True
    assert is_chatterbox_compat_engine(kk_eng) is False

    exg_shout, cfg_shout = compute_chatterbox_expressive_params("shout", base_exaggeration=0.8, base_cfg_weight=0.5)
    exg_whisp, cfg_whisp = compute_chatterbox_expressive_params("whisper", base_exaggeration=0.5, base_cfg_weight=0.5)
    assert exg_shout > 1.1 and cfg_shout < 0.5
    assert exg_whisp < 0.4 and cfg_whisp > 0.55

    # Cache keys differentiate non-default exaggeration/cfg_weight while keeping default compatible
    k_default = audio_cache_key("chatterbox:warm", "inst", "Hello", "speech", speed=1.0)
    k_default_explicit = audio_cache_key(
        "chatterbox:warm", "inst", "Hello", "speech", speed=1.0, exaggeration=0.5, cfg_weight=0.5
    )
    k_dramatic = audio_cache_key(
        "chatterbox:warm", "inst", "Hello", "speech", speed=1.0, exaggeration=1.25, cfg_weight=0.35
    )
    assert k_default == k_default_explicit
    assert k_dramatic != k_default

    # Verify OpenAITTSAdapter forwards exaggeration & cfg_weight for Chatterbox only
    captured_payloads: list[dict[str, Any]] = []
    wav_sample = _make_wav_bytes(0.25)

    class _FakeResp:
        status = 200
        def __enter__(self) -> _FakeResp:
            return self
        def __exit__(self, *a: Any) -> None:
            pass
        def read(self) -> bytes:
            return wav_sample

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        if req.data:
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    adapter = OpenAITTSAdapter()
    cb_res = adapter.synthesize_speech(
        cb_eng,
        "Hold the gate!",
        style="shout",
        exaggeration=0.9,
        cfg_weight=0.45,
    )
    assert cb_res["exaggeration"] == pytest.approx(1.35)
    assert cb_res["cfg_weight"] == pytest.approx(0.35)
    assert captured_payloads[-1]["exaggeration"] == pytest.approx(1.35)
    assert captured_payloads[-1]["cfg_weight"] == pytest.approx(0.35)

    adapter.synthesize_speech(kk_eng, "Right behind you.", style="speech", exaggeration=1.2)
    assert "exaggeration" not in captured_payloads[-1]

    # Mixed-cast per-character engine routing in playback script & audio drama mix
    extra_yaml = (
        "  - id: local-kokoro\n"
        "    name: Local Kokoro\n"
        "    role: tts\n"
        "    adapter: openai_tts\n"
        "    endpoint: http://127.0.0.1:5050/v1\n"
        "    default_model: kokoro\n"
        "    enabled: true\n"
        "  - id: local-chatterbox\n"
        "    name: Local Chatterbox\n"
        "    role: tts\n"
        "    adapter: openai_tts\n"
        "    endpoint: http://127.0.0.1:5050/v1\n"
        "    default_model: chatterbox\n"
        "    enabled: true\n"
    )
    client, app = _make_app(tmp_path, extra_yaml)
    assert client.post("/api/projects", json={"slug": "cast-voice-mix", "title": "Voice Mix", "page_count": 1}).status_code == 201
    # Verify PUT /api/projects/{slug}/cast/{profile_id} persists all voice fields (regression guard)
    put_resp = client.put(
        "/api/projects/cast-voice-mix/cast/lead",
        json={
            "name": "Seraphina",
            "voice_description": "Commanding dramatic alto",
            "voice_id": "warm",
            "voice_speed": 0.94,
            "voice_engine_id": "local-chatterbox",
            "voice_exaggeration": 1.15,
            "voice_cfg_weight": 0.4,
        },
    )
    assert put_resp.status_code == 200
    cm = put_resp.json()["cast_member"]
    assert cm["voice_engine_id"] == "local-chatterbox"
    assert cm["voice_id"] == "warm"
    assert cm["voice_speed"] == pytest.approx(0.94)
    assert cm["voice_exaggeration"] == pytest.approx(1.15)
    assert cm["voice_cfg_weight"] == pytest.approx(0.4)

    put_aide = client.put(
        "/api/projects/cast-voice-mix/cast/aide",
        json={
            "name": "Gideon",
            "voice_description": "Steady young tenor",
            "voice_id": "am_michael",
        },
    )
    assert put_aide.status_code == 200

    store = app.state.project_store
    proj = store.get_project("cast-voice-mix")
    proj.default_tts_engine_id = "local-kokoro"
    proj.pages[0].slots["s1"].balloons = [
        Balloon(speaker="Seraphina", text="Light the beacons!", style="shout"),
        Balloon(speaker="Gideon", text="Acknowledged, captain.", style="speech"),
    ]
    store.save_project(proj)

    # Probe both mock engines as online
    for eid, mdl in (("local-kokoro", "kokoro"), ("local-chatterbox", "chatterbox")):
        eng = app.state.config_manager.get_engine(eid)
        app.state.engine_registry._probe_cache[eid] = type(
            "_P",
            (),
            {"online": True, "status": "online", "active_model": mdl, "models": [mdl], "details": {"voices": ["warm", "am_michael"]}, "inventory": {}},
        )()
        assert eng is not None

    # Voice preview via cast_id routes to per-character voice_engine_id ("local-chatterbox")
    captured_payloads.clear()
    vp = client.post(
        "/api/projects/cast-voice-mix/playback/voice-preview",
        json={"cast_id": "lead", "text": "Light the beacons!"},
    )
    assert vp.status_code == 200
    assert vp.json()["engine_id"] == "local-chatterbox"
    assert captured_payloads and captured_payloads[-1]["model"] == "chatterbox"
    assert captured_payloads[-1]["exaggeration"] == pytest.approx(1.15)
    assert captured_payloads[-1]["cfg_weight"] == pytest.approx(0.4)

    script = build_playback_script(
        proj,
        store.project_dir("cast-voice-mix"),
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        requested_engine_id=proj.default_tts_engine_id,
    )
    by_speaker = {b["speaker"]: b for b in script["beats"] if b["kind"] == "balloon"}
    assert by_speaker["Seraphina"]["voice_engine_id"] == "local-chatterbox"
    assert by_speaker["Seraphina"]["voice_exaggeration"] == pytest.approx(1.15)
    assert by_speaker["Gideon"]["voice_engine_id"] == "local-kokoro"

    captured_payloads.clear()
    mix = export_audio_drama_mix(
        slug="cast-voice-mix",
        project_store=store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        synthesize_missing=True,
        stereo=True,
    )
    assert mix["ok"] is True
    assert mix["spoken_count"] == 2
    models_called = [p["model"] for p in captured_payloads]
    assert "chatterbox" in models_called and "kokoro" in models_called


# ---------------------------------------------------------------------------
# 4. Tiiny PP-OCRv6 Self-Healing Auto-Polish (Targeted Inpaint + Reroll Fallback)
# ---------------------------------------------------------------------------


def test_ocr_erase_mask_and_auto_polish_self_healing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel_img = _make_panel(tmp_path / "panel_ocr.png")

    # Compact bottom subtitle box -> Directive-5 compliant mask, inpaint_viable=True
    mask_out = tmp_path / "mask_sub.png"
    meta_sub = build_ocr_erase_mask_png(panel_img, [(0.15, 0.86, 0.85, 0.94)], mask_out)
    assert meta_sub["width"] == 640 and meta_sub["height"] == 640
    assert meta_sub["active_pixels"] >= 100
    assert meta_sub["inpaint_viable"] is True
    assert mask_out.is_file()

    # Huge overlay box -> inpaint_viable=False (triggers clean reroll fallback)
    meta_huge = build_ocr_erase_mask_png(panel_img, [(0.05, 0.05, 0.95, 0.95)], tmp_path / "mask_huge.png")
    assert meta_huge["inpaint_viable"] is False

    # Empty boxes -> explicit ValueError (no assert)
    with pytest.raises(ValueError):
        build_ocr_erase_mask_png(panel_img, [], tmp_path / "mask_empty.png")

    # End-to-end auto-polish with heal_ocr_baked_text=True
    client, app = _make_app(tmp_path)
    assert client.post("/api/projects", json={"slug": "ocr-heal", "title": "OCR Heal", "page_count": 1}).status_code == 201
    store = app.state.project_store
    pdir = store.project_dir("ocr-heal")
    _make_panel(pdir / "panels" / "p1_s1.png")

    proj = store.get_project("ocr-heal")
    s1 = proj.pages[0].slots["s1"]
    s1.chunks = ["Hero in cathedral", "cloak", "standing silent", "stained glass comic"]
    s1.renders = [
        PanelRender(
            render_id="ren_sub01",
            image_path="panels/p1_s1.png",
            width=640,
            height=640,
            seed=42,
            engine_id="blueprint-local",
            model="nova_anime_xl_f16.ckpt",
            qa_report=VlmQaReport(
                passed=False,
                score=54,
                width=640,
                height=640,
                ocr_baked_text_detected=True,
                ocr_detected_texts=["FAKE SUBTITLE"],
                ocr_boxes=[(0.18, 0.87, 0.82, 0.94)],
                ocr_model="PaddlePaddle/PP-OCRv6-Medium",
                defects=["baked_subtitle_ocr"],
            ),
        )
    ]
    s1.active_render_id = "ren_sub01"
    store.save_project(proj)

    # Page critic surfaces baked_subtitle_ocr issue directly
    comp_out = pdir / "pages" / "page_001.png"
    meta_out: dict[str, Any] = {}
    render_koma_page(proj.pages[0], comp_out, comic_title=proj.title, project_root=pdir, metadata_out=meta_out)
    critic_rep = audit_composited_page(proj.pages[0], comp_out, meta_out, project=proj, project_dir=pdir, use_vlm=False)
    ocr_issues = [i for i in critic_rep.issues if i.code == "baked_subtitle_ocr"]
    assert len(ocr_issues) == 1
    assert classify_polish_issue(ocr_issues[0]) == "baked_text_ocr"

    # Mock clean OCR after targeted inpaint
    monkeypatch.setattr(
        "panelpress.qa_service._run_panel_ocr_audit",
        lambda **kw: {"ran": True, "has_bottom_subtitle": False, "has_baked_text": False, "detected_texts": [], "boxes": [], "ocr_model": "PP-OCRv6"},
    )
    r_polish = client.post(
        "/api/projects/ocr-heal/pages/1/auto-polish",
        json={"heal_ocr_baked_text": True, "save_snapshot": True, "use_vlm": False},
    )
    assert r_polish.status_code == 200, r_polish.text
    pbody = r_polish.json()
    assert pbody["ok"] is True
    assert pbody["snapshot_id"] is not None
    actions = [f.get("action") for f in pbody["fixes_applied"]]
    assert "heal_baked_text_inpaint" in actions
    assert pbody["after_score"] >= pbody["before_score"]


# ---------------------------------------------------------------------------
# 5. Async Motion Comic MP4 Export + Progress Streaming + Animated Title Card
# ---------------------------------------------------------------------------


def test_async_motion_comic_mp4_with_title_card_and_sse(tmp_path: Path) -> None:
    client, app = _make_app(tmp_path)
    assert client.post(
        "/api/projects",
        json={"slug": "async-vid", "title": "The Rose Window", "subtitle": "A Stained-Glass Tale", "page_count": 1},
    ).status_code == 201
    store = app.state.project_store
    pdir = store.project_dir("async-vid")
    _make_panel(pdir / "panels" / "p1_s1.png")
    proj = store.get_project("async-vid")
    proj.pages[0].slots["s1"].balloons = [Balloon(speaker="Vigil", text="Dawn breaks through crimson glass.")]
    proj.pages[0].slots["s1"].sfx = [SfxItem(text="CHIME!")]
    store.save_project(proj)

    r_start = client.post(
        "/api/projects/async-vid/export/video",
        json={
            "aspect_ratio": "landscape",
            "fps": 12,
            "include_title_card": True,
            "title_card_sec": 1.5,
            "burn_subtitles": True,
            "synthesize_missing": False,
            "async_mode": True,
        },
    )
    assert r_start.status_code == 202, r_start.text
    qdata = r_start.json()
    job_id = qdata["job_id"]
    assert job_id.startswith("vjob_")

    deadline = time.monotonic() + 45.0
    final_job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r_poll = client.get(f"/api/jobs/{job_id}")
        assert r_poll.status_code == 200
        final_job = r_poll.json()
        if final_job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.15)

    assert final_job.get("status") == "completed", final_job
    assert final_job.get("progress_pct") == 100.0
    res = final_job["result"]
    assert res["include_title_card"] is True
    assert res["title_card_sec"] == pytest.approx(1.5)
    assert res["duration_sec"] > 2.5
    assert (pdir / res["video_path"]).is_file()

    # Verify SSE channel emitted progress and completion events
    evs = app.state.sse_bus.channel("async-vid").buffered_events()
    ev_types = [e.event for e in evs]
    assert "video.export.progress" in ev_types
    assert "video.export.completed" in ev_types


# ---------------------------------------------------------------------------
# 6. Interactive A/B Style & Model Shootout Lab (REST + Async + Promote + MCP)
# ---------------------------------------------------------------------------


def test_ab_style_model_shootout_lab_and_mcp_tools(tmp_path: Path) -> None:
    assert len(MCP_TOOLS) == 70
    tool_names = {t["name"] for t in MCP_TOOLS}
    assert "run_slot_shootout" in tool_names
    assert "promote_shootout_winner" in tool_names

    client, app = _make_app(tmp_path)
    assert client.post("/api/projects", json={"slug": "shootout-demo", "title": "Shootout Demo", "page_count": 1}).status_code == 201
    store = app.state.project_store
    proj = store.get_project("shootout-demo")
    proj.style_preset = "color_shonen"
    proj.pages[0].slots["s1"].chunks = ["Armored knight in cathedral", "cobalt cape", "dramatic light", "graphic novel"]
    store.save_project(proj)

    # Validation edge case: < 2 candidates -> 422
    r_bad = client.post(
        "/api/projects/shootout-demo/slots/s1/shootout",
        json={"candidates": [{"label": "Only One", "style_preset": "stained_glass_gothic"}]},
    )
    assert r_bad.status_code == 422

    # Sync 3-way shootout on blueprint-local (fast deterministic E2E)
    r_sh = client.post(
        "/api/projects/shootout-demo/slots/s1/shootout",
        json={
            "page_number": 1,
            "shared_seed": 7777,
            "run_qa": True,
            "candidates": [
                {"label": "Stained Glass", "style_preset": "stained_glass_gothic", "engine_id": "blueprint-local"},
                {"label": "Cyanotype", "style_preset": "blueprint_cyber_manual", "engine_id": "blueprint-local"},
                {"label": "Woodcut", "style_preset": "woodcut_linocut_noir", "engine_id": "blueprint-local"},
            ],
        },
    )
    assert r_sh.status_code == 200, r_sh.text
    sbody = r_sh.json()
    assert sbody["ok"] is True
    assert sbody["shared_seed"] == 7777
    assert sbody["candidate_count"] == 3
    assert sbody["succeeded_count"] == 3
    assert sbody["recommended_winner_render_id"] is not None
    assert [c["style_preset"] for c in sbody["candidates"]] == [
        "stained_glass_gothic",
        "blueprint_cyber_manual",
        "woodcut_linocut_noir",
    ]
    # Non-destructive check: original project style was restored!
    after_proj = store.get_project("shootout-demo")
    assert after_proj.style_preset == "color_shonen"
    assert len(after_proj.pages[0].slots["s1"].renders) == 3

    # 1-click promote candidate #2 (Cyanotype) AND apply its style to the whole project
    winner_rid = sbody["candidates"][1]["render_id"]
    r_prom = client.post(
        "/api/projects/shootout-demo/slots/s1/shootout/promote",
        json={
            "render_id": winner_rid,
            "page_number": 1,
            "apply_style_to_project": True,
            "pin_model_to_slot": True,
        },
    )
    assert r_prom.status_code == 200, r_prom.text
    pbody = r_prom.json()
    assert pbody["ok"] is True
    assert pbody["applied_style_preset"] == "blueprint_cyber_manual"
    assert pbody["project"]["style_preset"] == "blueprint_cyber_manual"
    assert pbody["project"]["page_chrome"]["border_style"] == "cyanotype_grid"
    assert pbody["slot"]["active_render_id"] == winner_rid

    # Promote nonexistent render_id -> 404
    r_404 = client.post(
        "/api/projects/shootout-demo/slots/s1/shootout/promote",
        json={"render_id": "ren_does_not_exist", "page_number": 1},
    )
    assert r_404.status_code == 404

    # Locked slot rejects shootout without override_locked=True -> 409
    proj_l = store.get_project("shootout-demo")
    proj_l.pages[0].slots["s1"].locked = True
    store.save_project(proj_l)
    r_409 = client.post(
        "/api/projects/shootout-demo/slots/s1/shootout",
        json={
            "candidates": [
                {"label": "A", "style_preset": "stained_glass_gothic", "engine_id": "blueprint-local"},
                {"label": "B", "style_preset": "claymation_stopmotion", "engine_id": "blueprint-local"},
            ]
        },
    )
    assert r_409.status_code == 409

    # Async shootout job via override_locked=True
    r_async = client.post(
        "/api/projects/shootout-demo/slots/s1/shootout",
        json={
            "override_locked": True,
            "async_mode": True,
            "candidates": [
                {"label": "A", "style_preset": "stained_glass_gothic", "engine_id": "blueprint-local"},
                {"label": "B", "style_preset": "claymation_stopmotion", "engine_id": "blueprint-local"},
            ],
        },
    )
    assert r_async.status_code == 202
    sjob_id = r_async.json()["job_id"]
    assert sjob_id.startswith("sjob_")
    for _ in range(80):
        st = client.get(f"/api/jobs/{sjob_id}").json()
        if st["status"] in {"completed", "failed"}:
            assert st["status"] == "completed", st
            assert st["result"]["succeeded_count"] == 2
            break
        time.sleep(0.1)
    else:
        pytest.fail("Async shootout job timed out")


# ---------------------------------------------------------------------------
# 7. Wave 10 Review Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_shootout_style_leakage_invalid_style_approval_and_cancel_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from panelpress.adapters.base import AdapterRenderResult
    from panelpress.adapters.cloud_image import RenderCancelledError
    from panelpress.approval_gate import ApprovalRequiredError

    client, app = _make_app(tmp_path)
    assert client.post(
        "/api/projects",
        json={"slug": "sh-hardening", "title": "Hardening", "page_count": 1},
    ).status_code == 201
    store = app.state.project_store
    proj = store.get_project("sh-hardening")
    proj.style_preset = "color_shonen"
    proj.pages[0].slots["s1"].chunks = ["Knight", "armor", "cathedral", "graphic novel"]
    store.save_project(proj)

    # 1. Unknown style_preset fails fast with HTTP 400 (sync & async)
    r_unknown = client.post(
        "/api/projects/sh-hardening/slots/s1/shootout",
        json={
            "candidates": [
                {"label": "Bad", "style_preset": "not_a_real_style", "engine_id": "blueprint-local"},
                {"label": "Good", "style_preset": "woodcut_linocut_noir", "engine_id": "blueprint-local"},
            ]
        },
    )
    assert r_unknown.status_code == 400

    # 2. Candidate 0 sets woodcut_linocut_noir, Candidate 1 omits style_preset -> MUST reset to orig ("color_shonen")
    seen_styles: list[str | None] = []
    from panelpress.render_service import RenderService

    orig_render_slot = RenderService.render_slot

    def _spy_render_slot(self: Any, slug: str, slot_id: str, req: Any, **kw: Any) -> dict[str, Any]:
        seen_styles.append(self.project_store.get_project(slug).style_preset)
        return orig_render_slot(self, slug, slot_id, req, **kw)

    monkeypatch.setattr(RenderService, "render_slot", _spy_render_slot)
    r_leak = client.post(
        "/api/projects/sh-hardening/slots/s1/shootout",
        json={
            "run_qa": False,
            "candidates": [
                {"label": "Woodcut", "style_preset": "woodcut_linocut_noir", "engine_id": "blueprint-local"},
                {"label": "KeepCurrent", "style_preset": None, "engine_id": "blueprint-local"},
            ],
        },
    )
    assert r_leak.status_code == 200, r_leak.text
    assert seen_styles == ["woodcut_linocut_noir", "color_shonen"]
    monkeypatch.setattr(RenderService, "render_slot", orig_render_slot)

    # 3. ApprovalRequiredError propagates cleanly (sync -> HTTP 202 approval_needed, async -> status=approval_needed)
    def _raise_approval(*a: Any, **kw: Any) -> dict[str, Any]:
        raise ApprovalRequiredError(
            "Human approval required",
            engine_id="protected-node",
            reason="Human approval required",
            panel_id="p1_s1",
        )

    monkeypatch.setattr(RenderService, "render_slot", _raise_approval)
    r_appr = client.post(
        "/api/projects/sh-hardening/slots/s1/shootout",
        json={
            "candidates": [
                {"label": "A", "style_preset": "stained_glass_gothic", "engine_id": "blueprint-local"},
                {"label": "B", "style_preset": "claymation_stopmotion", "engine_id": "blueprint-local"},
            ]
        },
    )
    assert r_appr.status_code == 202, r_appr.text
    assert r_appr.json().get("approval_needed") is True

    r_appr_async = client.post(
        "/api/projects/sh-hardening/slots/s1/shootout",
        json={
            "async_mode": True,
            "candidates": [
                {"label": "A", "style_preset": "stained_glass_gothic", "engine_id": "blueprint-local"},
                {"label": "B", "style_preset": "claymation_stopmotion", "engine_id": "blueprint-local"},
            ],
        },
    )
    assert r_appr_async.status_code == 202
    ajob = r_appr_async.json()["job_id"]
    for _ in range(50):
        st = client.get(f"/api/jobs/{ajob}").json()
        if st["status"] != "running":
            assert st["status"] == "approval_needed", st
            assert st["approval_needed"] is True
            break
        time.sleep(0.05)
    else:
        pytest.fail("Async shootout approval job timed out")
    monkeypatch.setattr(RenderService, "render_slot", orig_render_slot)

    # 4. Async shootout mid-flight cancel aborts adapter stream (cancelled_streams >= 1) and restores empty active_render_id=None
    assert client.post(
        "/api/projects",
        json={"slug": "sh-cancel", "title": "Cancel Test", "page_count": 1},
    ).status_code == 201
    p_cancel = store.get_project("sh-cancel")
    p_cancel.style_preset = "color_shonen"
    p_cancel.pages[0].slots["s1"].chunks = ["Hero", "cloak", "standing", "comic"]
    store.save_project(p_cancel)

    cand2_started = threading.Event()
    adapter_cancel_calls: list[tuple[str, str | None]] = []

    class _SlowCancelAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def render_panel(self, engine: Any, req: Any, emit_event: Any = None) -> AdapterRenderResult:
            self.calls += 1
            if self.calls == 1:
                _make_panel(req.output_path, color=(40, 80, 120))
                return AdapterRenderResult(
                    image_path=req.output_path,
                    width=640,
                    height=640,
                    seed=req.seed,
                    engine_id=engine.id,
                    model="fake-model",
                )
            cand2_started.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if req.cancel_event is not None and req.cancel_event.is_set():
                    raise RenderCancelledError("stream aborted")
                time.sleep(0.02)
            raise AssertionError("Candidate 2 was not cancelled in time")

        def cancel(self, engine_id: str, *, job_id: str | None = None) -> int:
            adapter_cancel_calls.append((engine_id, job_id))
            return 1

    slow_adapter = _SlowCancelAdapter()
    app.state.engine_registry.register_image_adapter("blueprint", slow_adapter)

    r_cstart = client.post(
        "/api/projects/sh-cancel/slots/s1/shootout",
        json={
            "async_mode": True,
            "run_qa": False,
            "candidates": [
                {"label": "First", "style_preset": "woodcut_linocut_noir", "engine_id": "blueprint-local"},
                {"label": "Second", "style_preset": "claymation_stopmotion", "engine_id": "blueprint-local"},
            ],
        },
    )
    assert r_cstart.status_code == 202
    cjob = r_cstart.json()["job_id"]
    assert cand2_started.wait(timeout=5.0), "Candidate 2 did not start"

    r_del = client.delete(f"/api/jobs/{cjob}")
    assert r_del.status_code == 200
    dbody = r_del.json()
    assert dbody["cancelled"] is True
    assert dbody["cancelled_streams"] >= 1
    assert adapter_cancel_calls and adapter_cancel_calls[0][0] == "blueprint-local"

    for _ in range(50):
        st = client.get(f"/api/jobs/{cjob}").json()
        if st["status"] == "cancelled":
            break
        time.sleep(0.05)
    # Wait briefly for finally block to finish restoring state
    time.sleep(0.1)
    restored = store.get_project("sh-cancel")
    assert restored.style_preset == "color_shonen"
    assert restored.pages[0].slots["s1"].active_render_id is None


def test_watch_mode_default_engine_preserves_chatterbox_and_preview_speed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_sample = _make_wav_bytes(0.25)
    captured_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        status = 200
        def __enter__(self) -> _FakeResp:
            return self
        def __exit__(self, *a: Any) -> None:
            pass
        def read(self) -> bytes:
            return wav_sample

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        if req.data:
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    extra_yaml = (
        "  - id: local-kokoro\n"
        "    name: Local Kokoro\n"
        "    role: tts\n"
        "    adapter: openai_tts\n"
        "    endpoint: http://127.0.0.1:5050/v1\n"
        "    default_model: kokoro\n"
        "    enabled: true\n"
        "  - id: local-chatterbox\n"
        "    name: Local Chatterbox\n"
        "    role: tts\n"
        "    adapter: openai_tts\n"
        "    endpoint: http://127.0.0.1:5050/v1\n"
        "    default_model: chatterbox\n"
        "    enabled: true\n"
    )
    client, app = _make_app(tmp_path, extra_yaml)
    assert client.post("/api/projects", json={"slug": "watch-tts", "title": "Watch TTS", "page_count": 1}).status_code == 201
    assert client.put(
        "/api/projects/watch-tts/cast/abbot",
        json={
            "name": "Abbot Corvus",
            "voice_description": "Resonant baritone",
            "voice_id": "default",
            "voice_speed": 0.94,
            "voice_engine_id": "local-chatterbox",
            "voice_exaggeration": 1.18,
            "voice_cfg_weight": 0.45,
        },
    ).status_code == 200

    store = app.state.project_store
    proj = store.get_project("watch-tts")
    proj.default_tts_engine_id = "local-kokoro"
    proj.pages[0].slots["s1"].balloons = [
        Balloon(speaker="Abbot Corvus", text="Hold your lantern steady.", style="speech"),
    ]
    store.save_project(proj)

    for eid, mdl in (("local-kokoro", "kokoro"), ("local-chatterbox", "chatterbox")):
        app.state.engine_registry._probe_cache[eid] = type(
            "_P",
            (),
            {"online": True, "status": "online", "active_model": mdl, "models": [mdl], "details": {"voices": ["default"]}, "inventory": {}},
        )()

    # 1. Watch Mode sends engine_id == project.default_tts_engine_id ("local-kokoro")
    script_resp = client.get("/api/projects/watch-tts/playback/script?engine_id=local-kokoro")
    assert script_resp.status_code == 200
    beat = script_resp.json()["beats"][0]
    assert beat["voice_engine_id"] == "local-chatterbox"

    captured_payloads.clear()
    synth_resp = client.post(
        "/api/projects/watch-tts/playback/synthesize",
        json={"beat_id": beat["beat_id"], "engine_id": "local-kokoro"},
    )
    assert synth_resp.status_code == 200
    sdata = synth_resp.json()
    assert sdata["engine_id"] == "local-chatterbox"
    assert sdata["cache_key"] == beat["cache_key"]
    assert captured_payloads[-1]["model"] == "chatterbox"

    # 2. export_audio_drama_mix ALSO respects per-character Chatterbox when requested_engine_id == default
    captured_payloads.clear()
    mix = export_audio_drama_mix(
        slug="watch-tts",
        project_store=store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        requested_engine_id="local-kokoro",
        synthesize_missing=True,
    )
    assert mix["ok"] is True and mix["spoken_count"] == 1

    # 3. Voice preview respects unsaved `speed` slider override in request body
    captured_payloads.clear()
    vp = client.post(
        "/api/projects/watch-tts/playback/voice-preview",
        json={"cast_id": "abbot", "text": "Testing live slider speed.", "speed": 1.25},
    )
    assert vp.status_code == 200
    assert captured_payloads[-1]["speed"] == pytest.approx(1.25)


def test_auto_polish_ocr_fast_model_rollback_approval_async_and_corner_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from panelpress.approval_gate import ApprovalRequiredError
    from panelpress.render_service import RenderService

    panel_img = _make_panel(tmp_path / "corner.png")
    # Tiny OCR box at exact bottom-right corner with zero padding -> still >= 400 active pixels (Directive 5)
    cmeta = build_ocr_erase_mask_png(
        panel_img,
        [(0.99, 0.99, 1.0, 1.0)],
        tmp_path / "corner_mask.png",
        pad_norm=0.0,
        min_pad_px=0,
    )
    assert cmeta["active_pixels"] >= 400

    client, app = _make_app(tmp_path)
    assert client.post("/api/projects", json={"slug": "ocr-edge", "title": "OCR Edge", "page_count": 1}).status_code == 201
    store = app.state.project_store
    pdir = store.project_dir("ocr-edge")
    _make_panel(pdir / "panels" / "p1_s1.png")

    proj = store.get_project("ocr-edge")
    s1 = proj.pages[0].slots["s1"]
    s1.chunks = ["Hero", "cloak", "standing", "comic"]
    s1.renders = [
        PanelRender(
            render_id="ren_orig_ocr",
            image_path="panels/p1_s1.png",
            width=640,
            height=640,
            seed=42,
            engine_id="blueprint-local",
            model="dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt",
            qa_report=VlmQaReport(
                passed=False,
                score=54,
                width=640,
                height=640,
                ocr_baked_text_detected=True,
                ocr_detected_texts=["STUCK SUBTITLE"],
                ocr_boxes=[(0.18, 0.87, 0.82, 0.94)],
                ocr_model="pp-ocrv6-medium",
                defects=["baked_subtitle_ocr"],
            ),
        )
    ]
    s1.active_render_id = "ren_orig_ocr"
    store.save_project(proj)

    # 1. ApprovalRequiredError propagates as HTTP 202 approval_needed (not silently swallowed!)
    orig_inpaint = RenderService.inpaint_slot

    def _raise_appr(*a: Any, **kw: Any) -> dict[str, Any]:
        raise ApprovalRequiredError(
            "Need lease",
            engine_id="protected",
            reason="Need lease",
            panel_id="p1_s1",
        )

    monkeypatch.setattr(RenderService, "inpaint_slot", _raise_appr)
    r_appr = client.post(
        "/api/projects/ocr-edge/pages/1/auto-polish",
        json={"heal_ocr_baked_text": True, "use_vlm": False},
    )
    assert r_appr.status_code == 202, r_appr.text
    assert r_appr.json().get("approval_needed") is True

    # 2. Failed inpaint (still_baked=True) rolls back active_render_id to ren_orig_ocr AND passes fast active model!
    seen_inpaint_models: list[str | None] = []

    def _spy_inpaint(self: Any, slug: str, slot_id: str, req: Any, **kw: Any) -> dict[str, Any]:
        seen_inpaint_models.append(req.model)
        return orig_inpaint(self, slug, slot_id, req, **kw)

    monkeypatch.setattr(RenderService, "inpaint_slot", _spy_inpaint)
    monkeypatch.setattr(
        "panelpress.qa_service._run_panel_ocr_audit",
        lambda **kw: {
            "ran": True,
            "has_bottom_subtitle": True,
            "has_baked_text": True,
            "detected_texts": ["STILL THERE"],
            "boxes": [(0.2, 0.88, 0.8, 0.94)],
            "ocr_model": "pp-ocrv6-medium",
        },
    )
    monkeypatch.setattr(
        "panelpress.qa_service.autofix_slot_from_qa",
        lambda **kw: {"ok": True, "kept": False, "applied": []},
    )
    r_rb = client.post(
        "/api/projects/ocr-edge/pages/1/auto-polish",
        json={"heal_ocr_baked_text": True, "use_vlm": False},
    )
    assert r_rb.status_code == 200, r_rb.text
    assert seen_inpaint_models == ["dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt"]
    assert store.get_project("ocr-edge").pages[0].slots["s1"].active_render_id == "ren_orig_ocr"

    # 3. Successful async OCR heal records true before_score (92) -> after_score (100)
    monkeypatch.setattr(
        "panelpress.qa_service._run_panel_ocr_audit",
        lambda **kw: {
            "ran": True,
            "has_bottom_subtitle": False,
            "has_baked_text": False,
            "detected_texts": [],
            "boxes": [],
            "ocr_model": "pp-ocrv6-medium",
        },
    )
    r_async_p = client.post(
        "/api/projects/ocr-edge/pages/1/auto-polish",
        json={"heal_ocr_baked_text": True, "use_vlm": False, "async_mode": True},
    )
    assert r_async_p.status_code == 202, r_async_p.text
    pjob = r_async_p.json()["job_id"]
    assert pjob.startswith("pjob_")
    for _ in range(80):
        st = client.get(f"/api/jobs/{pjob}").json()
        if st["status"] in {"completed", "failed"}:
            assert st["status"] == "completed", st
            assert st["result"]["before_score"] == 92
            assert st["result"]["after_score"] == 100
            break
        time.sleep(0.05)
    else:
        pytest.fail("Async auto-polish job timed out")


def test_kinetic_shatter_gutter_clearance_and_zero_title_card_edge(tmp_path: Path) -> None:
    # Verify kinetic_shatter_6panel has >= 20px vertical clearance across the full s3/s4 -> s5/s6 seam
    ks = KOMA_TEMPLATES["kinetic_shatter_6panel"]
    by_id = {s["slot_id"]: s["polygon"] for s in ks["slots"]}

    def _edge_y(p0: tuple[int, int], p1: tuple[int, int], x: float) -> float:
        t = (x - p0[0]) / float(p1[0] - p0[0])
        return p0[1] + t * (p1[1] - p0[1])

    s4_bl, s4_br = by_id["s4"][3], by_id["s4"][2]
    s5_tl, s5_tr = by_id["s5"][0], by_id["s5"][1]
    s6_tl, s6_tr = by_id["s6"][0], by_id["s6"][1]
    for x in (520, 620, 740):
        gap = _edge_y(s5_tl, s5_tr, x) - _edge_y(s4_bl, s4_br, x)
        assert gap >= 20.0, f"Pinched gutter at x={x}: {gap:.1f}px"
    for x in (764, 1000, 1248):
        gap = _edge_y(s6_tl, s6_tr, x) - _edge_y(s4_bl, s4_br, x)
        assert gap >= 20.0, f"Pinched gutter at x={x}: {gap:.1f}px"

    # Explicit title_card_sec=0.0 disables title card cleanly instead of falling back to 2.4s
    client, app = _make_app(tmp_path)
    assert client.post("/api/projects", json={"slug": "tc-zero", "title": "Zero TC", "page_count": 1}).status_code == 201
    r = client.post(
        "/api/projects/tc-zero/export/video",
        json={"include_title_card": True, "title_card_sec": 0.0, "fps": 12, "synthesize_missing": False},
    )
    assert r.status_code == 200, r.text
    assert r.json()["include_title_card"] is False
    assert r.json()["title_card_sec"] == 0.0
