"""Gate 2 Orthogonal Empirical & Adversarial Regression Suite for Wave 1."""

from __future__ import annotations

import ast
import asyncio
import http.server
import io
import json
import re
import socket
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uvicorn
import yaml
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from panelpress.adapters import kokoro_tts, tiiny
from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    extract_mask_luma,
)
from panelpress.adapters.comfyui import (
    ComfyUIAdapter,
    _build_ws_url,
    _normalize_http_base,
    _validate_and_prepare_mask_bytes,
    build_comfyui_workflow,
)
from panelpress.adapters.kokoro_tts import (
    KOKORO_DEFAULT_MODEL,
    KokoroTTSAdapter,
    encode_pcm16_wav,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.writer import (
    OpenAICompatAdapter,
    OpenRouterAdapter,
    _normalize_openai_tool_calls,
    prepare_openai_multimodal_messages,
)
from panelpress.app import create_app
from panelpress.audio_service import (
    apply_voice_style_dsp,
    audio_cache_key,
    build_playback_script,
    synthesize_text_cached,
)
from panelpress.config import ConfigManager
from panelpress.model_registry import (
    clear_model_registry_cache,
    get_model_registry,
    recommend_models,
    resolve_model_capability,
)
from panelpress.models import EngineConfig, GuardPolicy, Page, ProjectState, Slot
from panelpress.render_service import MaskValidationError
from panelpress.style_presets import GENRE_STYLE_PRESETS


def _png_bytes(w: int = 512, h: int = 512, color: tuple[int, int, int] = (30, 50, 70)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    im.close()
    return buf.getvalue()


# =============================================================================
# 1. Declarative Model Registry Boundaries & Concurrency
# =============================================================================


def test_registry_conflicting_pattern_specificity_resolution() -> None:
    clear_model_registry_cache()
    cases = [
        ("flux_1_kontext_dev", "flux_1_kontext"),
        ("flux_1_kontext_dev.safetensors", "flux_1_kontext"),
        ("my_flux_1_kontext_dev_fp8.safetensors", "flux_1_kontext"),
        ("flux_1_dev", "flux_1_dev"),
        ("flux_1_dev.safetensors", "flux_1_dev"),
        ("qwen_image_2.1_turbo", "qwen_image_2_1_turbo"),
        ("qwen_image_2.1_turbo_fp8.safetensors", "qwen_image_2_1_turbo"),
        ("qwen_image_2.1", "qwen_image_2_1"),
        ("qwen_image_2.1_custom.ckpt", "qwen_image_2_1"),
        ("wai_nsfw_illustrious", "wai_nsfw_illustrious"),
        ("wai_nsfw_illustrious_sdxl_v140.safetensors", "wai_nsfw_illustrious"),
        ("sdxl", "sdxl_base"),
        ("sdxl_custom_v2.safetensors", "sdxl_base"),
        ("flux-2-dev-turbo.safetensors", "flux_2_dev_turbo"),
        ("flux-2-dev.safetensors", "flux_2_dev"),
    ]
    for model_name, expected_id in cases:
        spec = resolve_model_capability(model_name)
        assert spec is not None, f"Failed to resolve {model_name!r}"
        assert spec.id == expected_id, f"{model_name!r} resolved to {spec.id!r}, expected {expected_id!r}"


def test_registry_concurrent_project_override_isolation_and_malformed_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_model_registry_cache()
    monkeypatch.delenv("PANELPRESS_MODEL_REGISTRY_PATH", raising=False)

    proj_a = tmp_path / "project_a"
    proj_b = tmp_path / "project_b"
    proj_bad_yaml = tmp_path / "project_bad_yaml"
    proj_bad_schema = tmp_path / "project_bad_schema"
    for d in (proj_a, proj_b, proj_bad_yaml, proj_bad_schema):
        d.mkdir(parents=True)

    (proj_a / "model_registry.yaml").write_text(
        yaml.safe_dump(
            {
                "models": [
                    {"id": "flux_1_dev", "min_vram_gb": 9.5, "sampler_defaults": {"steps": 13}},
                    {
                        "id": "only_in_a_ckpt",
                        "display_name": "Only A",
                        "family": "custom",
                        "arch_group": "custom",
                        "patterns": ["only_in_a"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (proj_b / "model_registry.yaml").write_text(
        yaml.safe_dump(
            {
                "models": [
                    {"id": "flux_1_dev", "min_vram_gb": 19.0, "sampler_defaults": {"steps": 33}},
                    {
                        "id": "only_in_b_ckpt",
                        "display_name": "Only B",
                        "family": "custom",
                        "arch_group": "custom",
                        "patterns": ["only_in_b"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # Interleaved concurrent calls across project_a, project_b, and global (None)
    def _worker(idx: int) -> tuple[str, float, int, bool, bool]:
        if idx % 3 == 0:
            reg = get_model_registry(project_dir=proj_a)
            tag = "a"
        elif idx % 3 == 1:
            reg = get_model_registry(project_dir=proj_b)
            tag = "b"
        else:
            reg = get_model_registry(project_dir=None)
            tag = "global"
        f1 = reg.get("flux_1_dev")
        assert f1 is not None
        return (
            tag,
            f1.min_vram_gb,
            f1.sampler_defaults.steps,
            reg.get("only_in_a_ckpt") is not None,
            reg.get("only_in_b_ckpt") is not None,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(48)))

    for tag, vram, steps, has_a, has_b in results:
        if tag == "a":
            assert (vram, steps, has_a, has_b) == (9.5, 13, True, False)
        elif tag == "b":
            assert (vram, steps, has_a, has_b) == (19.0, 33, False, True)
        else:
            assert (vram, steps, has_a, has_b) == (12.0, 28, False, False)

    # Partial entry with empty/non-dict rows does not crash and applies partial defaults
    proj_partial = tmp_path / "project_partial"
    proj_partial.mkdir()
    (proj_partial / "model_registry.yaml").write_text(
        yaml.safe_dump(
            {
                "models": [
                    "not-a-dict-entry",
                    {"display_name": "missing-id-ignored"},
                    {"id": "partial_custom_ckpt"},
                ]
            }
        ),
        encoding="utf-8",
    )
    reg_partial = get_model_registry(project_dir=proj_partial)
    p_spec = reg_partial.get("partial_custom_ckpt")
    assert p_spec is not None
    assert p_spec.display_name == "partial_custom_ckpt"
    assert p_spec.family == "custom"

    # Malformed YAML & invalid Pydantic schema fail explicitly without poisoning other caches
    (proj_bad_yaml / "model_registry.yaml").write_text("::: [unclosed", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        get_model_registry(project_dir=proj_bad_yaml)

    (proj_bad_schema / "model_registry.yaml").write_text(
        yaml.safe_dump({"models": [{"id": "flux_1_dev", "min_vram_gb": -5.0}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        get_model_registry(project_dir=proj_bad_schema)

    # Cache for project_a & project_b remains intact and unpoisoned
    assert get_model_registry(project_dir=proj_a).get("flux_1_dev").min_vram_gb == 9.5
    assert get_model_registry(project_dir=proj_b).get("flux_1_dev").min_vram_gb == 19.0


def test_recommend_models_vram_tiers_multiref_and_all_7_presets_non_alphabetical() -> None:
    clear_model_registry_cache()
    assert len(GENRE_STYLE_PRESETS) == 13

    for preset_id in GENRE_STYLE_PRESETS:
        recs = recommend_models(genre=preset_id, limit=50)
        assert len(recs) >= 10
        ids = [r.spec_id for r in recs]
        assert ids != sorted(ids), f"Preset {preset_id} returned alphabetical order!"
        scores = [r.score for r in recs]
        assert scores == sorted(scores, reverse=True)

    # Tight VRAM sweep: 4GB, 8GB, 12GB, 16GB, 24GB
    recs_4 = {r.spec_id: r for r in recommend_models(genre="photoreal", vram_gb=4.0, limit=50)}
    assert recs_4["cloud_flux_kontext"].vram_fit == "cloud"
    assert recs_4["juggernaut_xl"].vram_fit == "exceeds"
    assert recs_4["flux_1_dev"].vram_fit == "exceeds"
    assert recs_4["cloud_flux_kontext"].score > recs_4["juggernaut_xl"].score

    recs_8 = {r.spec_id: r for r in recommend_models(genre="photoreal", vram_gb=8.0, limit=50)}
    assert recs_8["juggernaut_xl"].vram_fit == "fits"
    assert recs_8["z_image_turbo"].vram_fit == "fits"
    assert recs_8["z_image_base"].vram_fit == "tight"  # 8 >= 0.85 * 8
    assert recs_8["flux_3_klein"].vram_fit == "exceeds"

    recs_12 = {r.spec_id: r for r in recommend_models(genre="photoreal", vram_gb=12.0, limit=50)}
    assert recs_12["flux_3_klein"].vram_fit == "fits"
    assert recs_12["flux_1_dev"].vram_fit == "tight"  # 12 >= 0.85 * 12
    assert recs_12["krea_2"].vram_fit == "exceeds"  # 14 > 12

    recs_16 = {r.spec_id: r for r in recommend_models(genre="photoreal", vram_gb=16.0, limit=50)}
    assert recs_16["krea_2"].vram_fit == "tight"  # 14 >= 0.85 * 16 = 13.6
    assert recs_16["flux_2_dev"].vram_fit == "exceeds"

    recs_24 = {r.spec_id: r for r in recommend_models(genre="photoreal", vram_gb=24.0, limit=50)}
    assert recs_24["flux_2_dev"].vram_fit == "fits"
    assert recs_24["minimax_h3"].vram_fit == "tight"

    # requires_refs=3 promotes max_refs >= 3 models over 0-ref models across VRAM tiers
    ref_recs = recommend_models(genre="cyberpunk_hyperreal", vram_gb=16.0, requires_refs=3, limit=50)
    ref_map = {r.spec_id: r for r in ref_recs}
    assert ref_map["flux_3_klein"].max_refs >= 3
    assert ref_map["qwen_image_edit_2511"].max_refs >= 3
    assert ref_map["flux_3_klein"].score > ref_map["krea_2"].score
    assert ref_map["qwen_image_edit_2511"].score > ref_map["z_image_turbo"].score


# =============================================================================
# 2. ComfyUI Adapter Boundaries, Directive 5, & Concurrency
# =============================================================================


def test_comfyui_directive5_masks_palette_and_uniform_alpha_python_o_safe(tmp_path: Path) -> None:
    init_path = tmp_path / "init.png"
    init_path.write_bytes(_png_bytes(512, 512))

    def _req(mask_path: Path | None, *, auto_align: bool = False) -> AdapterInpaintRequest:
        return AdapterInpaintRequest(
            job_id="j_d5",
            project_slug="p",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r1",
            out_path=tmp_path / "out.png",
            width=512,
            height=512,
            chunks=("a", "", "", ""),
            prompt="fix",
            init_image_path=init_path,
            mask_path=mask_path,
            is_masked=True,
            auto_align=auto_align,
        )

    # 1. Missing mask, 32x32, unaligned 100x100 (auto_align=False), all-black, 99 active pixels -> fail
    small_p = tmp_path / "small.png"
    small_p.write_bytes(_png_bytes(32, 32, (255, 255, 255)))

    unaligned_p = tmp_path / "unaligned.png"
    unaligned_p.write_bytes(_png_bytes(100, 100, (255, 255, 255)))

    black_p = tmp_path / "black.png"
    black_p.write_bytes(_png_bytes(128, 128, (0, 0, 0)))

    arr_99 = np.zeros((128, 128), dtype=np.uint8)
    arr_99[0, :99] = 255
    p_99 = tmp_path / "px99.png"
    Image.fromarray(arr_99, mode="L").save(p_99)

    for bad_req in (
        _req(None),
        _req(small_p),
        _req(unaligned_p, auto_align=False),
        _req(black_p),
        _req(p_99),
    ):
        with pytest.raises((MaskValidationError, ValueError)):
            _validate_and_prepare_mask_bytes(bad_req)

    # Exact 100 active pixels boundary passes
    arr_100 = np.zeros((128, 128), dtype=np.uint8)
    arr_100[0, :100] = 255
    p_100 = tmp_path / "px100.png"
    Image.fromarray(arr_100, mode="L").save(p_100)
    assert len(_validate_and_prepare_mask_bytes(_req(p_100)) or b"") > 0

    # 2. Palette ('P') mode with transparency: index 0 transparent, index 1 opaque black (0,0,0)
    pal_trans = Image.new("P", (128, 128), 0)
    pal_trans.putpalette([255, 255, 255, 0, 0, 0] + [0] * 762)
    for y in range(10, 30):
        for x in range(10, 30):
            pal_trans.putpixel((x, y), 1)  # 400 opaque pixels
    pal_trans_p = tmp_path / "pal_trans.png"
    pal_trans.save(pal_trans_p, transparency=0)
    with Image.open(pal_trans_p) as im_pt:
        luma_pt = extract_mask_luma(im_pt)
        assert int(np.count_nonzero(np.asarray(luma_pt) > 127)) == 400
        luma_pt.close()
    assert len(_validate_and_prepare_mask_bytes(_req(pal_trans_p)) or b"") > 0

    # Palette ('P') mode with transparency but < 100 opaque pixels -> fails
    pal_sparse = Image.new("P", (128, 128), 0)
    pal_sparse.putpalette([255, 255, 255, 0, 0, 0] + [0] * 762)
    for x in range(50):
        pal_sparse.putpixel((x, 0), 1)
    pal_sparse_p = tmp_path / "pal_sparse.png"
    pal_sparse.save(pal_sparse_p, transparency=0)
    with pytest.raises((MaskValidationError, ValueError)):
        _validate_and_prepare_mask_bytes(_req(pal_sparse_p))

    # 3. Uniform-alpha RGBA edge cases:
    # (0,0,0,200) -> uniform alpha 200 -> falls back to luma 0 -> fails Directive 5
    ua_dark_p = tmp_path / "ua_dark.png"
    Image.new("RGBA", (128, 128), (0, 0, 0, 200)).save(ua_dark_p)
    with pytest.raises((MaskValidationError, ValueError)):
        _validate_and_prepare_mask_bytes(_req(ua_dark_p))

    # (255,255,255,200) -> uniform alpha 200 -> falls back to luma 255 -> passes
    ua_white_p = tmp_path / "ua_white.png"
    Image.new("RGBA", (128, 128), (255, 255, 255, 200)).save(ua_white_p)
    assert len(_validate_and_prepare_mask_bytes(_req(ua_white_p)) or b"") > 0

    # (255,255,255,0) -> completely transparent (hi == 0) -> empty mask -> fails
    trans_zero_p = tmp_path / "trans_zero.png"
    Image.new("RGBA", (128, 128), (255, 255, 255, 0)).save(trans_zero_p)
    with pytest.raises((MaskValidationError, ValueError)):
        _validate_and_prepare_mask_bytes(_req(trans_zero_p))


def test_comfyui_minimal_object_info_compilation_and_subpath_ws_url(tmp_path: Path) -> None:
    # Reverse-proxy subpath WS URL construction
    assert _normalize_http_base("https://example.com/comfy/") == "https://example.com/comfy"
    assert (
        _build_ws_url(_normalize_http_base("https://example.com/comfy/"), "cid42")
        == "wss://example.com/comfy/ws?clientId=cid42"
    )
    assert (
        _build_ws_url(_normalize_http_base("https://example.com:8443/proxy/comfy/"), "abc")
        == "wss://example.com:8443/proxy/comfy/ws?clientId=abc"
    )

    # /object_info reports ONLY CheckpointLoaderSimple + CLIPTextEncode (no custom nodes)
    minimal_info = {
        "CheckpointLoaderSimple": {
            "input": {
                "required": {
                    "ckpt_name": [
                        [
                            "flux1-dev.safetensors",
                            "illustrious_xl_v1.safetensors",
                            "qwen-image-edit-2511.safetensors",
                            "sd_xl_base_1.0.safetensors",
                        ]
                    ]
                }
            }
        },
        "CLIPTextEncode": {"input": {"required": {}}},
    }
    eng = EngineConfig(
        id="c1", name="Comfy", role="image", adapter="comfyui", endpoint="https://example.com/comfy"
    )
    init_p = tmp_path / "init.png"
    init_p.write_bytes(_png_bytes(512, 512))

    def _assert_no_dangling_links(graph: dict[str, dict[str, Any]]) -> None:
        for nid, node in graph.items():
            for key, val in (node.get("inputs") or {}).items():
                if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                    assert val[0] in graph, f"Dangling link {val} on {nid}.{key} ({node['class_type']})"

    for model_name in (
        "flux1-dev.safetensors",
        "illustrious_xl_v1.safetensors",
        "qwen-image-edit-2511.safetensors",
    ):
        req = AdapterRenderRequest(
            job_id="j1",
            project_slug="p",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r1",
            out_path=tmp_path / "out.png",
            width=512,
            height=512,
            chunks=("hero", "", "", ""),
            prompt="hero in alley",
            model=model_name,
            loras=[{"file": "my_lora.safetensors", "weight": 0.7}],
        )
        graph, _ = build_comfyui_workflow(
            req=req,
            engine=eng,
            chosen_model=model_name,
            object_info=minimal_info,
            uploaded_refs=["ref0.png"],
        )
        _assert_no_dangling_links(graph)
        classes = {n["class_type"] for n in graph.values()}
        assert "CheckpointLoaderSimple" in classes
        assert "CLIPTextEncode" in classes
        assert "LoraLoader" in classes
        assert "LoraLoaderModelOnly" not in classes
        assert "FluxGuidance" not in classes
        assert "CLIPSetLastLayer" not in classes
        assert "EmptySD3LatentImage" not in classes
        assert "TextEncodeQwenImageEdit" not in classes
        assert "TextEncodeQwenImageEditPlus" not in classes
        assert "IPAdapterUnifiedLoader" not in classes
        assert "ReferenceLatent" not in classes

    # Inpaint masked + unmasked img2img under minimal object_info
    for masked in (True, False):
        ireq = AdapterInpaintRequest(
            job_id="j2",
            project_slug="p",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r2",
            out_path=tmp_path / "inp.png",
            width=512,
            height=512,
            chunks=("hero", "", "", ""),
            prompt="fix",
            model="flux1-dev.safetensors",
            init_image_path=init_p,
            mask_path=None,
            is_masked=masked,
        )
        ig, _ = build_comfyui_workflow(
            req=ireq,
            engine=eng,
            chosen_model="flux1-dev.safetensors",
            object_info=minimal_info,
            uploaded_init="init.png",
            uploaded_mask="mask.png" if masked else None,
        )
        _assert_no_dangling_links(ig)
        iclasses = {n["class_type"] for n in ig.values()}
        if masked:
            assert {"ImageToMask", "VAEEncodeForInpaint"} <= iclasses
        else:
            assert "VAEEncode" in iclasses
            assert "VAEEncodeForInpaint" not in iclasses
            assert "ImageToMask" not in iclasses


def test_comfyui_protected_node_403_boundary_and_sub50ms_revocation_and_400_node_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_ws = FastAPI()
    ws_queues: dict[str, asyncio.Queue[str]] = {}
    prompt_submitted = threading.Event()
    prompt_error_payload: dict[str, Any] | None = None
    interrupt_calls: list[dict[str, Any]] = []

    @app_ws.get("/comfy/system_stats")
    async def _stats() -> dict[str, Any]:
        return {"system": {"comfyui_version": "0.3.14"}, "devices": []}

    @app_ws.get("/comfy/object_info")
    async def _obj_info() -> dict[str, Any]:
        return {
            "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sd_xl_base_1.0.safetensors"]]}}},
            "CLIPTextEncode": {"input": {"required": {}}},
        }

    @app_ws.get("/comfy/queue")
    async def _queue() -> dict[str, Any]:
        return {"queue_running": [], "queue_pending": []}

    @app_ws.post("/comfy/prompt")
    async def _prompt(request: Request) -> Response:
        await request.json()
        if prompt_error_payload is not None:
            return JSONResponse(status_code=400, content=prompt_error_payload)
        prompt_submitted.set()
        return JSONResponse(status_code=200, content={"prompt_id": "pid_hang", "number": 1})

    @app_ws.post("/comfy/interrupt")
    async def _interrupt(request: Request) -> dict[str, Any]:
        try:
            interrupt_calls.append(await request.json())
        except Exception:
            interrupt_calls.append({})
        return {"ok": True}

    @app_ws.websocket("/comfy/ws")
    async def _ws(ws: WebSocket) -> None:
        await ws.accept()
        cid = ws.query_params.get("clientId", "")
        q: asyncio.Queue[str] = asyncio.Queue()
        ws_queues[cid] = q
        try:
            while True:
                await q.get()
        except WebSocketDisconnect:
            pass
        finally:
            ws_queues.pop(cid, None)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(16)
    srv = uvicorn.Server(uvicorn.Config(app_ws, host="127.0.0.1", port=port, log_level="error"))
    srv_thread = threading.Thread(target=lambda: asyncio.run(srv.serve(sockets=[sock])), daemon=True)
    srv_thread.start()
    deadline = time.monotonic() + 5.0
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.01)

    try:
        base_url = f"http://127.0.0.1:{port}/comfy"
        adapter = ComfyUIAdapter()
        eng = EngineConfig(
            id="comfy-guarded",
            name="Comfy Guarded",
            role="image",
            adapter="comfyui",
            endpoint=base_url,
            default_model="sd_xl_base_1.0.safetensors",
            guard_policy=GuardPolicy(headroom_url="http://127.0.0.1:9999/status", require_human_approval=True),
        )

        # 1. HTTP 400 node_errors formatting
        prompt_error_payload = {
            "error": {"message": "Prompt outputs failed validation"},
            "node_errors": {"6": {"errors": [{"message": "Invalid sampler"}]}},
        }
        req_400 = AdapterRenderRequest(
            job_id="j400",
            project_slug="p",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r400",
            out_path=tmp_path / "400.png",
            width=512,
            height=512,
            chunks=("a", "", "", ""),
            prompt="test",
        )
        with pytest.raises(RuntimeError, match=r"HTTP 400 node_errors.*Invalid sampler"):
            adapter.render_panel(eng, req_400)
        prompt_error_payload = None

        # 2. Protected Node 403 agent boundary on comfyui approval endpoints
        pp_app = create_app(
            config_path=tmp_path / "studio.yaml",
            local_config_path=tmp_path / "studio.local.yaml",
            projects_dir=tmp_path / "projects",
        )
        client = TestClient(pp_app)
        pp_app.state.config_manager.upsert_engine(eng)
        pp_app.state.engine_registry.register_image_adapter("comfyui", adapter)

        for method, url, hdrs, body in (
            ("POST", "/api/engines/comfy-guarded/approval?from_tool=true", {}, {"scope": "window"}),
            ("POST", "/api/engines/comfy-guarded/approval?human_confirmed=false", {}, {"scope": "window"}),
            ("POST", "/api/engines/comfy-guarded/approval", {"X-Agent-Caller": "1"}, {"scope": "window"}),
            ("POST", "/api/engines/comfy-guarded/approval", {}, {"scope": "window", "source": "showrunner"}),
            ("DELETE", "/api/engines/comfy-guarded/approval?from_tool=true", {}, None),
            ("DELETE", "/api/engines/comfy-guarded/approval", {"X-Tool-Caller": "1"}, None),
        ):
            r = client.request(method, url, headers=hdrs, json=body)
            assert r.status_code == 403, f"Expected 403 for {method} {url} {hdrs} {body}, got {r.status_code}"

        # 3. Sub-50ms revocation timing under active WS render via gate.revoke_approval
        monkeypatch.setattr(
            "panelpress.approval_gate.probe_node_headroom",
            lambda *a, **kw: {
                "reachable": True,
                "power_source": "ac",
                "lid_closed": False,
                "memory_available_gb": 32.0,
                "lmstudio_loaded_models": [],
            },
        )
        gate = pp_app.state.engine_registry.approval_gate
        gate.grant_approval(eng, scope="window", duration_minutes=30, granted_by="human")

        worker_err: list[BaseException] = []
        worker_done = threading.Event()
        req_hang = req_400.model_copy(update={"job_id": "jhang", "out_path": tmp_path / "hang.png"})

        def _run_render() -> None:
            try:
                adapter.render_panel(eng, req_hang)
            except BaseException as exc:
                worker_err.append(exc)
            finally:
                worker_done.set()

        t = threading.Thread(target=_run_render, daemon=True)
        t.start()
        assert prompt_submitted.wait(timeout=3.0)

        t0 = time.monotonic()
        rev_state = gate.revoke_approval(
            eng.id, reason="adversarial_revoke", registry=pp_app.state.engine_registry
        )
        elapsed = time.monotonic() - t0
        assert rev_state.cancelled_streams == 1
        assert elapsed < 0.05, f"Revocation took {elapsed*1000:.1f}ms (>= 50ms)"
        assert worker_done.wait(timeout=0.5)
        assert worker_err and "cancelled" in str(worker_err[0]).lower()
    finally:
        srv.should_exit = True
        srv_thread.join(timeout=2.0)
        sock.close()


# =============================================================================
# 3. Kokoro-82M TTS Boundaries & Clean-Room Check
# =============================================================================


def test_kokoro_cache_isolation_dsp_boundaries_and_tiiny_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. apply_voice_style_dsp on empty, truncated, 0-sample, 1-sample, short, whisper, shout, thought
    assert apply_voice_style_dsp(b"", "whisper") == b""
    assert apply_voice_style_dsp(b"RIFF123", "shout") == b"RIFF123"

    for n in (0, 1, 2, 3, 16):
        samples = np.linspace(-0.5, 0.5, n, dtype=np.float32)
        wav_in, _ = encode_pcm16_wav(samples, 24000)
        for style in ("speech", "whisper", "shout", "thought"):
            out = apply_voice_style_dsp(wav_in, style)
            assert out[:4] == b"RIFF"
            with wave.open(io.BytesIO(out), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 24000

    # 2. Voice & style cache isolation
    sample_wav, _ = encode_pcm16_wav(
        0.3 * np.sin(2.0 * np.pi * 300.0 * np.linspace(0, 0.25, 6000, endpoint=False)), 24000
    )
    monkeypatch.setattr(
        KokoroTTSAdapter,
        "synthesize_speech",
        lambda self, eng, text, **kw: {
            "audio_bytes": sample_wav,
            "mime_type": "audio/wav",
            "duration_sec": 0.25,
            "model": KOKORO_DEFAULT_MODEL,
            "voice": kw.get("voice") or "af_heart",
        },
    )
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: kokoro-1\n    name: Kokoro\n    role: tts\n    adapter: kokoro_tts\n    enabled: true\n",
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(cfg_path, tmp_path / "studio.local.yaml")
    reg = EngineRegistry()
    proj_dir = tmp_path / "proj_tts"
    proj_dir.mkdir()

    r_heart = synthesize_text_cached(
        project_slug="p",
        project_dir=proj_dir,
        text="Same line",
        instruct="Narrator",
        config_manager=cfg_mgr,
        engine_registry=reg,
        voice="af_heart",
        style="speech",
    )
    r_adam = synthesize_text_cached(
        project_slug="p",
        project_dir=proj_dir,
        text="Same line",
        instruct="Narrator",
        config_manager=cfg_mgr,
        engine_registry=reg,
        voice="am_adam",
        style="speech",
    )
    r_whisper = synthesize_text_cached(
        project_slug="p",
        project_dir=proj_dir,
        text="Same line",
        instruct="Narrator",
        config_manager=cfg_mgr,
        engine_registry=reg,
        voice="af_heart",
        style="whisper",
    )
    assert len({r_heart["cache_key"], r_adam["cache_key"], r_whisper["cache_key"]}) == 3
    assert audio_cache_key("kokoro-82m:af_heart", "Narrator", "Same line", style="speech") == r_heart["cache_key"]

    # 3. tiiny_ai failure -> deterministic browser_speech when no kokoro_tts configured even if local runtime True
    monkeypatch.setattr(kokoro_tts, "is_local_runtime_available", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        tiiny.TiinyAdapter,
        "synthesize_speech",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Tiiny NPU unavailable")),
    )
    cfg_tiiny_path = tmp_path / "tiiny.yaml"
    cfg_tiiny_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: tiiny-1\n    name: Tiiny\n    role: both\n    adapter: tiiny_ai\n"
        "    enabled: true\n    endpoint: http://127.0.0.1:8080\n",
        encoding="utf-8",
    )
    cfg_tiiny = ConfigManager(cfg_tiiny_path, tmp_path / "tiiny.local.yaml")
    res_fb = synthesize_text_cached(
        project_slug="p",
        project_dir=proj_dir,
        text="Fallback test",
        instruct="Calm",
        config_manager=cfg_tiiny,
        engine_registry=reg,
    )
    assert res_fb["fallback_mode"] == "browser_speech"
    assert res_fb["audio_url"] is None

    # 4. build_playback_script works cleanly with empty-dialogue project & no crash
    ps_empty = ProjectState(
        slug="empty-p",
        title="Empty",
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(slot_id="s1", panel_id="p1_s1"),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                    "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )
    script = build_playback_script(ps_empty, proj_dir, config_manager=cfg_mgr, engine_registry=reg)
    assert script["ok"] is True
    assert script["tts_model"] == KOKORO_DEFAULT_MODEL


def test_clean_room_license_hygiene_and_zero_asserts_in_src() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for folder in ("src", "frontend/src"):
        base = repo_root / folder
        if not base.exists():
            continue
        for fpath in base.rglob("*"):
            if not fpath.is_file() or "__pycache__" in fpath.parts:
                continue
            if "static" in fpath.parts or fpath.suffix in {".png", ".jpg", ".woff", ".woff2", ".ttf"}:
                continue
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            assert "f5-tts" not in low and "f5_tts" not in low, f"Forbidden F5-TTS in {fpath}"
            assert "cc-by-nc" not in low, f"Forbidden CC-BY-NC in {fpath}"
            assert not re.search(r"\b100\.\d+\.\d+\.\d+\b", txt), f"Raw Tailscale IP in {fpath}"
            if folder == "src" and fpath.suffix == ".py":
                tree = ast.parse(txt)
                assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == [], f"assert in {fpath}"


# =============================================================================
# 4. OpenRouter / VLM Critic Boundaries
# =============================================================================


def test_openrouter_error_envelopes_json_retry_multimodal_tool_calls_and_no_secret_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reqs_seen: list[dict[str, Any]] = []
    handler_ref: dict[str, Any] = {"fn": None}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
            reqs_seen.append(payload)
            status, body = handler_ref["fn"](payload)
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        adapter = OpenRouterAdapter()
        # 1. Missing OPENROUTER_API_KEY -> shared_secret_missing=True, offline, zero network calls
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        eng_missing = EngineConfig(
            id="or-miss",
            name="OR",
            role="writer",
            adapter="openrouter",
            endpoint=f"http://127.0.0.1:{port}/api/v1",
        )
        pr_miss = adapter.probe(eng_missing)
        assert pr_miss.shared_secret_missing is True
        assert pr_miss.online is False
        assert reqs_seen == []

        # Set secret and verify zero secret leakage on upstream error
        secret_val = "sk-or-v1-adversarial-secret-999"
        monkeypatch.setenv("OPENROUTER_API_KEY", secret_val)
        eng = eng_missing.model_copy(update={"id": "or-live", "default_model": "anthropic/claude-3.5-sonnet"})

        # 2. HTTP 200 error envelope (dict and string) raises explicit RuntimeError, never IndexError
        handler_ref["fn"] = lambda p: (200, {"error": {"message": "Upstream rate limit", "code": 429}})
        with pytest.raises(RuntimeError, match="429.*Upstream rate limit") as exc_200_dict:
            adapter.chat(eng, [{"role": "user", "content": "hi"}])
        assert secret_val not in str(exc_200_dict.value)

        handler_ref["fn"] = lambda p: (200, {"error": "Upstream overloaded"})
        with pytest.raises(RuntimeError, match="Upstream overloaded"):
            adapter.chat(eng, [{"role": "user", "content": "hi"}])

        # Empty choices without error returns empty content cleanly (no IndexError)
        handler_ref["fn"] = lambda p: (200, {"model": "m", "choices": []})
        res_empty = adapter.chat(eng, [{"role": "user", "content": "hi"}])
        assert res_empty["content"] == ""
        assert res_empty["tool_calls"] == []

        # 3. Non-response_format HTTP 400 must NOT trigger json_mode retry
        calls = {"n": 0}

        def _bad_model_400(p: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            calls["n"] += 1
            return 400, {"error": {"message": "Unknown model id", "code": 400}}

        handler_ref["fn"] = _bad_model_400
        with pytest.raises(RuntimeError, match="Unknown model id") as exc_400:
            adapter.chat(eng, [{"role": "user", "content": "hi"}], json_mode=True)
        assert calls["n"] == 1
        assert secret_val not in str(exc_400.value)

        # 4. json_mode 422 retry path + already-multimodal message preservation
        img_p = tmp_path / "extra.png"
        img_p.write_bytes(_png_bytes(64, 64))
        mm_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect both"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ]
        prepared = prepare_openai_multimodal_messages(mm_msgs, images=[img_p])
        assert len(prepared[0]["content"]) == 3
        assert prepared[0]["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"

        attempts = {"n": 0}

        def _retry_422(p: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            attempts["n"] += 1
            if attempts["n"] == 1:
                assert "response_format" in p
                return 422, {"error": {"message": "structured_outputs not supported"}}
            assert "response_format" not in p
            return 200, {
                "model": p["model"],
                "choices": [{"message": {"content": '{"ok": true}'}}],
            }

        handler_ref["fn"] = _retry_422
        res_422 = adapter.chat(eng, mm_msgs, images=[img_p], json_mode=True)
        assert attempts["n"] == 2
        assert res_422["content"] == '{"ok": true}'

        # 5. Nested tool_calls normalization (dict args, None args, flat tool call) & Showrunner malformed JSON safety
        norm = _normalize_openai_tool_calls(
            [
                {"id": "tc_dict", "type": "function", "function": {"name": "inspect_studio_state", "arguments": {"page": 1}}},
                {"id": "tc_none", "type": "function", "function": {"name": "inspect_studio_state", "arguments": None}},
                {"name": "inspect_studio_state", "arguments": '{"page": 2}'},
            ]
        )
        assert len(norm) == 3
        assert all(tc["type"] == "function" and isinstance(tc["function"], dict) for tc in norm)
        assert norm[0]["function"]["arguments"] == {"page": 1}
        assert norm[1]["function"]["arguments"] == "{}"
        assert norm[2]["id"] == "call_3"

        # End-to-end Showrunner resilience when OpenRouter returns malformed tool JSON on step 1, then valid reply on step 2
        app = create_app(
            config_path=tmp_path / "studio.yaml",
            local_config_path=tmp_path / "studio.local.yaml",
            projects_dir=tmp_path / "projects",
        )
        app.state.config_manager.upsert_engine(eng)
        tc_client = TestClient(app)
        assert (
            tc_client.post(
                "/api/projects",
                json={"slug": "or-malformed", "title": "OR Test", "default_writer_engine_id": "or-live"},
            ).status_code
            == 201
        )
        sr_step = {"n": 0}

        def _sr_handler(p: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            sr_step["n"] += 1
            if sr_step["n"] == 1:
                return 200, {
                    "model": "anthropic/claude-3.5-sonnet",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_bad",
                                        "type": "function",
                                        "function": {
                                            "name": "update_project_metadata",
                                            "arguments": "{not-valid-json",
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                }
            return 200, {
                "model": "anthropic/claude-3.5-sonnet",
                "choices": [{"message": {"role": "assistant", "content": "Recovered gracefully."}}],
            }

        handler_ref["fn"] = _sr_handler
        sr_resp = tc_client.post(
            "/api/projects/or-malformed/showrunner/turn",
            json={"prompt": "Hello", "max_steps": 3},
        )
        assert sr_resp.status_code == 200
        assert "Recovered gracefully." in sr_resp.json()["content"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_openrouter_adapter_preserves_type_and_openai_compat_stays_compat() -> None:
    reg = EngineRegistry()
    assert isinstance(reg.get_writer_adapter("openrouter"), OpenRouterAdapter)
    assert isinstance(reg.get_writer_adapter("openai_compat"), OpenAICompatAdapter)
    assert reg.get_writer_adapter("openrouter").adapter_type == "openrouter"
    assert reg.get_writer_adapter("openai_compat").adapter_type == "openai_compat"
