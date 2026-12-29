"""Wave 13 tests: Open-Model Diffusers HTTP Worker, OpenAIImageAdapter open-model
execution & knob forwarding, centered radial_impact_5panel geometry, connected
double balloons (`linked_to`), and per-character curved SFX lettering (`curve`)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError

from panelpress.adapters.base import AdapterInpaintRequest, AdapterRenderRequest
from panelpress.adapters.cloud_image import (
    CloudHttpResponse,
    MaskValidationError,
    resolve_provider_model_id,
)
from panelpress.adapters.openai_image import OpenAIImageAdapter
from panelpress.app import create_app
from panelpress.compositor.koma import render_koma_page
from panelpress.compositor.lettering import (
    draw_balloon_bridge,
    draw_manga_balloon,
    draw_sfx,
    render_panel_lettering,
)
from panelpress.diffusers_worker import (
    DEFAULT_OPEN_DIFFUSERS_MODELS,
    InsufficientStorageError,
    TorchDiffusersBackend,
    WorkerGenerationRequest,
    WorkerGenerationResult,
    create_diffusers_worker_app,
    parse_size_string,
    resolve_worker_model_defaults,
    validate_worker_model_id,
)
from panelpress.model_registry import get_model_registry
from panelpress.models import Balloon, EngineConfig, Page, SfxItem, Slot
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W


class _MockDiffusersBackend:
    """Deterministic zero-GPU Diffusers worker backend recording exact received knobs."""

    def __init__(self, models: list[str] | None = None) -> None:
        self._models = list(models or DEFAULT_OPEN_DIFFUSERS_MODELS[:3])
        self.received: list[WorkerGenerationRequest] = []

    def list_models(self) -> list[str]:
        return list(self._models)

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "default_model": self._models[0],
            "loaded_model": self.received[-1].model if self.received else None,
            "loaded_mode": "inpaint" if (self.received and self.received[-1].mask_image is not None) else "t2i",
            "pipeline": "MockDiffusersPipeline",
            "cache_dir": "/dev/shm/mock_hf",
        }

    def generate(self, req: WorkerGenerationRequest) -> WorkerGenerationResult:
        self.received.append(req)
        im = Image.new("RGB", (req.width, req.height), (28, 42, 74))
        draw = ImageDraw.Draw(im)
        # Distinct marker color when masked inpaint is invoked
        accent = (235, 90, 120) if req.mask_image is not None else (40, 210, 190)
        draw.ellipse([req.width // 4, req.height // 4, (req.width * 3) // 4, (req.height * 3) // 4], fill=accent)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return WorkerGenerationResult(
            png_bytes=buf.getvalue(),
            model=req.model,
            width=req.width,
            height=req.height,
            seed=int(req.seed if req.seed is not None else 777),
            elapsed_sec=0.012,
            meta={
                "vram_peak_mib": 12100.5,
                "device": "cuda",
                "pipeline": "MockDiffusersPipeline",
                "steps": req.num_inference_steps or 28,
            },
        )


def _asgi_transport_for_client(client: TestClient):
    """Bridge `OpenAIImageAdapter`'s `CloudHttpTransport` directly to a FastAPI `TestClient`."""

    def _transport(req: Any, timeout: float) -> CloudHttpResponse:
        del timeout
        from urllib.parse import urlparse

        parsed = urlparse(req.full_url)
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        headers = {k: v for k, v in req.header_items()}
        resp = client.request(
            req.get_method(),
            path,
            headers=headers,
            content=req.data or b"",
        )
        return CloudHttpResponse(
            status=resp.status_code,
            body=resp.content,
            headers=dict(resp.headers),
        )

    return _transport


def test_wave13_diffusers_worker_and_openai_adapter_roundtrip_and_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _MockDiffusersBackend(
        [
            "Alpha-VLLM/Lumina-Image-2.0",
            "lodestones/Chroma1-HD",
            "playgroundai/playground-v2.5-1024px-aesthetic",
        ]
    )
    worker_app = create_diffusers_worker_app(
        default_model="Alpha-VLLM/Lumina-Image-2.0",
        api_key_env="TEST_DIFFUSERS_WORKER_KEY",
        backend=backend,
    )
    monkeypatch.setenv("TEST_DIFFUSERS_WORKER_KEY", "worker-secret-token-123")

    with TestClient(worker_app) as worker_client:
        # Health works unauthenticated and exposes advertised models
        h_resp = worker_client.get("/health")
        assert h_resp.status_code == 200
        assert h_resp.json()["ok"] is True
        assert h_resp.json()["auth_required"] is True

        # Auth boundary: missing or wrong Bearer token returns 401
        assert worker_client.get("/v1/models").status_code == 401
        assert worker_client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401

        # Edge cases: invalid size & corrupt base64 fail with 422
        bad_size = worker_client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer worker-secret-token-123"},
            json={"prompt": "test", "size": "32x32"},
        )
        assert bad_size.status_code == 422
        bad_b64 = worker_client.post(
            "/v1/images/generations",
            headers={"Authorization": "Bearer worker-secret-token-123"},
            json={"prompt": "test", "size": "512x512", "init_image": "data:image/png;base64,!!!invalid!!!"},
        )
        assert bad_b64.status_code == 422

        # Wire PanelPress's real OpenAIImageAdapter to the worker via ASGI transport
        adapter = OpenAIImageAdapter(transport=_asgi_transport_for_client(worker_client))
        eng = EngineConfig(
            id="runpod-open-diffusers",
            name="Open Diffusers Cloud Worker",
            role="image",
            adapter="openai_image",
            endpoint="http://worker.local:8000/v1",
            api_key_env="TEST_DIFFUSERS_WORKER_KEY",
            default_model="Alpha-VLLM/Lumina-Image-2.0",
        )

        # 1. Probe discovers models
        probe = adapter.probe(eng)
        assert probe.online is True
        assert probe.status == "online"
        assert "Alpha-VLLM/Lumina-Image-2.0" in probe.models
        assert "lodestones/Chroma1-HD" in probe.models

        # 2. Render with registry ID alias (`chroma_1_hd` -> `lodestones/Chroma1-HD`) + steps/CFG forwarded
        out_png = tmp_path / "chroma_panel.png"
        res = adapter.render_panel(
            eng,
            AdapterRenderRequest(
                job_id="w13_j1",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="ren_w13_1",
                out_path=out_png,
                width=832,
                height=1024,
                chunks=("Vaporwave skyline", "", "", ""),
                prompt="Vaporwave neon colonnade at dusk",
                negative_prompt="watermark, text",
                seed=4242,
                model="chroma_1_hd",
                sampler="DPM++ 2M AYS",
                steps=26,
                cfg_scale=4.5,
            ),
        )
        assert out_png.is_file()
        with Image.open(out_png) as im:
            assert im.size == (832, 1024) and im.mode == "RGB"
        assert res.model == "lodestones/Chroma1-HD"
        assert res.metadata["vram_peak_mib"] == 12100.5
        assert res.metadata["pipeline"] == "MockDiffusersPipeline"
        assert len(backend.received) == 1
        rec0 = backend.received[0]
        assert rec0.model == "lodestones/Chroma1-HD"
        assert rec0.num_inference_steps == 26
        assert rec0.guidance_scale == 4.5
        assert rec0.negative_prompt == "watermark, text"
        assert rec0.seed == 4242

        # 3. Directive 5 fail-fast mask validation BEFORE hitting the worker
        empty_mask = tmp_path / "empty_mask.png"
        Image.new("RGBA", (512, 512), (0, 0, 0, 0)).save(empty_mask, format="PNG")
        with pytest.raises(MaskValidationError):
            adapter.inpaint_panel(
                eng,
                AdapterInpaintRequest(
                    job_id="w13_bad_mask",
                    project_slug="demo",
                    page_number=1,
                    slot_id="s1",
                    panel_id="p1_s1",
                    render_id="ren_bad",
                    out_path=tmp_path / "never.png",
                    init_image_path=out_png,
                    mask_path=empty_mask,
                    is_masked=True,
                    width=512,
                    height=512,
                    chunks=("Fix hands", "", "", ""),
                    prompt="Fix hands",
                ),
            )
        assert len(backend.received) == 1  # Worker was NEVER called on invalid mask!

        # 4. Valid masked inpaint forwards mask + init_image + strength + steps
        good_mask = tmp_path / "good_mask.png"
        Image.new("RGBA", (512, 512), (255, 255, 255, 255)).save(good_mask, format="PNG")
        inpaint_out = tmp_path / "inpaint_out.png"
        inp_res = adapter.inpaint_panel(
            eng,
            AdapterInpaintRequest(
                job_id="w13_good_mask",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="ren_inp",
                out_path=inpaint_out,
                init_image_path=out_png,
                mask_path=good_mask,
                is_masked=True,
                width=512,
                height=512,
                chunks=("Refine skylight", "", "", ""),
                prompt="Refine skylight",
                model="lumina_image_2_0",
                sampler="DPM++ 2M AYS",
                steps=30,
                cfg_scale=4.0,
                strength=0.65,
            ),
        )
        assert inp_res.is_inpaint is True
        assert inp_res.sampler == "DPM++ 2M AYS"
        assert inp_res.metadata["vram_peak_mib"] == 12100.5
        assert inp_res.metadata["pipeline"] == "MockDiffusersPipeline"
        assert inpaint_out.is_file()
        assert len(backend.received) == 2
        rec1 = backend.received[1]
        assert rec1.model == "Alpha-VLLM/Lumina-Image-2.0"
        assert rec1.init_image is not None and rec1.mask_image is not None
        assert rec1.num_inference_steps == 30
        assert rec1.guidance_scale == 4.0

    # Unit checks for size parsing & per-model inference defaults
    assert parse_size_string("832x1024") == (832, 1024)
    assert parse_size_string("850x1050") == (832, 1024)  # 64px aligned
    with pytest.raises(ValueError):
        parse_size_string("not-a-size")
    assert resolve_worker_model_defaults("Alpha-VLLM/Lumina-Image-2.0")["steps"] == 30
    assert resolve_worker_model_defaults("lodestones/Chroma1-HD")["cfg"] == 4.5
    assert resolve_worker_model_defaults("black-forest-labs/FLUX.1-schnell")["supports_neg"] is False


def test_wave13_open_models_registered_for_openai_image_runtime() -> None:
    reg = get_model_registry()
    expected = {
        "lumina_image_2_0": "Alpha-VLLM/Lumina-Image-2.0",
        "chroma_1_hd": "lodestones/Chroma1-HD",
        "playground_v2_5": "playgroundai/playground-v2.5-1024px-aesthetic",
        "animagine_xl_4_0": "cagliostrolab/animagine-xl-4.0",
        "pixart_sigma_1024": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "sd_3_5_medium": "stabilityai/stable-diffusion-3.5-medium",
    }
    for spec_id, hf_id in expected.items():
        spec = reg.get(spec_id)
        assert spec is not None, f"Missing spec {spec_id}"
        assert "openai_image" in spec.runtime_compatibility
        assert spec.provider_model_id == hf_id
        assert resolve_provider_model_id(spec_id, adapter="openai_image", default_model="") == hf_id


def test_wave13_radial_impact_5panel_exact_horizontal_symmetry() -> None:
    meta = KOMA_TEMPLATES["radial_impact_5panel"]
    by_id = {sl["slot_id"]: sl for sl in meta["slots"]}
    s1, s2, s3, s4, s5 = by_id["s1"], by_id["s2"], by_id["s3"], by_id["s4"], by_id["s5"]

    # Center inset sits at exact page center X=640, Y=928
    assert (s5["bbox"][0] + s5["bbox"][2]) / 2.0 == PAGE_W / 2.0 == 640.0
    assert (s5["bbox"][1] + s5["bbox"][3]) / 2.0 == 928.0

    # Exact mirror symmetry across X=640 for top pair (s1, s2) and bottom pair (s3, s4)
    assert s1["bbox"][0] + s2["bbox"][2] == PAGE_W
    assert s1["bbox"][2] + s2["bbox"][0] == PAGE_W
    assert s3["bbox"][0] + s4["bbox"][2] == PAGE_W
    assert s3["bbox"][2] + s4["bbox"][0] == PAGE_W

    # Non-overlapping clean vertical gutter (>= 28px centered at X=640)
    assert s2["bbox"][0] - s1["bbox"][2] == 28
    assert (s1["bbox"][2] + s2["bbox"][0]) / 2.0 == 640.0
    assert s4["bbox"][0] - s3["bbox"][2] == 28
    assert (s3["bbox"][2] + s4["bbox"][0]) / 2.0 == 640.0

    # Mirror every polygon vertex across X=640
    s1_mirrored = sorted((PAGE_W - x, y) for x, y in s1["polygon"])
    assert s1_mirrored == sorted(s2["polygon"])
    s3_mirrored = sorted((PAGE_W - x, y) for x, y in s3["polygon"])
    assert s3_mirrored == sorted(s4["polygon"])


def test_wave13_connected_double_balloons_and_curved_sfx_compositing(tmp_path: Path) -> None:
    # 1. Schema validation for linked_to & curve
    b1 = Balloon(id="bal_a", speaker="Kira", text="Hold the line!", coords=(0.08, 0.08, 0.42, 0.28), lock_coords=True)
    b2 = Balloon(
        id="bal_b",
        speaker="Kira",
        text="Here comes the surge!",
        coords=(0.56, 0.10, 0.92, 0.30),
        lock_coords=True,
        linked_to="bal_a",
    )
    assert b2.linked_to == "bal_a"
    assert Balloon(speaker="Kira", text="Ok", linked_to="   ").linked_to is None

    sfx_arc = SfxItem(
        id="sfx_arc",
        text="WHOOOSH!",
        coords=(0.5, 0.78),
        color="#22D3EE",
        outline_color="#10131A",
        sfx_style="neon_glow",
        curve=0.7,
    )
    assert sfx_arc.curve == 0.7
    with pytest.raises(ValidationError):
        SfxItem(text="BOOM!", curve=1.5)
    with pytest.raises(ValidationError):
        SfxItem(text="BOOM!", curve=-1.5)

    # 2. Visual pixel verification: connected bridge paints white channel in gap between b1 & b2
    canvas = Image.new("RGB", (640, 640), (16, 22, 42))
    slot_meta = {"slot_id": "s1", "bbox": (0, 0, 640, 640), "polygon": [(0, 0), (640, 0), (640, 640), (0, 640)], "is_inset": False}
    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="character",
        balloons=[b1, b2],
        sfx=[sfx_arc],
    )
    summary = render_panel_lettering(canvas, slot_meta, slot, slot_rgb_override=canvas.copy())
    assert len(summary["resolved_balloons"]) == 2
    assert summary["resolved_balloons"][0]["draw_tail"] is True
    assert summary["resolved_balloons"][1]["linked_to"] == "bal_a"
    # Same speaker linked partner suppresses redundant tail
    assert summary["resolved_balloons"][1]["draw_tail"] is False
    assert summary["resolved_sfx"][0]["curve"] == 0.7

    # Gap between b1.x1 (~269) and b2.x0 (~358) around y~120 MUST contain white bridge pixels!
    gap_crop = np.asarray(canvas.crop((280, 95, 345, 145)), dtype=np.uint8)
    white_px = int(np.count_nonzero((gap_crop[:, :, 0] > 235) & (gap_crop[:, :, 1] > 235) & (gap_crop[:, :, 2] > 235)))
    assert white_px >= 120, f"Expected connected balloon bridge white channel in gap, found {white_px} px"

    # 3. Visual pixel verification: curved SFX arches UP for +0.8 vs dips DOWN for -0.8
    def _sfx_center_minus_edge_y(curve_val: float) -> float:
        im = Image.new("RGB", (480, 220), (0, 0, 0))
        d = ImageDraw.Draw(im)
        draw_sfx(d, "KRAKOOM!", (240.0, 110.0), color="#FF55AA", sfx_style="noir_ink", angle=0.0, curve=curve_val)
        arr = np.asarray(im, dtype=np.uint8)
        bright = np.max(arr, axis=2) > 80
        # Compare mean Y of center column strip vs outer left/right strips
        ys_c, _ = np.where(bright[:, 200:280])
        ys_l, _ = np.where(bright[:, 60:160])
        ys_r, _ = np.where(bright[:, 320:420])
        assert ys_c.size > 0 and ys_l.size > 0 and ys_r.size > 0
        edge_y = 0.5 * (float(np.mean(ys_l)) + float(np.mean(ys_r)))
        return float(np.mean(ys_c)) - edge_y

    up_delta = _sfx_center_minus_edge_y(0.85)
    down_delta = _sfx_center_minus_edge_y(-0.85)
    # Upward arch -> center Y is SMALLER (higher on page) than edges; downward swoop -> center Y is LARGER
    assert up_delta < -6.0, f"Expected upward SFX arch (center higher than edges), got delta={up_delta:.2f}"
    assert down_delta > 6.0, f"Expected downward SFX swoop (center lower than edges), got delta={down_delta:.2f}"

    # Thought-balloon bridge & single-char curved SFX edge cases never crash
    im_edge = Image.new("RGB", (512, 512), (20, 20, 30))
    tb1 = Balloon(id="t1", speaker="Vex", text="Wait...", style="thought", coords=(0.06, 0.1, 0.4, 0.3), lock_coords=True)
    tb2 = Balloon(id="t2", speaker="Vex", text="No way!", style="thought", coords=(0.56, 0.1, 0.92, 0.3), lock_coords=True, linked_to="t1")
    render_panel_lettering(
        im_edge,
        {"slot_id": "s1", "bbox": (0, 0, 512, 512), "polygon": [(0, 0), (512, 0), (512, 512), (0, 512)], "is_inset": False},
        Slot(slot_id="s1", panel_id="p_t", balloons=[tb1, tb2], sfx=[SfxItem(text="!", curve=0.9)]),
        slot_rgb_override=im_edge.copy(),
    )

    # Full page composite + API persistence + health capabilities
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["capabilities"]["open_model_diffusers_worker"] is True
        assert h["capabilities"]["connected_balloons"] is True
        assert h["capabilities"]["curved_sfx"] is True

        assert client.post("/api/projects", json={"slug": "w13-letter-api", "title": "Wave 13 Letter"}).status_code == 201
        r_patch = client.patch(
            "/api/projects/w13-letter-api/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [b1.model_dump(mode="json"), b2.model_dump(mode="json")],
                        "sfx": [sfx_arc.model_dump(mode="json")],
                    }
                }
            },
        )
        assert r_patch.status_code == 200
        saved_slot = r_patch.json()["page"]["slots"]["s1"]
        assert saved_slot["balloons"][1]["linked_to"] == "bal_a"
        assert saved_slot["sfx"][0]["curve"] == 0.7

        # Full B5 render on centered radial_impact_5panel
        out_b5 = tmp_path / "w13_b5.png"
        render_koma_page(
            Page(
                page_number=1,
                template_id="radial_impact_5panel",
                slots={
                    sid: (slot if sid == "s1" else Slot(slot_id=sid, panel_id=f"p1_{sid}"))
                    for sid in KOMA_TEMPLATES["radial_impact_5panel"]["slot_ids"]
                },
            ),
            str(out_b5),
            comic_title="WAVE 13",
            project_root=tmp_path,
        )
        with Image.open(out_b5) as b5_im:
            assert b5_im.size == (PAGE_W, PAGE_H) and b5_im.mode == "RGB"


def test_wave13_diffusers_worker_hardening_mask_n_security_and_cache_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _MockDiffusersBackend(["Alpha-VLLM/Lumina-Image-2.0"])
    worker_app = create_diffusers_worker_app(
        default_model="Alpha-VLLM/Lumina-Image-2.0",
        strict_models=True,
        backend=backend,
    )

    def _b64_png(im: Image.Image) -> str:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    init_uri = _b64_png(Image.new("RGB", (512, 512), (40, 50, 60)))
    empty_mask_uri = _b64_png(Image.new("RGBA", (512, 512), (0, 0, 0, 0)))
    tiny_mask_uri = _b64_png(Image.new("RGBA", (32, 32), (255, 255, 255, 255)))
    valid_mask_uri = _b64_png(Image.new("RGBA", (512, 512), (255, 255, 255, 255)))

    with TestClient(worker_app) as client:
        # Directive 5 directly on worker: empty mask, tiny mask, and mask without init_image fail fast 422
        assert client.post(
            "/v1/images/generations",
            json={"prompt": "fix hands", "size": "512x512", "init_image": init_uri, "mask": empty_mask_uri},
        ).status_code == 422
        assert client.post(
            "/v1/images/generations",
            json={"prompt": "fix hands", "size": "512x512", "init_image": init_uri, "mask": tiny_mask_uri},
        ).status_code == 422
        assert client.post(
            "/v1/images/generations",
            json={"prompt": "fix hands", "size": "512x512", "mask": valid_mask_uri},
        ).status_code == 422

        # Model path traversal & strict allowlist fail fast 422
        assert client.post(
            "/v1/images/generations",
            json={"prompt": "hi", "size": "512x512", "model": "/etc/passwd"},
        ).status_code == 422
        assert client.post(
            "/v1/images/generations",
            json={"prompt": "hi", "size": "512x512", "model": "../secret/model"},
        ).status_code == 422
        assert client.post(
            "/v1/images/generations",
            json={"prompt": "hi", "size": "512x512", "model": "other-org/unlisted-model"},
        ).status_code == 422
        assert len(backend.received) == 0

        # Multi-image `n=3` honors count and increments deterministic seed
        r_multi = client.post(
            "/v1/images/generations",
            json={"prompt": "comic skyline", "size": "512x512", "n": 3, "seed": 500},
        )
        assert r_multi.status_code == 200
        payload = r_multi.json()
        assert len(payload["data"]) == 3
        assert payload["meta"]["seeds"] == [500, 501, 502]
        assert len(backend.received) == 3

    # Unit checks for validate_worker_model_id, cache swap eviction & headroom guard (507)
    assert validate_worker_model_id("Alpha-VLLM/Lumina-Image-2.0") == "Alpha-VLLM/Lumina-Image-2.0"
    with pytest.raises(ValueError):
        validate_worker_model_id("file:///tmp/evil")

    cache_root = tmp_path / "hf_cache"
    old_model_dir = cache_root / "hub" / "models--Alpha-VLLM--Lumina-Image-2.0"
    old_model_dir.mkdir(parents=True)
    (old_model_dir / "weights.bin").write_bytes(b"fake")

    t_backend = TorchDiffusersBackend(
        default_model="Alpha-VLLM/Lumina-Image-2.0",
        cache_dir=cache_root,
        evict_cache_on_swap=True,
        min_cache_free_gb=10.0,
    )
    assert t_backend.status_snapshot()["evict_cache_on_swap"] is True
    assert "cache_free_gib" in t_backend.status_snapshot()
    t_backend._evict_model_cache_locked("Alpha-VLLM/Lumina-Image-2.0")
    assert not old_model_dir.exists()

    # Simulate low tmpfs headroom -> InsufficientStorageError (maps to HTTP 507 on worker endpoint)
    import shutil as _shutil

    monkeypatch.setattr(_shutil, "disk_usage", lambda _p: _shutil._ntuple_diskusage(100, 99, 1024**3))
    with pytest.raises(InsufficientStorageError):
        t_backend._check_cache_headroom_locked("lodestones/Chroma1-HD")


def test_wave13_bridge_edge_cases_and_curved_sfx_tight_bounds() -> None:
    # 1. Overlapping speech balloons fuse seamlessly with 0 interior black seam pixels
    im_ov = Image.new("RGB", (500, 300), (20, 30, 50))
    d_ov = ImageDraw.Draw(im_ov)
    box_a = (60.0, 80.0, 260.0, 200.0)
    box_b = (230.0, 90.0, 430.0, 210.0)
    draw_manga_balloon(d_ov, "First", "Nova", box_a, (160, 260), draw_text=False)
    draw_manga_balloon(d_ov, "Second", "Nova", box_b, (330, 260), draw_tail=False, draw_text=False)
    draw_balloon_bridge(d_ov, box_a, box_b)
    ov_crop = np.asarray(im_ov.crop((235, 134, 258, 156)), dtype=np.uint8)
    assert int(np.count_nonzero(np.max(ov_crop, axis=2) < 80)) == 0

    # 2. Wide shout starburst bridge penetrates past 0.90*rx valleys (0 dark teeth in channel)
    im_sh = Image.new("RGB", (700, 300), (20, 30, 50))
    d_sh = ImageDraw.Draw(im_sh)
    sa = (20.0, 60.0, 300.0, 220.0)
    sb = (380.0, 60.0, 660.0, 220.0)
    draw_manga_balloon(d_sh, "HEY!", "Nova", sa, (160, 280), style="shout", draw_text=False)
    draw_manga_balloon(d_sh, "NOW!", "Nova", sb, (520, 280), style="shout", draw_tail=False, draw_text=False)
    draw_balloon_bridge(d_sh, sa, sb, style_a="shout", style_b="shout")
    sh_band = np.asarray(im_sh.crop((285, 134, 395, 146)), dtype=np.uint8)
    assert int(np.count_nonzero(np.max(sh_band, axis=2) < 120)) == 0

    # 3. Overlapping thought clouds fuse cleanly without dark interior dots
    im_th = Image.new("RGB", (500, 300), (20, 30, 50))
    d_th = ImageDraw.Draw(im_th)
    draw_manga_balloon(d_th, "Hmm", "Nova", box_a, (160, 260), style="thought", draw_text=False)
    draw_manga_balloon(d_th, "Wait", "Nova", box_b, (330, 260), style="thought", draw_tail=False, draw_text=False)
    draw_balloon_bridge(d_th, box_a, box_b, style_a="thought", style_b="thought")
    th_crop = np.asarray(im_th.crop((235, 134, 258, 156)), dtype=np.uint8)
    assert int(np.count_nonzero(np.max(th_crop, axis=2) < 80)) == 0

    # 4. Whisper bridge uses dashed edges rather than a continuous solid line
    im_wh = Image.new("RGB", (600, 300), (20, 30, 50))
    d_wh = ImageDraw.Draw(im_wh)
    wa = (40.0, 60.0, 240.0, 200.0)
    wb = (360.0, 60.0, 560.0, 200.0)
    draw_manga_balloon(d_wh, "psst", "Nova", wa, (140, 260), style="whisper", draw_text=False)
    draw_manga_balloon(d_wh, "quiet", "Nova", wb, (460, 260), style="whisper", draw_tail=False, draw_text=False)
    draw_balloon_bridge(d_wh, wa, wb, style_a="whisper", style_b="whisper")
    wh_top = np.asarray(im_wh.crop((255, 114, 345, 128)), dtype=np.uint8)
    col_has_edge = np.any((wh_top[:, :, 0] < 120) & (wh_top[:, :, 0] > 40) & (wh_top[:, :, 2] > 80), axis=0)
    assert 0.35 <= float(np.mean(col_has_edge)) <= 0.78

    # 5. Multiple id-less dict balloons linking to the same target all connect & suppress redundant tails
    im_nid = Image.new("RGB", (640, 480), (15, 20, 35))
    smeta = {"slot_id": "s1", "bbox": (0, 0, 640, 480), "polygon": [(0, 0), (640, 0), (640, 480), (0, 480)], "is_inset": False}
    pdata = {
        "slot_id": "s1",
        "panel_id": "p1_s1",
        "panel_type": "character",
        "dialogue": [
            {"id": "bal_1", "speaker": "A", "text": "One", "coords": [0.35, 0.08, 0.65, 0.28], "lock_coords": True},
            {"speaker": "A", "text": "Two", "coords": [0.04, 0.45, 0.34, 0.65], "lock_coords": True, "linked_to": "bal_1"},
            {"speaker": "A", "text": "Three", "coords": [0.66, 0.45, 0.96, 0.65], "lock_coords": True, "linked_to": "bal_1"},
        ],
    }
    res_nid = render_panel_lettering(im_nid, smeta, pdata, slot_rgb_override=im_nid.copy())
    assert [b["draw_tail"] for b in res_nid["resolved_balloons"]] == [True, False, False]

    # 6. Short high-scale curved SFX stays centered without patch clipping, and scaled curved burst clamps inside panel
    im_s = Image.new("RGB", (500, 300), (0, 0, 0))
    draw_sfx(ImageDraw.Draw(im_s), "!!", (250.0, 150.0), scale=2.0, curve=1.0, sfx_style="neon_glow", angle=0.0)
    arr_s = np.asarray(im_s, dtype=np.uint8)
    _, xs_s = np.where(np.max(arr_s, axis=2) > 5)
    assert abs(0.5 * (float(xs_s.min()) + float(xs_s.max())) - 250.0) < 8.0

    im_p = Image.new("RGB", (640, 640), (10, 12, 20))
    slot_big = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        sfx=[SfxItem(text="KABOOM!", coords=(0.5, 0.08), scale=1.8, curve=0.9, sfx_style="impact_burst")],
    )
    summ_big = render_panel_lettering(
        im_p,
        {"slot_id": "s1", "bbox": (0, 0, 640, 640), "polygon": [(0, 0), (640, 0), (640, 640), (0, 640)], "is_inset": False},
        slot_big,
        slot_rgb_override=im_p.copy(),
    )
    arr_p = np.asarray(im_p, dtype=np.uint8)
    ys_p, _ = np.where(np.max(np.abs(arr_p.astype(int) - np.array([10, 12, 20])), axis=2) > 20)
    assert int(ys_p.min()) >= 5
    rep_box = summ_big["resolved_sfx"][0]["canvas_bbox"]
    assert abs(rep_box[1] - float(ys_p.min())) <= 8.0
    assert abs(rep_box[3] - float(ys_p.max())) <= 8.0
