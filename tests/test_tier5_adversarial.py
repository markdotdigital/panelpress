"""Tier 5 white-box adversarial regression tests for PanelPress Wave 1."""

from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    extract_mask_luma,
)
from panelpress.adapters.blueprint import BlueprintAdapter
from panelpress.adapters.drawthings_client import DrawThingsGrpcAdapter
from panelpress.adapters.drawthings_grpc import encode_mask_to_ccv_tensor
from panelpress.adapters.registry import _BuiltinBlueprintProbeAdapter
from panelpress.app import create_app
from panelpress.approval_gate import clear_headroom_cache
from panelpress.compositor.export import extract_512_audit_crop
from panelpress.compositor.lettering import render_panel_lettering
from panelpress.config import ConfigManager, ConfigWriteError
from panelpress.models import (
    ActionPlan,
    Balloon,
    EngineConfig,
    InpaintRequest,
    PanelRender,
    PlannedAction,
)
from panelpress.render_service import MaskValidationError, prepare_inpaint_mask_image

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def _make_client(
    tmp_path: Path,
    *,
    base_yaml: Path | None = None,
    local_yaml: Path | None = None,
    projects_dir: Path | None = None,
) -> tuple[TestClient, Path, Path, Path]:
    cfg_path = base_yaml or (tmp_path / "studio.yaml")
    if not cfg_path.exists():
        cfg_path.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    loc_path = local_yaml or (tmp_path / "studio.local.yaml")
    proj_dir = projects_dir or (tmp_path / "projects")
    app = create_app(
        config_path=cfg_path,
        local_config_path=loc_path,
        projects_dir=proj_dir,
    )
    return TestClient(app), cfg_path, loc_path, proj_dir


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _decode_ccv_mask(tensor: bytes) -> np.ndarray:
    hdr = struct.unpack("<17I", tensor[:68])
    h, w = hdr[5], hdr[6]
    return np.frombuffer(tensor[68:], dtype=np.uint8).reshape((h, w))


# ---------------------------------------------------------------------------
# 1. Palette (mode="P") mask with transparency must not invert
# ---------------------------------------------------------------------------


def test_t5_grpc_palette_transparency_mask_not_inverted(tmp_path: Path) -> None:
    pal_im = Image.new("P", (64, 64), 0)
    # Index 0 = white RGB (transparent background), Index 1 = black RGB (opaque center)
    palette = [255, 255, 255, 0, 0, 0] + [0] * (256 * 3 - 6)
    pal_im.putpalette(palette)
    pal_im.info["transparency"] = 0
    for y in range(16, 48):
        for x in range(16, 48):
            pal_im.putpixel((x, y), 1)

    p_path = tmp_path / "pal_mask.png"
    pal_im.save(p_path, format="PNG", transparency=0)

    tensor = encode_mask_to_ccv_tensor(p_path, width=64, height=64)
    arr = _decode_ccv_mask(tensor)
    assert arr[0, 0] == 0
    assert arr[32, 32] == 2

    # Also verify palette transparency survives downscale resize without inversion
    big_pal = Image.new("P", (128, 128), 0)
    big_pal.putpalette(palette)
    big_pal.info["transparency"] = 0
    for y in range(32, 96):
        for x in range(32, 96):
            big_pal.putpixel((x, y), 1)
    big_path = tmp_path / "big_pal_mask.png"
    big_pal.save(big_path, format="PNG", transparency=0)

    tensor2 = encode_mask_to_ccv_tensor(big_path, width=64, height=64)
    arr2 = _decode_ccv_mask(tensor2)
    assert arr2[0, 0] == 0
    assert arr2[32, 32] == 2


# ---------------------------------------------------------------------------
# 2. Uniform semi-transparent / zero alpha falls back to luminance across all 5 mask paths
# ---------------------------------------------------------------------------


def test_t5_uniform_semitransparent_alpha_falls_back_to_luminance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    init_path = tmp_path / "init.png"
    Image.new("RGB", (256, 256), (40, 60, 80)).save(init_path, format="PNG")

    # Case A: uniform alpha=(200,200) with all-black RGB -> rejected (<100 active px)
    black_semi = Image.new("RGBA", (256, 256), (0, 0, 0, 200))
    black_semi_path = tmp_path / "black_semi.png"
    black_semi.save(black_semi_path, format="PNG")
    black_b64 = base64.b64encode(_png_bytes(black_semi)).decode("ascii")

    # Path 1: render_service.prepare_inpaint_mask_image
    with pytest.raises(MaskValidationError, match="0 active pixels"):
        prepare_inpaint_mask_image(
            req=InpaintRequest(mask_b64=black_b64),
            pdir=tmp_path,
            init_image_path=init_path,
            target_width=256,
            target_height=256,
        )

    # Path 2: drawthings_grpc.encode_mask_to_ccv_tensor
    with pytest.raises(ValueError, match="0 active pixels"):
        encode_mask_to_ccv_tensor(black_semi_path, width=256, height=256)

    # Path 3: BlueprintAdapter.inpaint_panel
    bp = BlueprintAdapter()
    eng_bp = bp.probe.__self__ if hasattr(bp.probe, "__self__") else None
    del eng_bp
    from panelpress.models import EngineConfig

    bp_cfg = EngineConfig(id="bp", name="BP", role="image", adapter="blueprint")
    with pytest.raises(ValueError, match="at least 100 active pixels"):
        bp.inpaint_panel(
            bp_cfg,
            AdapterInpaintRequest(
                job_id="j1",
                project_slug="p",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="r1",
                out_path=tmp_path / "out_bp.png",
                width=256,
                height=256,
                chunks=("a", "b", "c", "d"),
                init_image_path=init_path,
                mask_path=black_semi_path,
                is_masked=True,
            ),
        )

    # Path 4: registry._BuiltinBlueprintProbeAdapter.inpaint_panel (extract_mask_luma returns all-zero L)
    with extract_mask_luma(black_semi) as luma_black:
        assert np.count_nonzero(np.asarray(luma_black) > 127) == 0

    # Case B: uniform alpha=(0,0) with white RGB stays empty (0 active px) so transparent masks never leak RGB
    white_zero_a = Image.new("RGBA", (256, 256), (255, 255, 255, 0))
    with extract_mask_luma(white_zero_a) as luma_zero:
        assert np.count_nonzero(np.asarray(luma_zero) > 127) == 0

    # Case C: uniform semi-transparent alpha=(200,200) with 225 white RGB pixels (15x15) -> accepted via luminance fallback
    white_semi_a = Image.new("RGBA", (256, 256), (0, 0, 0, 200))
    for y in range(20, 35):
        for x in range(20, 35):
            white_semi_a.putpixel((x, y), (255, 255, 255, 200))
    white_semi_path = tmp_path / "white_semi_alpha.png"
    white_semi_a.save(white_semi_path, format="PNG")
    white_b64 = base64.b64encode(_png_bytes(white_semi_a)).decode("ascii")

    # Path 1: render_service
    is_masked, _, pending = prepare_inpaint_mask_image(
        req=InpaintRequest(mask_b64=white_b64),
        pdir=tmp_path,
        init_image_path=init_path,
        target_width=256,
        target_height=256,
    )
    assert is_masked is True
    assert pending is not None
    pending.close()

    # Path 2: drawthings_grpc
    ccv = encode_mask_to_ccv_tensor(white_semi_path, width=256, height=256)
    arr = _decode_ccv_mask(ccv)
    assert int(np.count_nonzero(arr == 2)) == 225

    # Path 3: BlueprintAdapter
    bp_out = tmp_path / "bp_inpaint.png"
    res_bp = bp.inpaint_panel(
        bp_cfg,
        AdapterInpaintRequest(
            job_id="j2",
            project_slug="p",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r2",
            out_path=bp_out,
            width=256,
            height=256,
            chunks=("a", "b", "c", "d"),
            init_image_path=init_path,
            mask_path=white_semi_path,
            is_masked=True,
        ),
    )
    assert res_bp.image_path.is_file()

    # Path 4: _BuiltinBlueprintProbeAdapter
    builtin = _BuiltinBlueprintProbeAdapter()
    builtin_out = tmp_path / "builtin_inpaint.png"
    res_builtin = builtin.inpaint_panel(
        bp_cfg,
        AdapterInpaintRequest(
            job_id="j3",
            project_slug="p",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r3",
            out_path=builtin_out,
            width=256,
            height=256,
            chunks=("a", "b", "c", "d"),
            init_image_path=init_path,
            mask_path=white_semi_path,
            is_masked=True,
        ),
    )
    assert res_builtin.image_path.is_file()

    # Path 5: DrawThingsGrpcAdapter.inpaint_panel preserves luminance mask for Qwen composite
    import panelpress.adapters.drawthings_client as dt_client
    from panelpress.models import DeviceLimits

    init_qwen = tmp_path / "init_qwen.png"
    Image.new("RGB", (768, 768), (40, 60, 80)).save(init_qwen, format="PNG")
    mask_qwen = Image.new("RGBA", (768, 768), (0, 0, 0, 200))
    for y in range(40, 80):
        for x in range(40, 80):
            mask_qwen.putpixel((x, y), (255, 255, 255, 200))
    mask_qwen_path = tmp_path / "mask_qwen.png"
    mask_qwen.save(mask_qwen_path, format="PNG")

    def fake_inpaint_dt(**kwargs: object) -> dict[str, object]:
        out_p = Path(str(kwargs["out_path"]))
        Image.new("RGB", (512, 512), (220, 40, 40)).save(out_p, format="PNG")
        return {"images": [str(out_p)], "protocol": "grpc"}

    monkeypatch.setattr(
        dt_client,
        "probe_drawthings",
        lambda *a, **kw: EngineProbeResult(
            engine_id="dt1",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            active_model="qwen_image_2.1_q6p.ckpt",
            models=["qwen_image_2.1_q6p.ckpt"],
            inventory={"files": []},
        ),
    )
    monkeypatch.setattr(dt_client, "inpaint_on_drawthings", fake_inpaint_dt)

    dt_adapter = DrawThingsGrpcAdapter()
    dt_cfg = EngineConfig(
        id="dt1",
        name="DT",
        role="image",
        adapter="draw_things_grpc",
        endpoint="127.0.0.1:7859",
        default_model="qwen_image_2.1_q6p.ckpt",
        device_limits=DeviceLimits(downscale_qwen=True),
    )
    dt_out = tmp_path / "dt_inpaint.png"
    dt_adapter.inpaint_panel(
        dt_cfg,
        AdapterInpaintRequest(
            job_id="j4",
            project_slug="p",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r4",
            out_path=dt_out,
            width=768,
            height=768,
            chunks=("a", "b", "c", "d"),
            model="qwen_image_2.1_q6p.ckpt",
            init_image_path=init_qwen,
            mask_path=mask_qwen_path,
            is_masked=True,
        ),
    )
    with Image.open(dt_out) as comp_im:
        # Outside mask (0,0) stays init color (40,60,80); inside mask (60,60) receives inpaint (220,40,40)
        assert comp_im.getpixel((0, 0)) == (40, 60, 80)
        assert comp_im.getpixel((60, 60)) == (220, 40, 40)


# ---------------------------------------------------------------------------
# 3. Corrupt panel PNG -> HTTP 422 + crop_out path traversal guard
# ---------------------------------------------------------------------------


def test_t5_corrupt_panel_png_returns_422_on_crop_inpaint_composite(
    tmp_path: Path,
) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    create = client.post("/api/projects", json={"slug": "corrupt-png", "title": "Corrupt"})
    assert create.status_code == 201

    ren = client.post("/api/projects/corrupt-png/slots/s1/render", json={})
    assert ren.status_code == 200
    rel_img = ren.json()["render"]["image_path"]
    (proj_dir / "corrupt-png" / rel_img).write_bytes(b"CORRUPT_NOT_A_PNG")

    assert client.post("/api/projects/corrupt-png/slots/s1/crop", json={}).status_code == 422
    assert (
        client.post(
            "/api/projects/corrupt-png/slots/s1/inpaint",
            json={"region": "full_img2img"},
        ).status_code
        == 422
    )
    assert client.post("/api/projects/corrupt-png/pages/1/composite", json={}).status_code == 422
    assert client.post("/api/projects/corrupt-png/export/pdf", json={}).status_code == 422
    assert client.post("/api/projects/corrupt-png/export/continuity").status_code == 422


def test_t5_crop_rejects_render_id_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Invalid render_id"):
        PanelRender(
            render_id="../../escaped",
            image_path="panels/p1_s1.png",
            width=768,
            height=768,
            seed=1,
            engine_id="blueprint-local",
        )

    client, _, _, proj_dir = _make_client(tmp_path)
    assert client.post("/api/projects", json={"slug": "trav", "title": "Trav"}).status_code == 201
    ren = client.post("/api/projects/trav/slots/s1/render", json={})
    assert ren.status_code == 200

    # Tamper project.json on disk with a path-traversal render_id
    pjson_path = proj_dir / "trav" / "project.json"
    raw = json.loads(pjson_path.read_text(encoding="utf-8"))
    raw["pages"][0]["slots"]["s1"]["active_render_id"] = "../../escaped"
    raw["pages"][0]["slots"]["s1"]["renders"][0]["render_id"] = "../../escaped"
    pjson_path.write_text(json.dumps(raw), encoding="utf-8")

    resp = client.post("/api/projects/trav/slots/s1/crop", json={})
    assert resp.status_code == 422
    assert not (proj_dir / "escaped_crop_512.png").exists()

    # Also test endpoint-level resolve_safe_repo_path guard directly via model_construct
    store = client.app.state.project_store  # type: ignore[attr-defined]
    real_get = store.get_project
    crafted_proj = real_get("trav") if False else None
    del crafted_proj
    pjson_path.write_text(
        pjson_path.read_text(encoding="utf-8").replace('"../../escaped"', '"ren_ok"'),
        encoding="utf-8",
    )
    valid_proj = store.get_project("trav")
    bad_render = PanelRender.model_construct(
        render_id="../../escaped2",
        image_path=valid_proj.pages[0].slots["s1"].renders[0].image_path,
        width=768,
        height=768,
        seed=1,
        engine_id="blueprint-local",
    )
    valid_proj.pages[0].slots["s1"].renders = [bad_render]
    valid_proj.pages[0].slots["s1"].active_render_id = "../../escaped2"
    store.get_project = lambda _slug: valid_proj  # type: ignore[method-assign]
    resp_403 = client.post("/api/projects/trav/slots/s1/crop", json={})
    assert resp_403.status_code == 403
    assert not (proj_dir / "escaped2_crop_512.png").exists()


# ---------------------------------------------------------------------------
# 4. Docker clean-room mount & ConfigManager directory guard
# ---------------------------------------------------------------------------


def test_t5_config_manager_directory_local_yaml_raises_clear_config_error(
    tmp_path: Path,
) -> None:
    base_yaml = tmp_path / "studio.yaml"
    base_yaml.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    dir_local = tmp_path / "studio.local.yaml"
    dir_local.mkdir()

    mgr = ConfigManager(config_path=base_yaml, local_config_path=dir_local)
    with pytest.raises(ConfigWriteError, match="is a directory"):
        mgr.load()

    compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "./config:/app/config:rw" in compose_txt
    assert "/app/config/studio.local.yaml" in compose_txt
    assert "./studio.local.yaml:/app/studio.local.yaml:ro" not in compose_txt

    dockerfile_txt = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "HEALTHCHECK" in dockerfile_txt
    assert "/api/health" in dockerfile_txt
    assert "COPY scripts/ ./scripts/" in dockerfile_txt


# ---------------------------------------------------------------------------
# 5. DELETE /pages/{n} and reorder_pages clear stale composite_path
# ---------------------------------------------------------------------------


def test_t5_delete_and_reorder_pages_clear_stale_composite_path(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    assert (
        client.post(
            "/api/projects",
            json={"slug": "delcomp", "title": "DelComp", "page_count": 2},
        ).status_code
        == 201
    )

    assert client.post("/api/projects/delcomp/pages/1/composite", json={}).status_code == 200
    assert client.post("/api/projects/delcomp/pages/2/composite", json={}).status_code == 200
    assert (proj_dir / "delcomp" / "pages" / "page_001.png").is_file()
    assert (proj_dir / "delcomp" / "pages" / "page_002.png").is_file()

    # Reorder [2, 1] -> both shifted pages must clear composite_path
    reord = client.patch("/api/projects/delcomp/pages/1", json={"new_order": [2, 1]})
    assert reord.status_code == 200
    pages_after_reord = reord.json()["project"]["pages"]
    assert pages_after_reord[0]["composite_path"] is None
    assert pages_after_reord[1]["composite_path"] is None

    # Re-composite both pages, then delete page 1 -> new page 1 must not inherit pages/page_002.png
    assert client.post("/api/projects/delcomp/pages/1/composite", json={}).status_code == 200
    assert client.post("/api/projects/delcomp/pages/2/composite", json={}).status_code == 200
    del_resp = client.delete("/api/projects/delcomp/pages/1")
    assert del_resp.status_code == 200
    pages_after_del = del_resp.json()["project"]["pages"]
    assert len(pages_after_del) == 1
    assert pages_after_del[0]["page_number"] == 1
    assert pages_after_del[0]["composite_path"] is None
    assert not (proj_dir / "delcomp" / "pages" / "page_002.png").exists()


# ---------------------------------------------------------------------------
# 6. extract_512_audit_crop non-finite crop_center + raw JSON NaN -> 422
# ---------------------------------------------------------------------------


def test_t5_extract_512_audit_crop_rejects_nan_and_inf(tmp_path: Path) -> None:
    src = tmp_path / "src.png"
    Image.new("RGB", (640, 640), (10, 20, 30)).save(src, format="PNG")
    out = tmp_path / "crop.png"

    for bad_cc in [(float("nan"), 0.5), (float("inf"), 0.5), (0.5, -float("inf"))]:
        with pytest.raises(ValueError, match="finite"):
            extract_512_audit_crop(src, bad_cc, out)
        assert not out.exists()

    client, _, _, _ = _make_client(tmp_path)
    assert client.post("/api/projects", json={"slug": "nanproj", "title": "NaN"}).status_code == 201
    assert client.post("/api/projects/nanproj/slots/s1/render", json={}).status_code == 200

    raw_resp = client.post(
        "/api/projects/nanproj/slots/s1/crop",
        content=b'{"crop_center": [NaN, 0.5]}',
        headers={"Content-Type": "application/json"},
    )
    assert raw_resp.status_code == 422


# ---------------------------------------------------------------------------
# 7. lettering.py None width/height + tiny locked rect clamping
# ---------------------------------------------------------------------------


def test_t5_lettering_none_width_height_and_tiny_locked_rect_clamp() -> None:
    canvas = Image.new("RGB", (1280, 1816), (20, 24, 34))
    slot_spec = {"slot_id": "s1", "bbox": (40, 80, 1240, 980)}

    summary1 = render_panel_lettering(
        canvas,
        slot_spec,
        {
            "dialogue": [
                {
                    "speaker": "Kenji",
                    "text": "Hello world",
                    "coords": [0.2, 0.2],
                    "width": None,
                    "height": None,
                },
                {
                    "speaker": "Narrator",
                    "text": "03:14 UTC",
                    "coords": [0.05, 0.05],
                    "width": 0,
                    "height": None,
                },
            ]
        },
    )
    assert len(summary1["resolved_balloons"]) == 2

    # Tiny locked rect -> clamped to >= 84x44 and inside panel [0, pw] x [0, ph]
    splash_slot = {"slot_id": "s1", "bbox": (0, 0, 728, 1212)}
    summary2 = render_panel_lettering(
        canvas,
        splash_slot,
        {
            "dialogue": [
                Balloon(
                    speaker="Alice",
                    text="This is a long dialogue line inside a tiny rect",
                    coords=(0.1, 0.1, 0.14, 0.14),
                    lock_coords=True,
                ),
                Balloon(
                    speaker="Bob",
                    text="Corner clamp test",
                    coords=(0.95, 0.96, 0.99, 0.99),
                    lock_coords=True,
                ),
            ]
        },
    )
    b0 = summary2["resolved_balloons"][0]["local_bbox"]
    assert (b0[2] - b0[0]) >= 84.0
    assert (b0[3] - b0[1]) >= 44.0

    b1 = summary2["resolved_balloons"][1]["local_bbox"]
    assert (b1[2] - b1[0]) >= 84.0
    assert (b1[3] - b1[1]) >= 44.0
    assert b1[0] >= 0.0 and b1[2] <= 728.0
    assert b1[1] >= 0.0 and b1[3] <= 1212.0
    canvas.close()


# ---------------------------------------------------------------------------
# 8. DELETE /api/engines/{id}/approval syncs cached headroom.approval state
# ---------------------------------------------------------------------------


def test_t5_delete_approval_syncs_cached_headroom_approval_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_headroom_cache()
    client, _, _, _ = _make_client(tmp_path)

    create_resp = client.post(
        "/api/engines",
        json={
            "id": "prot1",
            "name": "Protected DT",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "127.0.0.1:7859",
            "guard_policy": {
                "headroom_url": "http://127.0.0.1:7865/status",
                "require_human_approval": True,
                "require_ac": True,
                "require_lid_open": True,
                "min_free_gb": 6.0,
                "safety_margin_gb": 4.0,
            },
        },
    )
    assert create_resp.status_code == 201

    registry = client.app.state.engine_registry  # type: ignore[attr-defined]
    dt_adapter = registry.get_image_adapter("draw_things_grpc")
    monkeypatch.setattr(
        dt_adapter,
        "probe",
        lambda eng: EngineProbeResult(
            engine_id=eng.id,
            adapter=eng.adapter,
            status="online",
            online=True,
            url=eng.endpoint,
            active_model="sdxl.ckpt",
        ),
    )
    import panelpress.approval_gate as ag

    monkeypatch.setattr(
        ag,
        "probe_node_headroom",
        lambda *a, **kw: {
            "reachable": True,
            "power_source": "ac",
            "lid_closed": False,
            "memory_available_gb": 32.0,
            "lmstudio_loaded_models": [],
        },
    )

    assert client.post("/api/engines/prot1/probe").status_code == 200
    grant = client.post(
        "/api/engines/prot1/approval",
        json={"action": "grant", "scope": "window", "duration_minutes": 30},
    )
    assert grant.status_code == 200

    rev = client.delete("/api/engines/prot1/approval")
    assert rev.status_code == 200

    engines = client.get("/api/engines").json()["engines"]
    prot = next(e for e in engines if e["id"] == "prot1")
    assert prot["approval"]["approved"] is False
    assert prot["last_probe"]["status"] == "approval_needed"
    assert prot["last_probe"]["headroom"]["approval"]["approved"] is False


# ---------------------------------------------------------------------------
# 9. PATCH /api/engines/{id} clears nullable fields + returns 422 jsonable
# ---------------------------------------------------------------------------


def test_t5_patch_engine_clears_nullable_fields_and_returns_422_jsonable(
    tmp_path: Path,
) -> None:
    client, base_yaml, local_yaml, _ = _make_client(tmp_path)
    create_resp = client.post(
        "/api/engines",
        json={
            "id": "ol1",
            "name": "Ollama Writer",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
            "default_model": "llama3",
        },
    )
    assert create_resp.status_code == 201
    assert create_resp.json()["engine"]["default_model"] == "llama3"

    # Clear nullable field via explicit null
    cleared = client.patch("/api/engines/ol1", json={"default_model": None})
    assert cleared.status_code == 200
    assert cleared.json()["engine"]["default_model"] is None

    reloaded = ConfigManager(config_path=base_yaml, local_config_path=local_yaml).load()
    ol1 = next(e for e in reloaded.engines if e.id == "ol1")
    assert ol1.default_model is None

    # Non-nullable field cannot be null -> 422
    bad_null = client.patch("/api/engines/ol1", json={"enabled": None})
    assert bad_null.status_code == 422

    # Cross-role adapter mismatch -> 422 jsonable ValidationError
    bad_role = client.patch("/api/engines/ol1", json={"adapter": "draw_things_grpc"})
    assert bad_role.status_code == 422
    assert isinstance(bad_role.json()["detail"], list)


# ---------------------------------------------------------------------------
# 10. Adapter RuntimeError returns clean 502 JSON, never 500
# ---------------------------------------------------------------------------


def test_t5_render_adapter_runtime_error_returns_clean_json_error_not_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, _, _ = _make_client(tmp_path)
    assert client.post("/api/projects", json={"slug": "boom", "title": "Boom"}).status_code == 201

    # First produce a valid render so we can also test /inpaint failure
    ok_ren = client.post("/api/projects/boom/slots/s1/render", json={})
    assert ok_ren.status_code == 200

    registry = client.app.state.engine_registry  # type: ignore[attr-defined]
    bp = registry.get_image_adapter("blueprint")

    def boom_render(*_a: object, **_kw: object) -> object:
        raise RuntimeError("boom from render adapter")

    def boom_inpaint(*_a: object, **_kw: object) -> object:
        raise RuntimeError("boom from inpaint adapter")

    monkeypatch.setattr(bp, "render_panel", boom_render)
    monkeypatch.setattr(bp, "inpaint_panel", boom_inpaint)

    r_resp = client.post("/api/projects/boom/slots/s1/render", json={})
    assert r_resp.status_code == 502
    assert "boom from render adapter" in r_resp.json()["detail"]

    i_resp = client.post(
        "/api/projects/boom/slots/s1/inpaint",
        json={"region": "full_img2img"},
    )
    assert i_resp.status_code == 502
    assert "boom from inpaint adapter" in i_resp.json()["detail"]


# ---------------------------------------------------------------------------
# 11 & 12. B5Canvas SSE mask guard & .gitignore tsbuildinfo / config hygiene
# ---------------------------------------------------------------------------


def test_t5_b5canvas_sse_mask_guard_and_repo_gitignore() -> None:
    b5 = (REPO_ROOT / "frontend" / "src" / "components" / "B5Canvas.tsx").read_text(
        encoding="utf-8"
    )
    assert "maskInitKeyRef" in b5
    assert "[page.page_number, resolvedSlotId, activeSlot?.slot_id, defaultImageEngineId, mode]" in b5

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "*.tsbuildinfo" in gitignore
    assert "config/" in gitignore
    assert not (REPO_ROOT / "frontend" / "tsconfig.tsbuildinfo").exists()


# ---------------------------------------------------------------------------
# 13. Nested NaN/Infinity in slots/cover_meta/engines -> HTTP 422 JSON (never 500)
# ---------------------------------------------------------------------------


def test_t5_nested_nan_and_infinity_in_slots_cover_meta_engines_return_422(
    tmp_path: Path,
) -> None:
    client, _, _, _ = _make_client(tmp_path)
    assert (
        client.post("/api/projects", json={"slug": "nan-nested", "title": "NaN Nested"}).status_code
        == 201
    )

    payloads = [
        b'{"slots": {"s1": {"crop_center": [NaN, 0.5]}}}',
        b'{"slots": {"s1": {"crop_center": [Infinity, 0.5]}}}',
        b'{"slots": {"s1": {"balloons": [{"speaker": "A", "text": "hi", "coords": [-Infinity, 0.1, 0.5, 0.5]}]}}}',
        b'{"cover_meta": {"accent_color": NaN}}',
    ]
    for raw_body in payloads:
        comp_resp = client.post(
            "/api/projects/nan-nested/pages/1/composite",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )
        assert comp_resp.status_code == 422
        assert isinstance(comp_resp.json()["detail"], list)

        patch_resp = client.patch(
            "/api/projects/nan-nested/pages/1",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )
        assert patch_resp.status_code == 422
        assert isinstance(patch_resp.json()["detail"], list)

    # Also verify manual ValidationError handlers in engines.py sanitize non-finite floats
    eng_create_bad = client.post(
        "/api/engines",
        content=b'{"id": "olnan", "name": "Bad Ollama", "role": "writer", "adapter": "ollama", "extra": {"x": NaN}}',
        headers={"Content-Type": "application/json"},
    )
    assert eng_create_bad.status_code == 422
    assert isinstance(eng_create_bad.json()["detail"], list)

    eng_create_ok = client.post(
        "/api/engines",
        json={
            "id": "olnan",
            "name": "Ollama NaN",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    assert eng_create_ok.status_code == 201

    eng_patch_bad = client.patch(
        "/api/engines/olnan",
        content=b'{"adapter": "draw_things_grpc", "extra": {"x": Infinity}}',
        headers={"Content-Type": "application/json"},
    )
    assert eng_patch_bad.status_code == 422
    assert isinstance(eng_patch_bad.json()["detail"], list)


# ---------------------------------------------------------------------------
# 14. PATCH /pages/{n} reorder and template switch unlink orphaned page_*.png
# ---------------------------------------------------------------------------


def test_t5_patch_page_reorder_and_template_switch_unlink_orphaned_composites(
    tmp_path: Path,
) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    assert (
        client.post(
            "/api/projects",
            json={"slug": "patch-orphan", "title": "Patch Orphan", "page_count": 2},
        ).status_code
        == 201
    )

    pages_dir = proj_dir / "patch-orphan" / "pages"
    assert client.post("/api/projects/patch-orphan/pages/1/composite", json={}).status_code == 200
    assert client.post("/api/projects/patch-orphan/pages/2/composite", json={}).status_code == 200
    assert (pages_dir / "page_001.png").is_file()
    assert (pages_dir / "page_002.png").is_file()

    # Reorder via PATCH /pages/1 -> both pages shift and orphaned PNGs must be unlinked
    reord = client.patch("/api/projects/patch-orphan/pages/1", json={"new_order": [2, 1]})
    assert reord.status_code == 200
    assert [p["composite_path"] for p in reord.json()["project"]["pages"]] == [None, None]
    assert not (pages_dir / "page_001.png").exists()
    assert not (pages_dir / "page_002.png").exists()

    # Re-composite both pages, then switch template on page 1 -> only page_001.png unlinked
    assert client.post("/api/projects/patch-orphan/pages/1/composite", json={}).status_code == 200
    assert client.post("/api/projects/patch-orphan/pages/2/composite", json={}).status_code == 200
    assert (pages_dir / "page_001.png").is_file()
    assert (pages_dir / "page_002.png").is_file()

    switched = client.patch(
        "/api/projects/patch-orphan/pages/1",
        json={"template_id": "turning_point_4panel"},
    )
    assert switched.status_code == 200
    pages_after = switched.json()["project"]["pages"]
    assert pages_after[0]["composite_path"] is None
    assert pages_after[1]["composite_path"] == "pages/page_002.png"
    assert not (pages_dir / "page_001.png").exists()
    assert (pages_dir / "page_002.png").is_file()


# ---------------------------------------------------------------------------
# 15. Slice 3 Tier 5 Adversarial Regressions (B1–B5)
# ---------------------------------------------------------------------------


def _setup_protected_node_for_t5(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    engine_id: str = "pnode",
) -> None:
    clear_headroom_cache()
    monkeypatch.setattr(
        "panelpress.approval_gate.probe_node_headroom",
        lambda url, **_kw: {
            "reachable": True,
            "url": url or "http://127.0.0.1:7862/status",
            "power_source": "ac",
            "battery_pct": 100,
            "lid_closed": False,
            "total_ram_gb": 64.0,
            "memory_free_pct": 70,
            "memory_available_gb": 48.0,
            "lmstudio_loaded_models": [],
            "lmstudio_loaded": False,
            "drawthings_running": True,
        },
    )
    resp = client.post(
        "/api/engines",
        json={
            "id": engine_id,
            "name": "Protected Node",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "127.0.0.1:7859",
            "default_model": "nova_anime_xl.ckpt",
            "guard_policy": {
                "require_human_approval": True,
                "headroom_url": "http://127.0.0.1:7862/status",
            },
        },
    )
    assert resp.status_code == 201, resp.text


def test_t5_x_tool_caller_header_blocked_on_approval_post_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B1: AGENTS.md §3 requires X-Tool-Caller header to return 403 on POST and DELETE."""
    client, _, _, _ = _make_client(tmp_path)
    _setup_protected_node_for_t5(client, monkeypatch, "pnode")
    gate = client.app.state.engine_registry.approval_gate

    r_post = client.post(
        "/api/engines/pnode/approval",
        headers={"X-Tool-Caller": "true"},
        json={"action": "grant", "scope": "window", "duration_minutes": 30},
    )
    assert r_post.status_code == 403
    assert gate.is_approved("pnode") is False

    r_human_grant = client.post(
        "/api/engines/pnode/approval",
        json={"action": "grant", "scope": "window", "duration_minutes": 30},
    )
    assert r_human_grant.status_code == 200
    assert gate.is_approved("pnode") is True

    r_del = client.delete(
        "/api/engines/pnode/approval",
        headers={"X-Tool-Caller": "true"},
    )
    assert r_del.status_code == 403
    assert gate.is_approved("pnode") is True


def test_t5_showrunner_toctou_lock_and_scoped_rollback_preserves_unrelated_slot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B2 + B3: Concurrent slot lock before action execution must 409, and rollback must not clobber unrelated locked slots."""
    client, _, _, _ = _make_client(tmp_path)
    store = client.app.state.project_store
    registry = client.app.state.engine_registry

    assert (
        client.post(
            "/api/projects",
            json={"slug": "toctou-rb", "title": "TOCTOU Rollback", "autonomy_level": 2},
        ).status_code
        == 201
    )

    # 1) B2: Hold barrier right before _execute_single_action acquires project_store.get_lock;
    #    concurrently lock s1 -> approve_plan must return 409 and s1.chunks[0] must remain unchanged.
    plan_b2 = ActionPlan(
        plan_id="plan_b2",
        summary="Update s1",
        autonomy_level=2,
        actions=[
            PlannedAction(
                action_id="act_b2",
                kind="edit_text_prompt",
                target_page=1,
                target_slot_id="s1",
                summary="Patch s1",
                tool_name="update_panel_slot",
                tool_args={
                    "page_number": 1,
                    "slot_id": "s1",
                    "chunk1_identity": "OVERWROTE_LOCKED",
                },
            )
        ],
    )
    store.save_action_plan("toctou-rb", plan_b2)

    from panelpress import showrunner as sr_mod

    orig_exec_single = sr_mod._execute_single_action
    injected = {"done": False}

    def _racing_exec_single(*args: object, **kwargs: object) -> dict[str, object]:
        if not injected["done"]:
            injected["done"] = True
            lock_resp = client.post(
                "/api/projects/toctou-rb/slots/s1/lock",
                json={"page_number": 1, "locked": True},
            )
            assert lock_resp.status_code == 200
        return orig_exec_single(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sr_mod, "_execute_single_action", _racing_exec_single)
    r_b2 = client.post("/api/projects/toctou-rb/plans/plan_b2/approve", json={})
    assert r_b2.status_code == 409, r_b2.text
    proj_after_b2 = store.get_project("toctou-rb")
    assert proj_after_b2.pages[0].slots["s1"].locked is True
    assert proj_after_b2.pages[0].slots["s1"].chunks[0] != "OVERWROTE_LOCKED"
    monkeypatch.undo()

    # 2) B3: Plan with [render_slot(s1), render_slot(s2)] where s1 succeeds and concurrently
    #    human locks s3, then s2 raises RuntimeError -> 502; rollback must NOT erase s3.locked!
    class _RacingFailImageAdapter:
        adapter_type = "blueprint"

        def __init__(self) -> None:
            self.calls = 0

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["bp-v1"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del engine, emit_event
            self.calls += 1
            if self.calls == 1:
                # Concurrent human lock on unrelated slot s3 while s1 renders
                r_lock_s3 = client.post(
                    "/api/projects/toctou-rb/slots/s3/lock",
                    json={"page_number": 1, "locked": True},
                )
                assert r_lock_s3.status_code == 200
                req.out_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (640, 640), (30, 80, 140)).save(req.out_path, format="PNG")
                return AdapterRenderResult(
                    render_id=req.render_id,
                    image_path=req.out_path,
                    width=640,
                    height=640,
                    seed=req.seed,
                    engine_id="blueprint-local",
                    model="bp-v1",
                    sampler=req.sampler,
                    steps=req.steps,
                    cfg_scale=req.cfg_scale,
                )
            raise RuntimeError("Simulated GPU failure on s2")

    orig_bp = registry.get_image_adapter("blueprint")
    registry.register_image_adapter("blueprint", _RacingFailImageAdapter())
    try:
        plan_b3 = ActionPlan(
            plan_id="plan_b3",
            summary="Render s1 and s2",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="a_s1",
                    kind="render_empty_or_draft",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Render s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
                PlannedAction(
                    action_id="a_s2",
                    kind="render_empty_or_draft",
                    target_page=1,
                    target_slot_id="s2",
                    summary="Render s2",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "s2",
                        "engine_id": "blueprint-local",
                    },
                ),
            ],
        )
        # Unlock s1 first so s1 renders
        client.post(
            "/api/projects/toctou-rb/slots/s1/lock",
            json={"page_number": 1, "locked": False},
        )
        store.save_action_plan("toctou-rb", plan_b3)
        snaps_before = len(store.get_project("toctou-rb").pages[0].snapshots)

        r_b3 = client.post("/api/projects/toctou-rb/plans/plan_b3/approve", json={})
        assert r_b3.status_code == 502, r_b3.text
        proj_after_b3 = store.get_project("toctou-rb")
        assert proj_after_b3.pages[0].slots["s1"].renders == []
        assert proj_after_b3.pages[0].slots["s2"].renders == []
        assert proj_after_b3.pages[0].slots["s3"].locked is True
        assert len(proj_after_b3.pages[0].snapshots) == snaps_before
    finally:
        if orig_bp is not None:
            registry.register_image_adapter("blueprint", orig_bp)


def test_t5_single_use_panel_lease_reroll_consume_and_multislot_202_preserve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B4 + B5:
    B4: Declining auto_reroll (rerolled=False) after >=1 Protected Node renders MUST consume panel lease.
    B5: Multi-slot plan failing 202 on p1_s2 MUST NOT burn p1_s1's single-use panel lease.
    """
    client, _, _, _ = _make_client(tmp_path)
    _setup_protected_node_for_t5(client, monkeypatch, "pnode")
    registry = client.app.state.engine_registry
    store = client.app.state.project_store
    gate = registry.approval_gate

    class _FakeProtectedGrpc:
        adapter_type = "draw_things_grpc"

        def __init__(self) -> None:
            self.render_calls: list[str] = []

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                active_model="nova_anime_xl.ckpt",
                models=["nova_anime_xl.ckpt"],
            )

        def cancel(self, engine_id: str) -> int:
            del engine_id
            return 0

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del engine, emit_event
            self.render_calls.append(req.panel_id)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            # Flat dark 768x896 PNG -> low CV score, fails QA
            Image.new("RGB", (768, 896), (5, 5, 5)).save(req.out_path, format="PNG")
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=768,
                height=896,
                seed=req.seed,
                engine_id="pnode",
                model="nova_anime_xl.ckpt",
                sampler=req.sampler,
                steps=req.steps,
                cfg_scale=req.cfg_scale,
            )

    class _DecliningVlm:
        adapter_type = "lm_studio"

        def __init__(self) -> None:
            self.calls = 0

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["qwen-vl"],
                vlm_models=["qwen-vl"],
                loaded_models=["qwen-vl"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, object]], **kwargs: object) -> dict[str, object]:
            del engine, messages, kwargs
            self.calls += 1
            score = 62 if self.calls == 1 else 25
            return {
                "model": "qwen-vl",
                "content": json.dumps(
                    {
                        "pass": False,
                        "score": score,
                        "finger_anatomy_ok": False,
                        "reroll_recommended": True,
                    }
                ),
                "mode": "lm_studio",
            }

    fake_grpc = _FakeProtectedGrpc()
    orig_grpc = registry.get_image_adapter("draw_things_grpc")
    orig_lms = registry.get_writer_adapter("lm_studio")
    registry.register_image_adapter("draw_things_grpc", fake_grpc)
    registry.register_writer_adapter("lm_studio", _DecliningVlm())

    try:
        client.post(
            "/api/engines",
            json={
                "id": "vlm-qa",
                "name": "VLM QA",
                "role": "writer",
                "adapter": "lm_studio",
                "endpoint": "http://127.0.0.1:1234/v1",
                "default_model": "qwen-vl",
            },
        )
        client.post(
            "/api/projects",
            json={
                "slug": "lease-t5",
                "title": "Lease T5",
                "default_image_engine_id": "pnode",
                "default_writer_engine_id": "vlm-qa",
            },
        )

        # B4: Grant single-use panel lease for p1_s1, render initial via blueprint-local (seed s1),
        # then run auto_reroll=True on pnode where reroll scores lower (rerolled=False) -> lease MUST be consumed!
        r_init = client.post(
            "/api/projects/lease-t5/slots/s1/render",
            json={"engine_id": "blueprint-local", "run_qa": False},
        )
        assert r_init.status_code == 200
        assert (
            client.post(
                "/api/engines/pnode/approval",
                json={"scope": "panel", "panel_id": "p1_s1"},
            ).status_code
            == 200
        )
        assert gate.is_approved("pnode", panel_id="p1_s1") is True

        r_qa = client.post(
            "/api/projects/lease-t5/slots/s1/qa",
            json={
                "page_number": 1,
                "use_vlm": True,
                "engine_id": "pnode",
                "auto_reroll": True,
                "max_rerolls": 1,
            },
        )
        assert r_qa.status_code == 200, r_qa.text
        d_qa = r_qa.json()
        assert d_qa["rerolled"] is False
        assert d_qa["attempts"] == 2
        assert fake_grpc.render_calls == ["p1_s1"]
        assert gate.is_approved("pnode", panel_id="p1_s1") is False

        # B5: Multi-slot render_slot(slot_id="all") on pnode; grant panel lease for p1_s1 ONLY ->
        #     approve_plan MUST fail 202 for p1_s2 without rendering p1_s1 or burning p1_s1's lease!
        fake_grpc.render_calls.clear()
        plan_b5 = ActionPlan(
            plan_id="plan_b5",
            summary="Render all on pnode",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="act_all",
                    kind="reroll_render",
                    target_page=1,
                    target_slot_id="all",
                    requires_protected_node=True,
                    summary="Render all",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "all",
                        "engine_id": "pnode",
                    },
                )
            ],
        )
        store.save_action_plan("lease-t5", plan_b5)
        assert (
            client.post(
                "/api/engines/pnode/approval",
                json={"scope": "panel", "panel_id": "p1_s1"},
            ).status_code
            == 200
        )

        r_b5 = client.post("/api/projects/lease-t5/plans/plan_b5/approve", json={})
        assert r_b5.status_code == 202, r_b5.text
        assert r_b5.json()["panel_id"] == "p1_s2"
        assert fake_grpc.render_calls == []
        assert gate.is_approved("pnode", panel_id="p1_s1") is True
    finally:
        if orig_grpc is not None:
            registry.register_image_adapter("draw_things_grpc", orig_grpc)
        if orig_lms is not None:
            registry.register_writer_adapter("lm_studio", orig_lms)


def test_t5_mixed_structural_metadata_cast_rollback_preserves_unrelated_lock(
    tmp_path: Path,
) -> None:
    """Reviewer Finding 1: Mixed structural page + metadata + cast + engine-default plan must roll back all mutations while preserving concurrent locks on unrelated slots."""
    client, _, _, _ = _make_client(tmp_path)
    store = client.app.state.project_store
    registry = client.app.state.engine_registry

    assert (
        client.post(
            "/api/engines",
            json={
                "id": "w-alt",
                "name": "Alt Writer",
                "role": "writer",
                "adapter": "ollama",
                "endpoint": "http://127.0.0.1:11434",
                "default_model": "llama3",
            },
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/projects",
            json={
                "slug": "mixed-rb",
                "title": "Original Title",
                "subtitle": "Original Sub",
                "autonomy_level": 2,
            },
        ).status_code
        == 201
    )
    orig_proj = store.get_project("mixed-rb")
    orig_writer_id = orig_proj.default_writer_engine_id
    snaps_before = len(orig_proj.pages[0].snapshots)
    assert len(orig_proj.pages) == 1
    assert orig_proj.cast == {}

    class _LockThenFailAdapter:
        adapter_type = "blueprint"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["bp-v1"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del engine, req, emit_event
            r_lock = client.post(
                "/api/projects/mixed-rb/slots/s3/lock",
                json={"page_number": 1, "locked": True},
            )
            assert r_lock.status_code == 200
            raise RuntimeError("Simulated render failure on page 2")

    orig_bp = registry.get_image_adapter("blueprint")
    registry.register_image_adapter("blueprint", _LockThenFailAdapter())
    try:
        mixed_plan = ActionPlan(
            plan_id="plan_mixed_rb",
            summary="Metadata + cast + writer default + add page + failing render",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="a_meta",
                    kind="edit_metadata",
                    summary="Update title",
                    tool_name="update_project_metadata",
                    tool_args={
                        "title": "Mutated Title",
                        "subtitle": "Mutated Sub",
                        "autonomy_level": 4,
                    },
                ),
                PlannedAction(
                    action_id="a_cast",
                    kind="edit_cast",
                    summary="Upsert hero_a",
                    tool_name="manage_character_profile",
                    tool_args={
                        "action": "upsert",
                        "profile_id": "hero_a",
                        "name": "Hero A",
                        "canonical_hair_lock": "silver bob",
                    },
                ),
                PlannedAction(
                    action_id="a_eng",
                    kind="edit_metadata",
                    summary="Set default writer",
                    tool_name="configure_engines_and_inpaint",
                    tool_args={
                        "action": "set_default_engines",
                        "scope": "project",
                        "default_writer_engine_id": "w-alt",
                    },
                ),
                PlannedAction(
                    action_id="a_add_page",
                    kind="edit_layout",
                    summary="Add page 2",
                    tool_name="manage_page",
                    tool_args={
                        "action": "add",
                        "template_id": "turning_point_4panel",
                        "scene_header": "PAGE 2",
                    },
                ),
                PlannedAction(
                    action_id="a_render_p2",
                    kind="render_empty_or_draft",
                    target_page=2,
                    target_slot_id="s1",
                    summary="Render p2_s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 2,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
            ],
        )
        store.save_action_plan("mixed-rb", mixed_plan)

        resp = client.post("/api/projects/mixed-rb/plans/plan_mixed_rb/approve", json={})
        assert resp.status_code == 502, resp.text

        after = store.get_project("mixed-rb")
        assert after.title == "Original Title"
        assert after.subtitle == "Original Sub"
        assert after.autonomy_level == 2
        assert after.cast == {}
        assert after.default_writer_engine_id == orig_writer_id
        assert len(after.pages) == 1
        assert after.pages[0].slots["s3"].locked is True
        assert len(after.pages[0].snapshots) == snaps_before
    finally:
        if orig_bp is not None:
            registry.register_image_adapter("blueprint", orig_bp)


def test_t5_edited_actions_audit_panel_qa_rejects_non_int_with_400(
    tmp_path: Path,
) -> None:
    """Reviewer Finding 2: Non-int max_rerolls / seed_bump in edited_actions must return 400 (never 500)."""
    client, _, _, _ = _make_client(tmp_path)
    store = client.app.state.project_store

    assert (
        client.post(
            "/api/projects",
            json={"slug": "qa-int-edge", "title": "QA Int Edge"},
        ).status_code
        == 201
    )
    assert client.post("/api/projects/qa-int-edge/slots/s1/render", json={}).status_code == 200

    plan_qa = ActionPlan(
        plan_id="plan_qa_int",
        summary="QA reroll p1_s1",
        autonomy_level=3,
        actions=[
            PlannedAction(
                action_id="a_qa",
                kind="vlm_auto_reroll",
                target_page=1,
                target_slot_id="s1",
                summary="QA s1",
                tool_name="audit_panel_qa",
                tool_args={
                    "page_number": 1,
                    "slot_id": "s1",
                    "use_vlm": False,
                    "auto_reroll": True,
                    "max_rerolls": 1,
                    "seed_bump": 17,
                },
            )
        ],
    )
    store.save_action_plan("qa-int-edge", plan_qa)

    for bad_val in ([1], {"a": 1}, True, False, 1.5, "abc", ""):
        r_mr = client.post(
            "/api/projects/qa-int-edge/plans/plan_qa_int/approve",
            json={"edited_actions": {"a_qa": {"max_rerolls": bad_val}}},
        )
        assert r_mr.status_code == 400, f"max_rerolls={bad_val!r} -> {r_mr.status_code} {r_mr.text}"

        r_sb = client.post(
            "/api/projects/qa-int-edge/plans/plan_qa_int/approve",
            json={"edited_actions": {"a_qa": {"seed_bump": bad_val}}},
        )
        assert r_sb.status_code == 400, f"seed_bump={bad_val!r} -> {r_sb.status_code} {r_sb.text}"

    r_sb_zero = client.post(
        "/api/projects/qa-int-edge/plans/plan_qa_int/approve",
        json={"edited_actions": {"a_qa": {"seed_bump": 0}}},
    )
    assert r_sb_zero.status_code == 400, r_sb_zero.text


def test_t5_shifted_page_rollback_after_add_delete_reorder_and_edited_actions_500_guards(
    tmp_path: Path,
) -> None:
    """B19 + B20:
    B19: Plans with manage_page(add insert_at=1 | delete | reorder) + update_panel_slot(shifted page)
         + failing render_slot MUST roll back the shifted slot's mutation cleanly (502)
         while preserving concurrent human locks on untouched slots.
    B20: edited_actions with write_page_panels panels=[123] or manage_character_profile target_slots=123
         MUST return 400/422 (never 500).
    """
    client, _, _, _ = _make_client(tmp_path)
    no_raise_client = TestClient(client.app, raise_server_exceptions=False)
    store = client.app.state.project_store
    registry = client.app.state.engine_registry

    assert (
        client.post(
            "/api/projects",
            json={"slug": "shift-rb", "title": "Shift Rollback"},
        ).status_code
        == 201
    )

    lock_target: dict[str, int] = {"page_number": 1}

    class _LockS2ThenFailAdapter:
        adapter_type = "blueprint"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["bp-v1"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del engine, req, emit_event
            client.post(
                "/api/projects/shift-rb/slots/s2/lock",
                json={"page_number": lock_target["page_number"], "locked": True},
            )
            raise RuntimeError("Simulated render failure after shifted slot mutation")

    orig_bp = registry.get_image_adapter("blueprint")
    try:
        # B19a: 1 page; add(insert_at=1) + update_panel_slot(page=2, s1) + failing render_slot -> p1_s1.chunks[0] == ""
        registry.register_image_adapter("blueprint", _LockS2ThenFailAdapter())
        lock_target["page_number"] = 2
        plan_b19a = ActionPlan(
            plan_id="plan_b19a",
            summary="Add insert_at=1 then mutate shifted page 2 then fail render",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="a1",
                    kind="edit_layout",
                    summary="Insert page at 1",
                    tool_name="manage_page",
                    tool_args={
                        "action": "add",
                        "insert_at": 1,
                        "template_id": "turning_point_4panel",
                    },
                ),
                PlannedAction(
                    action_id="a2",
                    kind="edit_text_prompt",
                    target_page=2,
                    target_slot_id="s1",
                    summary="Mutate shifted page 2 s1",
                    tool_name="update_panel_slot",
                    tool_args={
                        "page_number": 2,
                        "slot_id": "s1",
                        "chunk1_identity": "MUTATED_SHIFTED",
                    },
                ),
                PlannedAction(
                    action_id="a3",
                    kind="render_empty_or_draft",
                    target_page=2,
                    target_slot_id="s1",
                    summary="Fail render on shifted page 2 s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 2,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
            ],
        )
        store.save_action_plan("shift-rb", plan_b19a)
        res_a = no_raise_client.post("/api/projects/shift-rb/plans/plan_b19a/approve", json={})
        assert res_a.status_code == 502, res_a.text
        proj_a = store.get_project("shift-rb")
        assert len(proj_a.pages) == 1
        assert proj_a.pages[0].slots["s1"].chunks[0] == ""
        assert proj_a.pages[0].slots["s2"].locked is True

        # Unlock s2, add page 2 and render p2_s1 with real blueprint adapter so p2_s1 preserves its panel_id
        assert (
            client.post(
                "/api/projects/shift-rb/slots/s2/lock",
                json={"page_number": 1, "locked": False},
            ).status_code
            == 200
        )
        if orig_bp is not None:
            registry.register_image_adapter("blueprint", orig_bp)
        assert (
            client.post(
                "/api/projects/shift-rb/pages/2",
                json={"template_id": "turning_point_4panel"},
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/projects/shift-rb/slots/s1/render",
                json={"page_number": 2, "run_qa": False},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/projects/shift-rb/slots/s2/render",
                json={"page_number": 2, "run_qa": False},
            ).status_code
            == 200
        )

        # B19b: 2 pages with rendered p2_s1; delete(page=1) + update_panel_slot(page=1, s1) + failing render_slot
        registry.register_image_adapter("blueprint", _LockS2ThenFailAdapter())
        lock_target["page_number"] = 1
        plan_b19b = ActionPlan(
            plan_id="plan_b19b",
            summary="Delete page 1 then mutate shifted page 1 then fail render",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="d1",
                    kind="edit_layout",
                    target_page=1,
                    summary="Delete page 1",
                    tool_name="manage_page",
                    tool_args={"action": "delete", "page_number": 1},
                ),
                PlannedAction(
                    action_id="d2",
                    kind="edit_text_prompt",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Mutate shifted page 1 s1",
                    tool_name="update_panel_slot",
                    tool_args={
                        "page_number": 1,
                        "slot_id": "s1",
                        "chunk1_identity": "MUTATED_AFTER_DEL",
                    },
                ),
                PlannedAction(
                    action_id="d3",
                    kind="reroll_render",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Fail render on shifted page 1 s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
            ],
        )
        store.save_action_plan("shift-rb", plan_b19b)
        res_b = no_raise_client.post("/api/projects/shift-rb/plans/plan_b19b/approve", json={})
        assert res_b.status_code == 502, res_b.text
        proj_b = store.get_project("shift-rb")
        assert len(proj_b.pages) == 2
        assert proj_b.pages[1].slots["s1"].panel_id == "p2_s1"
        assert proj_b.pages[1].slots["s1"].chunks[0] == ""
        assert proj_b.pages[1].slots["s2"].locked is True

        # B19c: 2 pages; reorder([2, 1]) + update_panel_slot(page=1, s1) + failing render_slot
        assert (
            client.post(
                "/api/projects/shift-rb/slots/s2/lock",
                json={"page_number": 2, "locked": False},
            ).status_code
            == 200
        )
        plan_b19c = ActionPlan(
            plan_id="plan_b19c",
            summary="Reorder pages [2, 1] then mutate page 1 s1 then fail render",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="r1",
                    kind="edit_layout",
                    summary="Reorder [2, 1]",
                    tool_name="manage_page",
                    tool_args={"action": "reorder", "new_order": [2, 1]},
                ),
                PlannedAction(
                    action_id="r2",
                    kind="edit_text_prompt",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Mutate reordered page 1 s1",
                    tool_name="update_panel_slot",
                    tool_args={
                        "page_number": 1,
                        "slot_id": "s1",
                        "chunk1_identity": "MUTATED_REORDER",
                    },
                ),
                PlannedAction(
                    action_id="r3",
                    kind="reroll_render",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Fail render on reordered page 1 s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
            ],
        )
        store.save_action_plan("shift-rb", plan_b19c)
        res_c = no_raise_client.post("/api/projects/shift-rb/plans/plan_b19c/approve", json={})
        assert res_c.status_code == 502, res_c.text
        proj_c = store.get_project("shift-rb")
        assert len(proj_c.pages) == 2
        assert proj_c.pages[1].slots["s1"].chunks[0] == ""
    finally:
        if orig_bp is not None:
            registry.register_image_adapter("blueprint", orig_bp)

    # B20: edited_actions with malformed write_page_panels.panels and manage_character_profile.target_slots -> 400/422
    plan_wpp = ActionPlan(
        plan_id="plan_b20_wpp",
        summary="Write page panels",
        autonomy_level=2,
        actions=[
            PlannedAction(
                action_id="a_wpp",
                kind="edit_text_prompt",
                target_page=1,
                summary="Write page 1",
                tool_name="write_page_panels",
                tool_args={"page_number": 1, "panels": {"s1": {"chunk1_identity": "hero"}}},
            )
        ],
    )
    store.save_action_plan("shift-rb", plan_wpp)
    for bad_panels in ([123], 123, "not_panels"):
        r_wpp = no_raise_client.post(
            "/api/projects/shift-rb/plans/plan_b20_wpp/approve",
            json={"edited_actions": {"a_wpp": {"panels": bad_panels}}},
        )
        assert r_wpp.status_code in (400, 422), (
            f"panels={bad_panels!r} -> {r_wpp.status_code} {r_wpp.text}"
        )

    plan_mcp = ActionPlan(
        plan_id="plan_b20_mcp",
        summary="Apply character profile",
        autonomy_level=2,
        actions=[
            PlannedAction(
                action_id="a_mcp",
                kind="edit_cast",
                summary="Apply cast",
                tool_name="manage_character_profile",
                tool_args={"action": "upsert", "profile_id": "hero", "name": "Hero"},
            )
        ],
    )
    store.save_action_plan("shift-rb", plan_mcp)
    for override_flag in (False, True):
        r_mcp = no_raise_client.post(
            "/api/projects/shift-rb/plans/plan_b20_mcp/approve",
            json={
                "override_locked": override_flag,
                "edited_actions": {"a_mcp": {"action": "apply", "target_slots": 123}},
            },
        )
        assert r_mcp.status_code in (400, 422), (
            f"override={override_flag} -> {r_mcp.status_code} {r_mcp.text}"
        )

    r_bans = no_raise_client.post(
        "/api/projects/shift-rb/plans/plan_b20_mcp/approve",
        json={"edited_actions": {"a_mcp": {"negative_hair_bans": 123}}},
    )
    assert r_bans.status_code in (400, 422), r_bans.text

    plan_ups = ActionPlan(
        plan_id="plan_b20_ups",
        summary="Update panel slot",
        autonomy_level=2,
        actions=[
            PlannedAction(
                action_id="a_ups",
                kind="edit_text_prompt",
                target_page=1,
                target_slot_id="s1",
                summary="Update s1",
                tool_name="update_panel_slot",
                tool_args={"page_number": 1, "slot_id": "s1", "chunk1_identity": "hero"},
            )
        ],
    )
    store.save_action_plan("shift-rb", plan_ups)
    for bad_patch in (
        {"character_profile_ids": 123},
        {"reference_images": 123},
        {"append_reference_images": 123},
    ):
        r_ups = no_raise_client.post(
            "/api/projects/shift-rb/plans/plan_b20_ups/approve",
            json={"edited_actions": {"a_ups": bad_patch}},
        )
        assert r_ups.status_code in (400, 422), (
            f"patch={bad_patch!r} -> {r_ups.status_code} {r_ups.text}"
        )


def test_t5_unrendered_delete_rollback_preserves_concurrent_lock_on_surviving_page(
    tmp_path: Path,
) -> None:
    """B23: manage_page(delete, page_number=1) on an unrendered 2-page project renumbers
    Page 2's unlocked s2 -> p1_s2. If a human concurrently locks s2 on surviving Page 1
    while a subsequent render_slot fails (502), rollback MUST preserve the lock on
    restored Page 2 (p2_s2.locked is True) and MUST NOT lock deleted Page 1 (p1_s2.locked is False).
    Also verifies unrendered shifted update_panel_slot rollback and pre-delete render failure.
    """
    client, _, _, _ = _make_client(tmp_path)
    no_raise_client = TestClient(client.app, raise_server_exceptions=False)
    store = client.app.state.project_store
    registry = client.app.state.engine_registry

    assert (
        client.post(
            "/api/projects",
            json={"slug": "unren-del-rb", "title": "Unrendered Delete Rollback"},
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/projects/unren-del-rb/pages/2",
            json={"template_id": "escalation_hero_insets"},
        ).status_code
        == 201
    )

    init_proj = store.get_project("unren-del-rb")
    assert len(init_proj.pages) == 2
    assert init_proj.pages[0].slots["s1"].panel_id == "p1_s1"
    assert init_proj.pages[0].slots["s2"].panel_id == "p1_s2"
    assert init_proj.pages[1].slots["s1"].panel_id == "p2_s1"
    assert init_proj.pages[1].slots["s2"].panel_id == "p2_s2"

    lock_target: dict[str, int] = {"page_number": 1}

    class _LockS2AndBoomAdapter:
        adapter_type = "blueprint"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["bp-v1"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del engine, req, emit_event
            resp = client.post(
                "/api/projects/unren-del-rb/slots/s2/lock",
                json={"page_number": lock_target["page_number"], "locked": True},
            )
            assert resp.status_code == 200, resp.text
            raise RuntimeError("boom")

    orig_bp = registry.get_image_adapter("blueprint")
    registry.register_image_adapter("blueprint", _LockS2AndBoomAdapter())
    try:
        # 1) B23 core: delete page 1 + failing render_slot on surviving page 1 s1
        plan_b23 = ActionPlan(
            plan_id="plan_b23_core",
            summary="Delete page 1 then fail render on surviving page 1 s1",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="b23_1",
                    kind="edit_layout",
                    target_page=1,
                    summary="Delete page 1",
                    tool_name="manage_page",
                    tool_args={"action": "delete", "page_number": 1},
                ),
                PlannedAction(
                    action_id="b23_2",
                    kind="render_empty_or_draft",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Fail render on surviving page 1 s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
            ],
        )
        store.save_action_plan("unren-del-rb", plan_b23)
        res_1 = no_raise_client.post(
            "/api/projects/unren-del-rb/plans/plan_b23_core/approve",
            json={},
        )
        assert res_1.status_code == 502, res_1.text
        proj_1 = store.get_project("unren-del-rb")
        assert len(proj_1.pages) == 2
        assert proj_1.pages[0].slots["s2"].panel_id == "p1_s2"
        assert proj_1.pages[0].slots["s2"].locked is False
        assert proj_1.pages[1].slots["s2"].panel_id == "p2_s2"
        assert proj_1.pages[1].slots["s2"].locked is True

        # Reset lock on p2_s2 before sub-case 2
        assert (
            client.post(
                "/api/projects/unren-del-rb/slots/s2/lock",
                json={"page_number": 2, "locked": False},
            ).status_code
            == 200
        )

        # 2) Unrendered delete + shifted update_panel_slot(page=1, s1) + failing render_slot
        plan_b23_mut = ActionPlan(
            plan_id="plan_b23_mut",
            summary="Delete page 1, mutate renumbered page 1 s1, then fail render",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="m1",
                    kind="edit_layout",
                    target_page=1,
                    summary="Delete page 1",
                    tool_name="manage_page",
                    tool_args={"action": "delete", "page_number": 1},
                ),
                PlannedAction(
                    action_id="m2",
                    kind="edit_text_prompt",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Mutate renumbered page 1 s1",
                    tool_name="update_panel_slot",
                    tool_args={
                        "page_number": 1,
                        "slot_id": "s1",
                        "chunk1_identity": "MUTATED_UNRENDERED",
                    },
                ),
                PlannedAction(
                    action_id="m3",
                    kind="render_empty_or_draft",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Fail render on renumbered page 1 s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
            ],
        )
        store.save_action_plan("unren-del-rb", plan_b23_mut)
        res_2 = no_raise_client.post(
            "/api/projects/unren-del-rb/plans/plan_b23_mut/approve",
            json={},
        )
        assert res_2.status_code == 502, res_2.text
        proj_2 = store.get_project("unren-del-rb")
        assert len(proj_2.pages) == 2
        assert proj_2.pages[1].slots["s1"].panel_id == "p2_s1"
        assert proj_2.pages[1].slots["s1"].chunks[0] == ""
        assert proj_2.pages[0].slots["s2"].locked is False
        assert proj_2.pages[1].slots["s2"].locked is True

        # Reset lock on p2_s2 before sub-case 3
        assert (
            client.post(
                "/api/projects/unren-del-rb/slots/s2/lock",
                json={"page_number": 2, "locked": False},
            ).status_code
            == 200
        )

        # 3) render_slot fails BEFORE unexecuted manage_page(delete) -> must not misalign page_origins
        lock_target["page_number"] = 2
        plan_pre_del_fail = ActionPlan(
            plan_id="plan_b23_pre_del_fail",
            summary="Fail render on page 1 before unexecuted delete page 1",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id="p1",
                    kind="render_empty_or_draft",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Fail render on page 1 s1",
                    tool_name="render_and_composite",
                    tool_args={
                        "action": "render_slot",
                        "page_number": 1,
                        "slot_id": "s1",
                        "engine_id": "blueprint-local",
                    },
                ),
                PlannedAction(
                    action_id="p2",
                    kind="edit_layout",
                    target_page=1,
                    summary="Delete page 1 (never runs)",
                    tool_name="manage_page",
                    tool_args={"action": "delete", "page_number": 1},
                ),
            ],
        )
        store.save_action_plan("unren-del-rb", plan_pre_del_fail)
        res_3 = no_raise_client.post(
            "/api/projects/unren-del-rb/plans/plan_b23_pre_del_fail/approve",
            json={},
        )
        assert res_3.status_code == 502, res_3.text
        proj_3 = store.get_project("unren-del-rb")
        assert len(proj_3.pages) == 2
        assert proj_3.pages[0].slots["s2"].locked is False
        assert proj_3.pages[1].slots["s2"].panel_id == "p2_s2"
        assert proj_3.pages[1].slots["s2"].locked is True
    finally:
        if orig_bp is not None:
            registry.register_image_adapter("blueprint", orig_bp)
