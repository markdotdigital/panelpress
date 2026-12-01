"""Tier 5 white-box adversarial regression tests for PanelPress Wave 1."""

from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from panelpress.adapters.base import AdapterInpaintRequest, EngineProbeResult, extract_mask_luma
from panelpress.adapters.blueprint import BlueprintAdapter
from panelpress.adapters.drawthings_client import DrawThingsGrpcAdapter
from panelpress.adapters.drawthings_grpc import encode_mask_to_ccv_tensor
from panelpress.adapters.registry import _BuiltinBlueprintProbeAdapter
from panelpress.app import create_app
from panelpress.approval_gate import clear_headroom_cache
from panelpress.compositor.export import extract_512_audit_crop
from panelpress.compositor.lettering import render_panel_lettering
from panelpress.config import ConfigManager, ConfigWriteError
from panelpress.models import Balloon, InpaintRequest, PanelRender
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
