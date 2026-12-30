"""Comprehensive M2 tests for PanelPress compositor, lettering, BlueprintAdapter, exports, and pages_export API."""

from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import AdapterInpaintRequest, AdapterRenderRequest
from panelpress.adapters.blueprint import BlueprintAdapter, register_blueprint_adapter
from panelpress.app import create_app
from panelpress.compositor import (
    KOMA_TEMPLATES,
    PAGE_H,
    PAGE_W,
    detect_face_and_eye_regions,
    export_project_pdf,
    extract_512_audit_crop,
    get_comic_font,
    get_sfx_font,
    get_title_font,
    resolve_balloon_placement,
)
from panelpress.compositor.lettering import _rect_intersection_area
from panelpress.models import (
    Balloon,
    Caption,
    CoverMeta,
    EngineConfig,
    PanelRender,
    SfxItem,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def _make_client(
    tmp_path: Path,
) -> tuple[TestClient, Path, Path, Path]:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    loc_path = tmp_path / "studio.local.yaml"
    proj_dir = tmp_path / "projects"
    app = create_app(
        config_path=cfg_path,
        local_config_path=loc_path,
        projects_dir=proj_dir,
    )
    return TestClient(app), cfg_path, loc_path, proj_dir


def _blueprint_engine() -> EngineConfig:
    return EngineConfig(
        id="blueprint-local",
        name="Blueprint Studio Test Card",
        role="image",
        adapter="blueprint",
        enabled=True,
        default_model="blueprint-grid-v1",
    )


def _synthesize_character_face_panel(
    out_path: Path,
    width: int,
    height: int,
    face_center: tuple[float, float] = (0.25, 0.25),
    face_rx: int = 95,
    face_ry: int = 120,
    skin_fill: str = "#f2c6b2",
    extra_faces: list[tuple[float, float]] | None = None,
) -> Path:
    """Draw deterministic synthetic character portrait(s) for face/eye-box QA tests."""
    img = Image.new("RGB", (width, height), "#0d1322")
    try:
        draw = ImageDraw.Draw(img)
        for gx in range(0, width, 128):
            draw.line([(gx, 0), (gx, height)], fill="#162038", width=2)
        for gy in range(0, height, 128):
            draw.line([(0, gy), (width, gy)], fill="#162038", width=2)

        centers = [face_center] + list(extra_faces or [])
        for fc in centers:
            cx = int(fc[0] * width)
            cy = int(fc[1] * height)

            draw.ellipse(
                [
                    cx - int(face_rx * 1.18),
                    cy - int(face_ry * 1.22),
                    cx + int(face_rx * 1.18),
                    cy + int(face_ry * 0.95),
                ],
                fill="#241922",
            )
            draw.polygon(
                [
                    (cx - int(face_rx * 1.5), min(height, cy + int(face_ry * 1.85))),
                    (cx - int(face_rx * 0.55), cy + int(face_ry * 0.88)),
                    (cx + int(face_rx * 0.55), cy + int(face_ry * 0.88)),
                    (cx + int(face_rx * 1.5), min(height, cy + int(face_ry * 1.85))),
                ],
                fill="#1e2738",
            )
            draw.ellipse(
                [cx - face_rx, cy - face_ry, cx + face_rx, cy + face_ry],
                fill=skin_fill,
                outline="#3b2622",
                width=3,
            )
            eye_y = cy - int(face_ry * 0.12)
            eye_dx = int(face_rx * 0.42)
            eye_w = max(14, int(face_rx * 0.24))
            eye_h = max(10, int(face_ry * 0.13))
            for ex in (cx - eye_dx, cx + eye_dx):
                draw.ellipse(
                    [ex - eye_w, eye_y - eye_h, ex + eye_w, eye_y + eye_h],
                    fill="#ffffff",
                    outline="#19131a",
                    width=3,
                )
                iris_r = max(5, int(min(eye_w, eye_h) * 0.65))
                draw.ellipse(
                    [ex - iris_r, eye_y - iris_r, ex + iris_r, eye_y + iris_r],
                    fill="#1b3b4b",
                )
                draw.line(
                    [(ex - eye_w - 4, eye_y - eye_h - 3), (ex + eye_w + 4, eye_y - eye_h - 3)],
                    fill="#19131a",
                    width=4,
                )

            draw.line(
                [(cx, cy + int(face_ry * 0.08)), (cx - 4, cy + int(face_ry * 0.24))],
                fill="#5c3e36",
                width=2,
            )
            draw.line(
                [
                    (cx - int(face_rx * 0.22), cy + int(face_ry * 0.48)),
                    (cx + int(face_rx * 0.22), cy + int(face_ry * 0.48)),
                ],
                fill="#6e3b3b",
                width=3,
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, "PNG")
        return out_path
    finally:
        img.close()


# ---------------------------------------------------------------------------
# 1. Health & All 10 Koma-Wari Templates with Polygons
# ---------------------------------------------------------------------------


def test_health_and_all_10_koma_templates_with_polygons(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(tmp_path)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()

    templates = data["koma_templates"]
    assert len(templates) == 32
    assert set(templates.keys()) == set(KOMA_TEMPLATES.keys())
    assert "front_cover_hero" in templates
    assert "back_cover_dossier" in templates
    assert len(data["template_aliases"]) == 73

    cover_names = {"front_cover_hero", "back_cover_dossier"}
    for tpl_name, tpl in templates.items():
        assert "description" in tpl and tpl["description"]
        if tpl_name in cover_names:
            assert tpl["is_cover"] is True
            assert len(tpl["slots"]) == 2
        else:
            assert tpl["is_cover"] is False
            assert len(tpl["slots"]) >= 1
        for slot in tpl["slots"]:
            w, h = slot["native_size"]
            assert w % 64 == 0, f"{tpl_name}:{slot['slot_id']} width {w} not 64px aligned"
            assert h % 64 == 0, f"{tpl_name}:{slot['slot_id']} height {h} not 64px aligned"
            assert len(slot["polygon"]) >= 4


# ---------------------------------------------------------------------------
# 2. Blueprint Render -> 512x512 Crop Audit -> B5 Composite -> 300 DPI PDF & Continuity
# ---------------------------------------------------------------------------


def test_blueprint_render_crop_audit_composite_and_300dpi_pdf(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    store = client.app.state.project_store

    create_resp = client.post(
        "/api/projects",
        json={
            "slug": "chronos-archive",
            "title": "CHRONOS ARCHIVE",
            "initial_template": "escalation_hero_insets",
            "page_count": 2,
        },
    )
    assert create_resp.status_code == 201

    adapter = register_blueprint_adapter(client.app.state.engine_registry)
    engine = _blueprint_engine()
    probe = adapter.probe(engine)
    assert probe.online is True
    assert probe.status == "online"

    pdir = proj_dir / "chronos-archive"
    slots_meta = KOMA_TEMPLATES["escalation_hero_insets"]["slots"]

    with store.get_lock("chronos-archive"):
        project = store.get_project("chronos-archive")
        for page_idx, page in enumerate(project.pages, start=1):
            page.scene_header = f"PAGE {page_idx:02d} • RESONANCE CORE"
            for idx, sm in enumerate(slots_meta):
                sid = sm["slot_id"]
                slot = page.slots[sid]
                w, h = sm["native_size"]
                rel_img = f"panels/panel_{slot.panel_id}.png"
                rel_crop = f"crops/{slot.panel_id}_crop_512.png"
                req = AdapterRenderRequest(
                    job_id=f"job_{slot.panel_id}",
                    project_slug="chronos-archive",
                    page_number=page_idx,
                    slot_id=sid,
                    panel_id=slot.panel_id,
                    render_id=f"rnd_{slot.panel_id}",
                    out_path=pdir / rel_img,
                    width=w,
                    height=h,
                    chunks=(
                        f"masterpiece, 1girl, {sm['role']}",
                        "(wearing amber field jacket:1.2)",
                        "glowing holo-chronometer",
                        "subterranean quantum vault",
                    ),
                    seed=888300 + idx,
                    crop_center=(0.5, 0.35),
                )
                res = adapter.render_panel(engine, req)
                assert res.width == w and res.height == h
                assert (pdir / rel_img).is_file()
                extract_512_audit_crop(pdir / rel_img, (0.5, 0.35), pdir / rel_crop)
                with Image.open(pdir / rel_crop) as cim:
                    assert cim.size == (512, 512)

                slot.shot_scale = "close_up" if sm.get("is_inset") else "medium_shot"
                slot.renders.append(
                    PanelRender(
                        render_id=res.render_id,
                        image_path=rel_img,
                        crop_512_path=rel_crop,
                        width=w,
                        height=h,
                        seed=res.seed,
                        engine_id=engine.id,
                    )
                )
                slot.active_render_id = res.render_id
                if idx == 0:
                    slot.captions = [Caption(text="SECTOR 04 • RESONANCE SPIKE", position="top_left")]
                    slot.balloons = [
                        Balloon(
                            speaker="Elena",
                            text="THE CONTAINMENT FIELD IS HOLDING!",
                            position="bottom_left",
                        )
                    ]
                    slot.sfx = [SfxItem(text="HUMMM", position="bottom_right")]
                else:
                    slot.balloons = [
                        Balloon(speaker="Elena", text="LOCK SIGNAL!", position="bottom_right")
                    ]
        store.save_project(project)

    # Re-crop slot p1_s1 to [0.60, 0.40]
    crop_resp = client.post(
        "/api/projects/chronos-archive/slots/p1_s1/crop",
        json={"crop_center": [0.60, 0.40]},
    )
    assert crop_resp.status_code == 200
    crop_data = crop_resp.json()
    assert crop_data["crop_center"] == [0.6, 0.4]
    assert (pdir / crop_data["crop_512_path"]).is_file()
    with Image.open(pdir / crop_data["crop_512_path"]) as cim2:
        assert cim2.size == (512, 512)

    # Composite Page 1
    comp_resp = client.post(
        "/api/projects/chronos-archive/pages/1/composite",
        json={"save_snapshot": True},
    )
    assert comp_resp.status_code == 200
    comp_data = comp_resp.json()
    assert comp_data["composite_path"] == "pages/page_001.png"
    page1_file = pdir / comp_data["composite_path"]
    assert page1_file.is_file()
    with Image.open(page1_file) as pim:
        assert pim.size == (PAGE_W, PAGE_H)

    # Export 2-page 300 DPI PDF
    pdf_resp = client.post("/api/projects/chronos-archive/export/pdf")
    assert pdf_resp.status_code == 200
    pdf_data = pdf_resp.json()
    assert pdf_data["page_count"] == 2
    assert pdf_data["pdf_path"] == "exports/chronos-archive_tankobon.pdf"
    pdf_file = pdir / pdf_data["pdf_path"]
    assert pdf_file.is_file()
    assert pdf_file.stat().st_size > 10000

    # Export Continuity Progression Sheet
    cont_resp = client.post("/api/projects/chronos-archive/export/continuity")
    assert cont_resp.status_code == 200
    cont_data = cont_resp.json()
    assert cont_data["panel_count"] == 8
    assert cont_data["rendered_panel_count"] == 8
    cont_file = pdir / cont_data["continuity_sheet_path"]
    assert cont_file.is_file()
    with Image.open(cont_file) as sheet_im:
        assert sheet_im.size == (5 * 280, 64 + 2 * 320)

    # Verify HTTP serving of generated PNG and PDF via /api/projects/{slug}/files/...
    png_get = client.get(comp_data["composite_url"].split("?")[0])
    assert png_get.status_code == 200
    assert png_get.content.startswith(b"\x89PNG")

    pdf_get = client.get(pdf_data["pdf_url"].split("?")[0])
    assert pdf_get.status_code == 200
    assert pdf_get.content.startswith(b"%PDF-")


# ---------------------------------------------------------------------------
# 3. 6-Tier Face/Eye Detection & Balloon Collision Avoidance
# ---------------------------------------------------------------------------


def test_face_eye_detection_and_balloon_collision_avoidance(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    store = client.app.state.project_store

    client.post(
        "/api/projects",
        json={
            "slug": "eye-clearance",
            "title": "EYE CLEARANCE",
            "initial_template": "turning_point_4panel",
            "page_count": 1,
        },
    )
    pdir = proj_dir / "eye-clearance"
    panels_dir = pdir / "panels"

    tl_path = _synthesize_character_face_panel(
        panels_dir / "panel_face_tl.png",
        1024,
        640,
        face_center=(0.24, 0.28),
        face_rx=92,
        face_ry=115,
    )
    with Image.open(tl_path) as tl_im:
        tl_det = detect_face_and_eye_regions(
            tl_im, {"shot_scale": "medium_shot", "prompt": "1girl, solo"}
        )
    assert tl_det["face_bbox"] is not None
    fx0, fy0, fx1, fy1 = tl_det["face_bbox"]
    assert fx0 < 0.26 and fx1 > 0.22 and fy0 < 0.30 and fy1 > 0.25

    cu_path = _synthesize_character_face_panel(
        panels_dir / "panel_face_cu.png",
        896,
        768,
        face_center=(0.50, 0.36),
        face_rx=145,
        face_ry=175,
    )
    with Image.open(cu_path) as cu_im:
        cu_det = detect_face_and_eye_regions(
            cu_im, {"shot_scale": "close_up", "prompt": "1girl, close_up"}
        )
    assert cu_det["face_bbox"] is not None

    env_path = panels_dir / "panel_env_only.png"
    with Image.new("RGB", (896, 768), "#101829") as env_new:
        env_new.save(env_path, "PNG")
    with Image.open(env_path) as env_im:
        env_det = detect_face_and_eye_regions(
            env_im,
            {"shot_scale": "wide_shot", "chunks": ["no humans", "", "", "relay vault"]},
        )
    assert env_det["face_bbox"] is None
    assert env_det["method"] == "environment_no_humans"

    tr_path = panels_dir / "panel_explicit_tr.png"
    with Image.new("RGB", (1024, 512), "#141c2e") as tr_new:
        tr_new.save(tr_path, "PNG")
    with Image.open(tr_path) as tr_im:
        exp_det = detect_face_and_eye_regions(tr_im, {"face_bbox": [640, 64, 920, 320]})
    assert exp_det["method"] == "explicit"
    assert abs(exp_det["face_bbox"][0] - (640 / 1024.0)) < 1e-3

    # Blueprint reticle Tier 4 detection
    bp_path = panels_dir / "panel_bp_reticle.png"
    BlueprintAdapter().render_panel(
        _blueprint_engine(),
        AdapterRenderRequest(
            job_id="bp_reticle",
            project_slug="eye-clearance",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r_bp",
            out_path=bp_path,
            width=768,
            height=896,
            chunks=("1girl", "", "", ""),
            crop_center=(0.68, 0.32),
        ),
    )
    with Image.open(bp_path) as bp_im:
        bp_det = detect_face_and_eye_regions(bp_im, {"shot_scale": "medium_shot"})
    assert bp_det["method"] == "blueprint_reticle"
    assert bp_det["face_bbox"] is not None

    # Composite `turning_point_4panel` via API with intentional balloon-over-face requests
    with store.get_lock("eye-clearance"):
        project = store.get_project("eye-clearance")
        p1 = project.pages[0]
        p1.slots["s1"].renders = [
            PanelRender(
                render_id="r1",
                image_path="panels/panel_face_tl.png",
                width=1024,
                height=640,
                seed=1,
                engine_id="blueprint-local",
            )
        ]
        p1.slots["s1"].balloons = [
            Balloon(speaker="Elena", text="THE SIGNAL IS RIGHT IN FRONT OF US!", position="top_left"),
            Balloon(speaker="Archive", text="CONTAINMENT SEAL ENGAGED.", position="auto"),
        ]

        p1.slots["s2"].panel_type = "environment"
        p1.slots["s2"].chunks = ["no humans, subterranean relay vault", "", "", ""]
        p1.slots["s2"].renders = [
            PanelRender(
                render_id="r2",
                image_path="panels/panel_env_only.png",
                width=896,
                height=768,
                seed=2,
                engine_id="blueprint-local",
            )
        ]
        p1.slots["s2"].captions = [Caption(text="SECTOR 04 VAULT INTERIOR.", position="top_left")]

        p1.slots["s3"].shot_scale = "close_up"
        p1.slots["s3"].renders = [
            PanelRender(
                render_id="r3",
                image_path="panels/panel_face_cu.png",
                width=896,
                height=768,
                seed=3,
                engine_id="blueprint-local",
            )
        ]
        p1.slots["s3"].balloons = [
            Balloon(speaker="Elena", text="EYES MUST STAY COMPLETELY CLEAR!", position="top_left")
        ]

        p1.slots["s4"].renders = [
            PanelRender(
                render_id="r4",
                image_path="panels/panel_bp_reticle.png",
                width=768,
                height=896,
                seed=4,
                engine_id="blueprint-local",
            )
        ]
        p1.slots["s4"].balloons = [
            Balloon(speaker="Elena", text="REROUTING AUXILIARY POWER!", position="top_right")
        ]
        store.save_project(project)

    comp_resp = client.post("/api/projects/eye-clearance/pages/1/composite")
    assert comp_resp.status_code == 200
    comp = comp_resp.json()
    lettering = {item["slot_id"]: item for item in comp["panel_lettering"]}

    tpl_slots = KOMA_TEMPLATES["turning_point_4panel"]["slots"]
    for slot_meta in tpl_slots:
        sid = slot_meta["slot_id"]
        sx0, sy0, sx1, sy1 = slot_meta["bbox"]
        sw, sh = sx1 - sx0, sy1 - sy0
        info = lettering[sid]
        resolved = info["resolved_balloons"]
        eye_norm = info["detected_eye_band_bbox"]

        if sid == "s2":
            assert info["detected_face_bbox"] is None
            continue

        assert eye_norm is not None
        eye_canvas = (
            sx0 + eye_norm[0] * sw,
            sy0 + eye_norm[1] * sh,
            sx0 + eye_norm[2] * sw,
            sy0 + eye_norm[3] * sh,
        )
        for b in resolved:
            if b["speaker"].lower() not in ("caption", "narrator", "system"):
                assert _rect_intersection_area(tuple(b["canvas_bbox"]), eye_canvas) == 0.0

        for i in range(len(resolved)):
            for j in range(i + 1, len(resolved)):
                assert (
                    _rect_intersection_area(
                        tuple(resolved[i]["canvas_bbox"]),
                        tuple(resolved[j]["canvas_bbox"]),
                    )
                    == 0.0
                )


# ---------------------------------------------------------------------------
# 4. SSE Events, Export Guards, Blueprint Cancel & Directive 5 Masked Inpaint
# ---------------------------------------------------------------------------


def test_m2_composite_sse_events_export_guards_and_blueprint_cancel(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    sse_bus = client.app.state.sse_bus

    client.post(
        "/api/projects",
        json={"slug": "sse-guard-test", "title": "SSE GUARD"},
    )

    # Continuity export fails with 400 when 0 rendered panels exist
    cont_empty = client.post("/api/projects/sse-guard-test/export/continuity")
    assert cont_empty.status_code == 400

    # PDF export fails with 400 when 0 pages selected
    pdf_empty = client.post(
        "/api/projects/sse-guard-test/export/pdf",
        json={"page_numbers": []},
    )
    assert pdf_empty.status_code == 400

    # Direct export_project_pdf fails with ValueError on 0 pages
    with pytest.raises(ValueError, match="0 pages"):
        export_project_pdf([], tmp_path / "empty.pdf")

    # Missing project returns 404
    assert client.post("/api/projects/missing-slug/pages/1/composite").status_code == 404
    assert client.post("/api/projects/sse-guard-test/pages/9/composite").status_code == 404

    # Composite emits page.composited onto SSEBus
    comp = client.post("/api/projects/sse-guard-test/pages/1/composite")
    assert comp.status_code == 200
    events = sse_bus.channel("sse-guard-test").buffered_events()
    comp_events = [ev for ev in events if ev.event == "page.composited"]
    assert len(comp_events) == 1
    assert comp_events[0].data["page_number"] == 1
    assert "pages/page_001.png" in comp_events[0].data["composite_url"]

    # Blueprint cancel_event and Directive 5 mask assertions
    adapter = BlueprintAdapter()
    engine = _blueprint_engine()
    cancelled_ev = threading.Event()
    cancelled_ev.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        adapter.render_panel(
            engine,
            AdapterRenderRequest(
                job_id="cancel_me",
                project_slug="sse-guard-test",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="r_cancel",
                out_path=tmp_path / "should_not_exist.png",
                width=512,
                height=512,
                chunks=("1girl", "", "", ""),
                cancel_event=cancelled_ev,
            ),
        )
    assert not (tmp_path / "should_not_exist.png").exists()

    # Render init panel and test masked inpaint Directive 5 (< 100 px fails, >= 100 px preserves unmasked)
    init_path = tmp_path / "init_512.png"
    adapter.render_panel(
        engine,
        AdapterRenderRequest(
            job_id="init_ok",
            project_slug="sse-guard-test",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r_init",
            out_path=init_path,
            width=512,
            height=512,
            chunks=("1girl", "", "", ""),
        ),
    )

    tiny_mask = tmp_path / "tiny_mask.png"
    with Image.new("RGBA", (512, 512), (0, 0, 0, 0)) as m_im:
        for px in range(5):
            for py in range(5):
                m_im.putpixel((px, py), (255, 255, 255, 255))  # only 25 active pixels
        m_im.save(tiny_mask, "PNG")

    with pytest.raises(ValueError, match="at least 100 active pixels"):
        adapter.inpaint_panel(
            engine,
            AdapterInpaintRequest(
                job_id="inp_tiny",
                project_slug="sse-guard-test",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="r_inp_tiny",
                out_path=tmp_path / "inp_tiny.png",
                width=512,
                height=512,
                chunks=("1girl", "", "", ""),
                init_image_path=init_path,
                mask_path=tiny_mask,
                is_masked=True,
            ),
        )

    valid_mask = tmp_path / "valid_mask.png"
    with Image.new("L", (512, 512), 0) as vm_im:
        ImageDraw.Draw(vm_im).rectangle([200, 200, 320, 320], fill=255)
        vm_im.save(valid_mask, "PNG")

    inpaint_out = tmp_path / "inp_valid.png"
    inp_res = adapter.inpaint_panel(
        engine,
        AdapterInpaintRequest(
            job_id="inp_valid",
            project_slug="sse-guard-test",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="r_inp_valid",
            out_path=inpaint_out,
            width=512,
            height=512,
            chunks=("1girl", "", "", ""),
            init_image_path=init_path,
            mask_path=valid_mask,
            is_masked=True,
        ),
    )
    assert inp_res.is_inpaint is True
    with Image.open(init_path) as im_a, Image.open(inpaint_out) as im_b:
        arr_a = np.asarray(im_a.convert("RGB"))
        arr_b = np.asarray(im_b.convert("RGB"))
        # Unmasked corner must be bit-for-bit preserved
        assert np.array_equal(arr_a[:100, :100], arr_b[:100, :100])
        # Masked interior must differ
        assert not np.array_equal(arr_a[200:320, 200:320], arr_b[200:320, 200:320])


# ---------------------------------------------------------------------------
# 5. Floating Insets, Multi-Char, Diverse Skin, Containment & M1 Lettering Interop
# ---------------------------------------------------------------------------


def test_floating_insets_multichar_diverse_skin_and_containment(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    store = client.app.state.project_store

    client.post(
        "/api/projects",
        json={
            "slug": "multichar-insets",
            "title": "MULTICHAR PROOF",
            "initial_template": "turning_point_4panel",
            "page_count": 1,
        },
    )
    pdir = proj_dir / "multichar-insets"
    panels_dir = pdir / "panels"

    duo_path = _synthesize_character_face_panel(
        panels_dir / "panel_duo_faces.png",
        1024,
        640,
        face_center=(0.22, 0.28),
        extra_faces=[(0.78, 0.28)],
        face_rx=86,
        face_ry=108,
    )
    with Image.open(duo_path) as duo_im:
        duo_det = detect_face_and_eye_regions(
            duo_im, {"shot_scale": "medium_shot", "prompt": "2girls, dialogue"}
        )
    assert len(duo_det["all_face_bboxes"]) >= 2
    assert len(duo_det["all_eye_band_bboxes"]) >= 2

    deep_skin_path = _synthesize_character_face_panel(
        panels_dir / "panel_deep_skin.png",
        1024,
        640,
        face_center=(0.22, 0.28),
        face_rx=90,
        face_ry=112,
        skin_fill="#7d523c",
    )
    cyan_skin_path = _synthesize_character_face_panel(
        panels_dir / "panel_cyan_skin.png",
        1024,
        640,
        face_center=(0.22, 0.28),
        face_rx=90,
        face_ry=112,
        skin_fill="#9ec4d8",
    )
    for p_tone in (deep_skin_path, cyan_skin_path):
        with Image.open(p_tone) as tone_im:
            det_tone = detect_face_and_eye_regions(
                tone_im,
                {"shot_scale": "medium_shot", "crop_center": [0.5, 0.35], "prompt": "1girl, solo"},
            )
        assert det_tone["method"] != "crop_center_prior"
        assert det_tone["face_bbox"][0] < 0.26

    _synthesize_character_face_panel(
        panels_dir / "panel_inset_cu.png",
        640,
        768,
        face_center=(0.50, 0.34),
        face_rx=115,
        face_ry=140,
    )

    with store.get_lock("multichar-insets"):
        project = store.get_project("multichar-insets")
        p1 = project.pages[0]
        p1.slots["s1"].renders = [
            PanelRender(
                render_id="r1",
                image_path="panels/panel_duo_faces.png",
                width=1024,
                height=640,
                seed=1,
                engine_id="blueprint-local",
            )
        ]
        p1.slots["s1"].balloons = [
            Balloon(speaker="Elena", text="LEFT CHANNEL LOCKED!", position="top_left"),
            Balloon(speaker="Kaelen", text="RIGHT RELAY SYNCHRONIZED!", position="top_right"),
        ]
        p1.slots["s2"].renders = [
            PanelRender(
                render_id="r2",
                image_path="panels/panel_deep_skin.png",
                width=1024,
                height=640,
                seed=2,
                engine_id="blueprint-local",
            )
        ]
        # Exercise Balloon with explicit 4-tuple coords=None and lock_coords=True + SfxItem outline_color
        p1.slots["s2"].balloons = [
            Balloon(speaker="Commander", text="HOLD SECTOR PERIMETER!", position="top_left", coords=None)
        ]
        p1.slots["s2"].sfx = [
            SfxItem(text="THOOM", position="bottom_right", color="#00cec9", outline_color="#10131a")
        ]

        p1.slots["s3"].renders = [
            PanelRender(
                render_id="r3",
                image_path="panels/panel_cyan_skin.png",
                width=1024,
                height=640,
                seed=3,
                engine_id="blueprint-local",
            )
        ]
        p1.slots["s3"].balloons = [
            Balloon(
                speaker="Elena",
                text="FLOATING INSET MUST NOT COVER THIS BALLOON!",
                position="bottom_right",
            )
        ]

        p1.slots["s4"].shot_scale = "close_up"
        p1.slots["s4"].renders = [
            PanelRender(
                render_id="r4",
                image_path="panels/panel_inset_cu.png",
                width=640,
                height=768,
                seed=4,
                engine_id="blueprint-local",
            )
        ]
        p1.slots["s4"].balloons = [
            Balloon(
                speaker="Kaelen",
                text="CHRONOMETER ZEROED!",
                coords=(0.05, 0.72, 0.48, 0.94),
                lock_coords=True,
            )
        ]
        store.save_project(project)

    comp_resp = client.post("/api/projects/multichar-insets/pages/1/composite")
    assert comp_resp.status_code == 200
    comp = comp_resp.json()
    lettering = {item["slot_id"]: item for item in comp["panel_lettering"]}

    tpl_slots = KOMA_TEMPLATES["turning_point_4panel"]["slots"]
    s4_meta = next(s for s in tpl_slots if s["slot_id"] == "s4")
    ix0, iy0, ix1, iy1 = s4_meta["bbox"]
    s4_matte = (ix0 - 6.0, iy0 - 6.0, ix1 + 6.0, iy1 + 6.0)

    all_canvas_balloons: list[tuple[str, tuple[float, float, float, float]]] = []
    for slot_meta in tpl_slots:
        sid = slot_meta["slot_id"]
        sx0, sy0, sx1, sy1 = slot_meta["bbox"]
        sw, sh = sx1 - sx0, sy1 - sy0
        info = lettering[sid]

        assert len(info["detected_eye_band_bboxes"]) >= (2 if sid == "s1" else 1)
        for eye_norm in info["detected_eye_band_bboxes"]:
            eye_canvas = (
                sx0 + eye_norm[0] * sw,
                sy0 + eye_norm[1] * sh,
                sx0 + eye_norm[2] * sw,
                sy0 + eye_norm[3] * sh,
            )
            for b in info["resolved_balloons"]:
                assert _rect_intersection_area(tuple(b["canvas_bbox"]), eye_canvas) == 0.0

        if not slot_meta.get("is_inset"):
            for b in info["resolved_balloons"]:
                assert _rect_intersection_area(tuple(b["canvas_bbox"]), s4_matte) == 0.0

        for b in info["resolved_balloons"]:
            all_canvas_balloons.append((sid, tuple(b["canvas_bbox"])))

    for i in range(len(all_canvas_balloons)):
        for j in range(i + 1, len(all_canvas_balloons)):
            sid_a, box_a = all_canvas_balloons[i]
            sid_b, box_b = all_canvas_balloons[j]
            assert _rect_intersection_area(box_a, box_b) == 0.0, f"{sid_a} collided with {sid_b}"

    # Verify locked 4-tuple coords was honored on s4
    assert lettering["s4"]["resolved_balloons"][0]["resolved_position"] == "coords"

    # Tight close-up balloon height containment check
    with Image.new("RGB", (400, 320), "#101829") as blank_rgb:
        _, (_bx0, by0, _bx1, by1) = resolve_balloon_placement(
            slot_rgb=blank_rgb,
            bw=176,
            bh=150,
            is_caption=False,
            requested_pos="top_left",
            is_closeup=True,
            face_info={
                "face_bbox": [0.18, 0.08, 0.82, 0.76],
                "eye_band_bbox": [0.20, 0.22, 0.80, 0.49],
            },
            placed_boxes=[],
        )
        assert by1 - by0 >= 150.0

    # Verify OSS-clean TrueType fonts load
    assert "ComicNeue" in (getattr(get_comic_font(16, bold=True), "path", "") or "")
    assert "LuckiestGuy" in (getattr(get_sfx_font(36), "path", "") or "")
    assert "Bangers" in (getattr(get_title_font(36), "path", "") or "")


# ---------------------------------------------------------------------------
# 6. Front & Back Cover Templates, Inset Toggle, 300 DPI PDF & OSS Hygiene
# ---------------------------------------------------------------------------


def test_front_and_back_cover_templates_inset_toggle_and_pdf(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    store = client.app.state.project_store

    client.post(
        "/api/projects",
        json={
            "slug": "cover-edition",
            "title": "CHRONOS ARCHIVE",
            "initial_template": "escalation_hero_insets",
            "page_count": 1,
            "include_covers": True,
        },
    )
    pdir = proj_dir / "cover-edition"

    with store.get_lock("cover-edition"):
        project = store.get_project("cover-edition")
        project.pages[0].cover_meta = CoverMeta(
            cover_title="CHRONOS ARCHIVE",
            cover_subtitle="SECTOR 04 PROTOCOL",
            issue_badge="ISSUE #01",
            tagline="Beneath Sector 04, every signal rewrites the archive.",
            accent_color="#E5484D",
            hide_inset=False,
        )
        project.pages[2].cover_meta = CoverMeta(
            cover_title="CHRONOS ARCHIVE",
            issue_badge="ISSUE #01",
            synopsis="When telemetry inside Quantum Relay Vault 04 spikes, an investigator uncovers a recursive signal.",
            dossier_subject="CLASSIFIED ARCHIVE DOSSIER // CASE 04",
            dossier_fields=[
                {"label": "INVESTIGATOR", "value": "Dr. Elena Vance"},
                {"label": "CLEARANCE", "value": "Tier-4"},
                {"label": "SECTOR", "value": "Vault 04"},
                {"label": "EDITION", "value": "300 DPI B5"},
                {"label": "STATUS", "value": "ACTIVE"},
                {"label": "ARCHIVE ID", "value": "PP-STUDIO-001"},
            ],
            accent_color="#00cec9",
        )
        store.save_project(project)

    # 1. Front Cover with hide_inset=False -> panel_count == 2
    c1 = client.post("/api/projects/cover-edition/pages/1/composite").json()
    assert c1["ok"] is True
    assert c1["panel_count"] == 2
    p1_with_path = pdir / c1["composite_path"]
    p1_with_bytes = p1_with_path.read_bytes()
    with Image.open(p1_with_path) as im_with:
        assert im_with.size == (1280, 1816)
        inset_crop_with = im_with.crop((860, 1270, 1210, 1660)).tobytes()

    # 2. Front Cover with hide_inset=True -> panel_count == 1
    c2 = client.post(
        "/api/projects/cover-edition/pages/1/composite",
        json={"cover_meta": {"hide_inset": True}},
    ).json()
    assert c2["ok"] is True
    assert c2["panel_count"] == 1
    p1_hidden_bytes = (pdir / c2["composite_path"]).read_bytes()
    assert p1_with_bytes != p1_hidden_bytes
    with Image.open(pdir / c2["composite_path"]) as im_hidden:
        assert im_hidden.size == (1280, 1816)
        inset_crop_hidden = im_hidden.crop((860, 1270, 1210, 1660)).tobytes()
    assert inset_crop_with != inset_crop_hidden

    # 3. Back Cover Dossier
    c3 = client.post("/api/projects/cover-edition/pages/3/composite").json()
    assert c3["ok"] is True
    with Image.open(pdir / c3["composite_path"]) as im_back:
        assert im_back.size == (1280, 1816)

    # 4. Compile 3-page PDF
    pdf_resp = client.post("/api/projects/cover-edition/export/pdf")
    assert pdf_resp.status_code == 200
    pdf_data = pdf_resp.json()
    assert pdf_data["page_count"] == 3
    pdf_file = pdir / pdf_data["pdf_path"]
    assert pdf_file.is_file()
    assert pdf_file.read_bytes().startswith(b"%PDF-")

    # 5. Clean-room & OSS-clean string audit across all M2 source files
    forbidden = [
        re.compile(r"BadaBoom", re.IGNORECASE),
        re.compile(r"storyboards/", re.IGNORECASE),
        re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
        re.compile(r"\.tail[0-9a-f]{4,}\.ts\.net\b", re.IGNORECASE),
        re.compile(r"/Users/[A-Za-z0-9._-]+/"),
        re.compile("/mnt/" + "user/"),
    ]
    m2_files = list((REPO_ROOT / "src" / "panelpress" / "compositor").glob("*.py")) + [
        REPO_ROOT / "src" / "panelpress" / "adapters" / "blueprint.py",
        REPO_ROOT / "src" / "panelpress" / "api" / "pages_export.py",
    ]
    for fpath in m2_files:
        text = fpath.read_text(encoding="utf-8")
        for pat in forbidden:
            assert not pat.search(text), f"Forbidden pattern {pat.pattern!r} in {fpath}"


# ---------------------------------------------------------------------------
# 7. Concurrent Composite Locking & Zero Legacy storyboards/
# ---------------------------------------------------------------------------


def test_m2_concurrent_composite_locking_and_zero_legacy_storyboards(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    client.post("/api/projects", json={"slug": "lock-race", "title": "LOCK RACE"})

    errors: list[Exception] = []

    def _composite_worker() -> None:
        try:
            for _ in range(5):
                r = client.post("/api/projects/lock-race/pages/1/composite")
                assert r.status_code == 200
        except Exception as exc:
            errors.append(exc)

    def _patch_worker() -> None:
        try:
            for idx in range(5):
                r = client.patch(
                    "/api/projects/lock-race/pages/1",
                    json={"scene_header": f"SCENE BEAT {idx}"},
                )
                assert r.status_code == 200
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_composite_worker)
    t2 = threading.Thread(target=_patch_worker)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)

    assert errors == []
    final_proj = client.get("/api/projects/lock-race").json()["project"]
    assert final_proj["pages"][0]["composite_path"] == "pages/page_001.png"
    assert not (proj_dir / "storyboards").exists()
    assert not (tmp_path / "storyboards").exists()


# ---------------------------------------------------------------------------
# 8. Directive 4 Guard: extract_512_audit_crop Rejects < 512px Sources
# ---------------------------------------------------------------------------


def test_extract_512_audit_crop_rejects_under_512px(tmp_path: Path) -> None:
    small_w = tmp_path / "small_w.png"
    small_h = tmp_path / "small_h.png"
    with Image.new("RGB", (384, 512), "#10131a") as im_w:
        im_w.save(small_w, "PNG")
    with Image.new("RGB", (512, 448), "#10131a") as im_h:
        im_h.save(small_h, "PNG")

    with pytest.raises(ValueError, match="512x512"):
        extract_512_audit_crop(small_w, (0.5, 0.35), tmp_path / "out_w.png")
    with pytest.raises(ValueError, match="512x512"):
        extract_512_audit_crop(small_h, (0.5, 0.35), tmp_path / "out_h.png")

    # API route returns 422 on < 512px source panel
    client, _, _, proj_dir = _make_client(tmp_path)
    store = client.app.state.project_store
    client.post("/api/projects", json={"slug": "tiny-crop", "title": "TINY CROP"})
    pdir = proj_dir / "tiny-crop"
    tiny_panel = pdir / "panels" / "panel_p1_s1.png"
    tiny_panel.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (384, 512), "#121624") as im_tiny:
        im_tiny.save(tiny_panel, "PNG")

    with store.get_lock("tiny-crop"):
        proj = store.get_project("tiny-crop")
        slot = proj.pages[0].slots["s1"]
        slot.renders = [
            PanelRender(
                render_id="rnd_tiny",
                image_path="panels/panel_p1_s1.png",
                width=384,
                height=512,
                seed=1,
                engine_id="blueprint-local",
            )
        ]
        slot.active_render_id = "rnd_tiny"
        store.save_project(proj)

    resp = client.post(
        "/api/projects/tiny-crop/slots/p1_s1/crop",
        json={"crop_center": [0.5, 0.5]},
    )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 9. Multi-Page Slot Crop Addressing Contract
# ---------------------------------------------------------------------------


def test_multipage_slot_crop_addressing(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    store = client.app.state.project_store
    client.post(
        "/api/projects",
        json={"slug": "multi-crop", "title": "MULTI CROP", "page_count": 2},
    )
    pdir = proj_dir / "multi-crop"
    adapter = BlueprintAdapter()
    engine = _blueprint_engine()

    with store.get_lock("multi-crop"):
        proj = store.get_project("multi-crop")
        for p_idx, page in enumerate(proj.pages, start=1):
            slot = page.slots["s1"]
            rel = f"panels/panel_{slot.panel_id}.png"
            adapter.render_panel(
                engine,
                AdapterRenderRequest(
                    job_id=f"mc_{p_idx}",
                    project_slug="multi-crop",
                    page_number=p_idx,
                    slot_id="s1",
                    panel_id=slot.panel_id,
                    render_id=f"rnd_p{p_idx}_s1",
                    out_path=pdir / rel,
                    width=768,
                    height=896,
                    chunks=("1girl", "", "", ""),
                ),
            )
            slot.renders = [
                PanelRender(
                    render_id=f"rnd_p{p_idx}_s1",
                    image_path=rel,
                    width=768,
                    height=896,
                    seed=p_idx,
                    engine_id=engine.id,
                )
            ]
            slot.active_render_id = f"rnd_p{p_idx}_s1"
        store.save_project(proj)

    # Ambiguous s1 without page_number -> 400
    ambig = client.post(
        "/api/projects/multi-crop/slots/s1/crop",
        json={"crop_center": [0.4, 0.4]},
    )
    assert ambig.status_code == 400

    # Disambiguated via ?page_number=2 -> 200 updates page 2 only
    ok_q = client.post(
        "/api/projects/multi-crop/slots/s1/crop?page_number=2",
        json={"crop_center": [0.7, 0.25]},
    )
    assert ok_q.status_code == 200
    assert ok_q.json()["page_number"] == 2
    assert ok_q.json()["crop_center"] == [0.7, 0.25]

    proj_after_q = client.get("/api/projects/multi-crop").json()["project"]
    assert proj_after_q["pages"][0]["slots"]["s1"]["crop_center"] == [0.5, 0.35]
    assert proj_after_q["pages"][1]["slots"]["s1"]["crop_center"] == [0.7, 0.25]

    # Unique panel_id p2_s1 without page_number -> 200 updates page 2 only
    ok_pid = client.post(
        "/api/projects/multi-crop/slots/p2_s1/crop",
        json={"crop_center": [0.62, 0.48]},
    )
    assert ok_pid.status_code == 200
    assert ok_pid.json()["page_number"] == 2
    assert ok_pid.json()["panel_id"] == "p2_s1"
    assert ok_pid.json()["crop_center"] == [0.62, 0.48]


def test_lettering_structural_sfx_collision_tail_and_position_normalization() -> None:
    """Track 1: normalize position aliases, suppress tails on environment panels, and avoid SFX collisions."""
    from panelpress.compositor.lettering import _normalize_pos_token, render_panel_lettering
    from panelpress.models import SfxItem, Slot

    assert _normalize_pos_token("bottom-left") == "bottom_left"
    assert _normalize_pos_token("top-right") == "top_right"
    assert _normalize_pos_token("bottom") == "bottom_center"
    assert _normalize_pos_token("left") == "mid_left"

    panel = Image.new("RGB", (600, 500), (220, 220, 225))
    slot_obj = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="environment",
        balloons=[
            Balloon(
                speaker="Wolf",
                text="Not by the hair on my chinny chin chin!",
                position="top-left",
            )
        ],
        captions=[Caption(text="muffled, from inside", position="bottom-left")],
        sfx=[SfxItem(text="KNOCK KNOCK", position="top-left")],
    )
    summary = render_panel_lettering(
        panel,
        {"bbox": [0, 0, 600, 500], "polygon": [[0, 0], [600, 0], [600, 500], [0, 500]]},
        slot_obj,
    )
    assert panel.size == (600, 500)
    assert summary["resolved_balloons"], "balloon should be placed"
    assert summary["resolved_sfx"], "SFX placement summary should be returned"
    assert summary["resolved_balloons"][0]["draw_tail"] is False
    bal_bbox = tuple(summary["resolved_balloons"][0]["canvas_bbox"])
    sfx_bbox = tuple(summary["resolved_sfx"][0]["canvas_bbox"])
    assert _rect_intersection_area(bal_bbox, sfx_bbox) == 0


def test_lettering_sfx_normalization_caption_clearance_and_small_panel_non_overlap() -> None:
    """Fix 2: normalize SFX parentheticals, keep >=10px clearance from bottom captions, and prevent small-slot overlap."""
    import math

    from panelpress.compositor.lettering import normalize_sfx_text, render_panel_lettering
    from panelpress.models import Slot

    assert normalize_sfx_text("whoosh (wind)") == "WHOOSH"
    assert normalize_sfx_text("crackle (fire)") == "CRACKLE"
    assert normalize_sfx_text("*hiss (steam)*") == "HISS"

    # Case 1: 600x500 panel with bottom caption + bottom-right SFX keeps >= 10px clearance
    panel_lg = Image.new("RGB", (600, 500), (225, 225, 230))
    slot_lg = Slot(
        slot_id="s3",
        panel_id="p4_s3",
        panel_type="environment",
        captions=[Caption(text="Just outside the cottage as dusk falls.", position="bottom-center")],
        sfx=[SfxItem(text="whoosh (wind)", position="bottom-right")],
    )
    sum_lg = render_panel_lettering(
        panel_lg,
        {"bbox": [0, 0, 600, 500], "polygon": [[0, 0], [600, 0], [600, 500], [0, 500]]},
        slot_lg,
    )
    assert sum_lg["resolved_sfx"][0]["text"] == "WHOOSH"
    cap_box = tuple(sum_lg["resolved_balloons"][0]["canvas_bbox"])
    sfx_box = tuple(sum_lg["resolved_sfx"][0]["canvas_bbox"])
    assert _rect_intersection_area(cap_box, sfx_box) == 0.0
    dx = max(0.0, max(cap_box[0] - sfx_box[2], sfx_box[0] - cap_box[2]))
    dy = max(0.0, max(cap_box[1] - sfx_box[3], sfx_box[1] - cap_box[3]))
    assert math.hypot(dx, dy) >= 10.0

    # Case 2: Small 468x388 panel with both a bottom caption and a bottom-left speech balloon has zero overlap
    panel_sm = Image.new("RGB", (468, 388), (225, 225, 230))
    slot_sm = Slot(
        slot_id="s2",
        panel_id="p1_s2",
        panel_type="character",
        captions=[Caption(text="Three steaming bowls on the oak table.", position="bottom-center")],
        balloons=[
            Balloon(
                speaker="Goldilocks",
                text="Ooh, something smells delicious inside!",
                position="bottom-left",
            )
        ],
    )
    sum_sm = render_panel_lettering(
        panel_sm,
        {"bbox": [0, 0, 468, 388], "polygon": [[0, 0], [468, 0], [468, 388], [0, 388]]},
        slot_sm,
    )
    assert len(sum_sm["resolved_balloons"]) == 2
    box_a = tuple(sum_sm["resolved_balloons"][0]["canvas_bbox"])
    box_b = tuple(sum_sm["resolved_balloons"][1]["canvas_bbox"])
    assert _rect_intersection_area(box_a, box_b) == 0.0


def test_compact_inset_balloon_sizing_and_torso_avoidance() -> None:
    """Insets use compact balloon bounds and non-closeup panels avoid parking bubbles on upper torsos."""
    from panelpress.compositor.lettering import render_panel_lettering
    from panelpress.models import Slot

    panel_inset = Image.new("RGB", (408, 488), (225, 225, 230))
    slot_inset = Slot(
        slot_id="s4",
        panel_id="p1_s4",
        panel_type="character",
        balloons=[Balloon(speaker="Valentina", text="Always are.", style="whisper")],
    )
    sum_inset = render_panel_lettering(
        panel_inset,
        {
            "bbox": [0, 0, 408, 488],
            "polygon": [[0, 0], [408, 0], [408, 488], [0, 488]],
            "is_inset": True,
        },
        slot_inset,
    )
    bx0, by0, bx1, by1 = sum_inset["resolved_balloons"][0]["canvas_bbox"]
    assert (bx1 - bx0) <= 170.0
    assert (by1 - by0) <= 120.0

    # Non-closeup medium shot with centered face [220..380, 120..260] -> torso band sits at [172..428, 260..491]
    panel_med = Image.new("RGB", (600, 600), (235, 235, 240))
    face_info = {
        "face_bbox": [220 / 600, 120 / 600, 380 / 600, 260 / 600],
        "eye_band_bbox": [230 / 600, 150 / 600, 370 / 600, 200 / 600],
        "tail_target": [0.5, 0.38],
        "all_face_bboxes": [[220 / 600, 120 / 600, 380 / 600, 260 / 600]],
        "all_eye_band_bboxes": [[230 / 600, 150 / 600, 370 / 600, 200 / 600]],
        "all_tail_targets": [[0.5, 0.38]],
    }
    _, box = resolve_balloon_placement(
        slot_rgb=panel_med,
        bw=180.0,
        bh=110.0,
        is_caption=False,
        requested_pos="auto",
        is_closeup=False,
        face_info=face_info,
        placed_boxes=[],
        target_tail_px=(300.0, 228.0),
    )
    torso_guard = (220.0 - 0.30 * 160.0, 260.0, 380.0 + 0.30 * 160.0, 260.0 + 1.65 * 140.0)
    assert _rect_intersection_area(box, torso_guard) == 0.0


def test_speech_balloon_reading_order_short_width_and_cover_header_suppression() -> None:
    """Two-balloon panels preserve chronological reading order, short punches stay compact, and internal COVER headers stay off front covers."""
    from panelpress.compositor.koma import _resolve_cover_meta
    from panelpress.compositor.lettering import render_panel_lettering
    from panelpress.models import Slot

    # 1. Two-speaker panel: Balloon 0 must never sit strictly below Balloon 1 in LTR reading order
    panel_two = Image.new("RGB", (620, 760), (228, 224, 218))
    slot_two = Slot(
        slot_id="s4",
        panel_id="p2_s4",
        panel_type="character",
        balloons=[
            Balloon(speaker="Sofia", text="And what did you think you'd find?", position="top-left"),
            Balloon(speaker="Lucas", text="Deal.", position="bottom-right"),
        ],
    )
    pdata = {
        "panel_id": "p2_s4",
        "panel_type": "character",
        "dialogue": [b.model_dump(mode="python") for b in slot_two.balloons],
        "face_bbox": [0.22, 0.24, 0.38, 0.38],
        "face_bboxes": [[0.22, 0.24, 0.38, 0.38], [0.56, 0.22, 0.72, 0.36]],
        "speaker_face_bboxes": {
            "Sofia": [0.22, 0.24, 0.38, 0.38],
            "Lucas": [0.56, 0.22, 0.72, 0.36],
        },
    }
    summary = render_panel_lettering(
        panel_two,
        {"bbox": [0, 0, 620, 760], "polygon": [[0, 0], [620, 0], [620, 760], [0, 760]]},
        pdata,
        reading_direction="ltr",
    )
    assert len(summary["resolved_balloons"]) == 2
    b0 = summary["resolved_balloons"][0]["canvas_bbox"]
    b1 = summary["resolved_balloons"][1]["canvas_bbox"]
    # Opening balloon must not sit lower than reply balloon
    assert b0[1] <= b1[1] + 24.0
    # Short 1-word reply ("Deal.") should stay compact rather than a giant 210x104 oval
    assert (b1[2] - b1[0]) < 150.0
    assert (b1[3] - b1[1]) < 85.0

    # 2. Front cover subtitle never leaks internal "COVER — ..." scene_header
    meta_internal = _resolve_cover_meta(
        {
            "scene_header": "COVER — After Hours in Amalfi: Sofia and Lucas in close",
            "cover_meta": {"cover_title": "After Hours in Amalfi", "cover_subtitle": ""},
        },
        "After Hours in Amalfi",
    )
    assert meta_internal["cover_subtitle"] == ""

    meta_front_hdr = _resolve_cover_meta(
        {
            "scene_header": "FRONT COVER — Internal Layout Description",
            "cover_meta": {"cover_title": "Other Title", "cover_subtitle": ""},
        },
        "Other Title",
    )
    assert meta_front_hdr["cover_subtitle"] == ""

    meta_explicit = _resolve_cover_meta(
        {
            "scene_header": "COVER — After Hours in Amalfi",
            "cover_meta": {"cover_title": "After Hours in Amalfi", "cover_subtitle": "Chapter 1: Salt & Silk"},
        },
        "After Hours in Amalfi",
    )
    assert meta_explicit["cover_subtitle"] == "Chapter 1: Salt & Silk"

    # 3. Long thought cloud in an inset must never collapse into a skinny vertical totem pole
    inset_im = Image.new("RGB", (408, 488), (30, 34, 48))
    inset_pdata = {
        "panel_id": "p6_s4",
        "panel_type": "character",
        "dialogue": [
            {
                "speaker": "Sera",
                "text": "This is what he tried to expose. Three years ago... before they burned his ship out of the sky.",
                "style": "thought",
                "position": "auto",
            }
        ],
        "face_bbox": [0.32, 0.08, 0.62, 0.42],
        "all_face_bboxes": [[0.32, 0.08, 0.62, 0.42]],
    }
    inset_sum = render_panel_lettering(
        inset_im,
        {
            "bbox": [0, 0, 408, 488],
            "polygon": [[0, 0], [408, 0], [408, 488], [0, 488]],
            "is_inset": True,
        },
        inset_pdata,
    )
    tb = inset_sum["resolved_balloons"][0]["canvas_bbox"]
    tb_w = tb[2] - tb[0]
    tb_h = tb[3] - tb[1]
    assert tb_w >= 160.0
    assert tb_h <= tb_w * 1.85


def test_three_balloon_compact_inset_reading_order_and_long_scalloped_fit() -> None:
    """3-balloon compact insets preserve LTR/RTL reading order with zero overlap, and long shout/thought text fits cleanly."""
    from panelpress.compositor.lettering import _rect_intersection_area, render_panel_lettering

    for pw, ph in ((340, 360), (408, 488)):
        for direction in ("ltr", "rtl"):
            im = Image.new("RGB", (pw, ph), (40, 45, 60))
            pdata = {
                "panel_id": f"p_3b_{pw}_{direction}",
                "panel_type": "character",
                "dialogue": [
                    {"speaker": "Alice", "text": "Wait, hold on!", "style": "speech", "position": "auto"},
                    {"speaker": "Bob", "text": "No time to explain!", "style": "speech", "position": "auto"},
                    {"speaker": "Alice", "text": "Then jump now!", "style": "shout", "position": "auto"},
                ],
                "face_bboxes": [[0.18, 0.28, 0.44, 0.56], [0.56, 0.28, 0.82, 0.56]],
                "speaker_face_bboxes": {
                    "Alice": [0.18, 0.28, 0.44, 0.56],
                    "Bob": [0.56, 0.28, 0.82, 0.56],
                },
            }
            res = render_panel_lettering(
                im,
                {"bbox": [0, 0, pw, ph], "polygon": [[0, 0], [pw, 0], [pw, ph], [0, ph]], "is_inset": True},
                pdata,
                reading_direction=direction,
            )
            boxes = [b["canvas_bbox"] for b in res["resolved_balloons"]]
            assert len(boxes) == 3
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    assert _rect_intersection_area(boxes[i], boxes[j]) == 0.0
            for i in range(len(boxes) - 1):
                b_prev, b_cur = boxes[i], boxes[i + 1]
                assert b_cur[1] >= b_prev[1] - 24.0
                cy_prev = (b_prev[1] + b_prev[3]) * 0.5
                cy_cur = (b_cur[1] + b_cur[3]) * 0.5
                if abs(cy_cur - cy_prev) < 42.0:
                    if direction == "ltr":
                        assert b_cur[0] >= b_prev[0] - 20.0
                    else:
                        assert b_cur[2] <= b_prev[2] + 20.0

    # Long (>200 char) shout/thought inside narrow 320x280 inset renders without crash or clipped box
    long_line = (
        "Listen very carefully because we only get one single chance to overload the golden astrolabe "
        "before the vault seals forever and drags the whole archipelago down into the storm clouds below!"
    )
    for bstyle in ("shout", "thought"):
        im_n = Image.new("RGB", (320, 280), (30, 35, 50))
        res_n = render_panel_lettering(
            im_n,
            {"bbox": [0, 0, 320, 280], "polygon": [[0, 0], [320, 0], [320, 280], [0, 280]], "is_inset": True},
            {
                "panel_id": f"p_long_{bstyle}",
                "panel_type": "character",
                "dialogue": [{"speaker": "Sera", "text": long_line, "style": bstyle, "position": "auto"}],
                "face_bboxes": [[0.35, 0.15, 0.65, 0.55]],
            },
        )
        assert len(res_n["resolved_balloons"]) == 1
        bx = res_n["resolved_balloons"][0]["canvas_bbox"]
        assert (bx[2] - bx[0]) >= 120.0
        assert (bx[3] - bx[1]) >= 140.0


def test_compact_thought_cloud_bubblegum_sans_has_clear_side_margins(monkeypatch) -> None:
    """Compact scalloped thought clouds keep wide fonts like bubblegum_sans clear of outer cloud curves."""
    import panelpress.compositor.lettering as let_mod

    recorded_lines: list[list[str]] = []
    orig_wrap = let_mod.wrap_vertical_manga_text

    def _spy_wrap(txt, font, max_w):
        res = orig_wrap(txt, font, max_w)
        recorded_lines.append(list(res))
        return res

    monkeypatch.setattr(let_mod, "wrap_vertical_manga_text", _spy_wrap)

    im = Image.new("RGB", (408, 488), (20, 28, 42))
    res = let_mod.render_panel_lettering(
        im,
        {"bbox": [0, 0, 408, 488], "polygon": [[0, 0], [408, 0], [408, 488], [0, 488]], "is_inset": True},
        {
            "panel_id": "p6_s4",
            "panel_type": "character",
            "dialogue": [
                {
                    "speaker": "Sera",
                    "text": "He tried to expose this... before they burned his ship.",
                    "style": "thought",
                    "position": "auto",
                }
            ],
            "face_bboxes": [[0.40, 0.15, 0.63, 0.40]],
        },
        dialogue_font="bubblegum_sans",
    )
    assert len(res["resolved_balloons"]) == 1
    assert recorded_lines and not recorded_lines[-1][-1].endswith("...")
    x0, y0, x1, y1 = res["resolved_balloons"][0]["canvas_bbox"]
    bw, bh = x1 - x0, y1 - y0
    assert bw >= 180.0
    # Verify inner side margins inside the solid-white inscribed core stay ink-free
    top_y = int(y0 + bh * 0.28)
    bot_y = int(y1 - bh * 0.28)
    left_band = im.crop((int(x0 + bw * 0.11), top_y, int(x0 + bw * 0.16), bot_y))
    right_band = im.crop((int(x1 - bw * 0.16), top_y, int(x1 - bw * 0.11), bot_y))
    for band in (left_band, right_band):
        assert min(px[0] for px in band.get_flattened_data()) > 200


def test_normalize_interior_scene_label_deduplicates_scene_prefix() -> None:
    from panelpress.compositor.koma import _normalize_interior_scene_label

    assert _normalize_interior_scene_label("PAGE 2 -- Scene 2: Rain", None, 3) == "SCENE 2: RAIN"
    assert _normalize_interior_scene_label("PAGE 3 - Scene 3 - Alley", None, 4) == "SCENE 3 — ALLEY"
    assert _normalize_interior_scene_label("PAGE 3 — Scene 3 — Alley", None, 4) == "SCENE 3 — ALLEY"
    assert _normalize_interior_scene_label("PAGE 3 – Scene 3 – Alley", None, 4) == "SCENE 3 — ALLEY"
    assert (
        _normalize_interior_scene_label("PAGE 2 -- Rooftop Escape", None, 3)
        == "SCENE 2 -- ROOFTOP ESCAPE"
    )
    assert (
        _normalize_interior_scene_label("SCENE 2 -- Scene 2: The Drop", None, 2)
        == "SCENE 2: THE DROP"
    )
    assert _normalize_interior_scene_label("PAGE 2 -- Opening Beat", None, 2) == "PAGE 2 -- OPENING BEAT"


def test_bundled_fonts_render_em_and_en_dashes_natively() -> None:
    """All bundled SIL OFL / Apache-2.0 fonts render native Unicode '—' and '–' without tofu or crashes."""
    from PIL import ImageFont

    from panelpress.compositor.fonts import FONT_CATALOG, resolve_catalog_font_file
    from panelpress.compositor.lettering import sanitize_comic_text

    assert sanitize_comic_text("Hold on—wait a beat–just two seconds!") == "Hold on—wait a beat–just two seconds!"
    assert sanitize_comic_text("*Stop—now!*") == "Stop—now!"

    font_files = sorted(
        {
            fname
            for entry in FONT_CATALOG
            for fname in (entry.get("regular_file"), entry.get("bold_file"))
            if isinstance(fname, str) and fname
        }
    )
    assert len(font_files) >= 14
    for fname in font_files:
        fpath = resolve_catalog_font_file(fname)
        assert fpath is not None and fpath.is_file(), f"Missing bundled font {fname}"
        font = ImageFont.truetype(str(fpath), 24)
        for dash in ("—", "–"):
            im = Image.new("RGB", (80, 60), (255, 255, 255))
            draw = ImageDraw.Draw(im)
            draw.text((10, 10), dash, font=font, fill=(0, 0, 0))
            arr = np.asarray(im)
            # Non-empty dark ink pixels confirm glyph rendered (not blank missing glyph)
            assert int(np.sum(arr < 200)) > 0, f"{fname} failed to render {dash!r}"
            bbox = font.getbbox(dash)
            assert bbox[2] > bbox[0], f"{fname} returned zero-width bbox for {dash!r}"
            im.close()


def test_letter_mode_reach_exact_tail_and_explicit_box_font_scaling() -> None:
    from PIL import Image, ImageDraw

    from panelpress.compositor import lettering

    im = Image.new("RGB", (600, 600), (20, 20, 30))
    draw = ImageDraw.Draw(im)
    # Balloon near top with explicit tail aimed 110px down to (200, 310)
    lettering.draw_manga_balloon(
        draw,
        "THE TRACE IS LIVE.",
        "Nova",
        (60.0, 40.0, 340.0, 200.0),
        (200.0, 310.0),
        reach_exact_tail=True,
        use_explicit_box=True,
    )
    # Tail polygon should extend cleanly past the 36px cap all the way near y=300+
    band = im.crop((190, 280, 210, 312))
    assert any(px[0] > 230 and px[1] > 230 and px[2] > 230 for px in band.get_flattened_data())


def test_bw_manga_back_cover_clamps_cyan_dossier_accents_to_monochrome(tmp_path: Path) -> None:
    from panelpress.compositor.koma import render_koma_page

    back_path = tmp_path / "bw_back.png"
    front_path = tmp_path / "bw_front.png"
    render_koma_page(
        {
            "page_number": 1,
            "template_id": "front_cover_hero",
            "scene_header": "FRONT COVER",
            "cover_meta": {
                "cover_title": "SHADOW STATION",
                "cover_subtitle": "CHAPTER 1",
                "issue_badge": "CH. 01",
                "tagline": "Some trains never arrive.",
            },
            "panels": [
                {"slot_id": "s1", "panel_id": "p1_s1", "panel_type": "character"},
                {"slot_id": "s2", "panel_id": "p1_s2", "panel_type": "character"},
            ],
        },
        front_path,
        comic_title="SHADOW STATION",
        render_mode="bw_manga",
    )
    render_koma_page(
        {
            "page_number": 6,
            "template_id": "back_cover_dossier",
            "scene_header": "BACK COVER",
            "cover_meta": {
                "cover_title": "SHADOW STATION",
                "issue_badge": "CH. 01",
                "synopsis": "Noir mystery on platform three.",
                "dossier_subject": "INSPECTOR KENJI SATO",
            },
            "panels": [
                {"slot_id": "s1", "panel_id": "p6_s1", "panel_type": "environment"},
                {"slot_id": "s2", "panel_id": "p6_s2", "panel_type": "character"},
            ],
        },
        back_path,
        comic_title="SHADOW STATION",
        render_mode="bw_manga",
    )
    # Verify front-cover canopies/tagline/footer and back-cover header/synopsis/dossier/colophon
    # cards are strictly neutral monochrome (zero cyan/navy chroma) while preserving canonical page gutters
    with Image.open(front_path) as im:
        assert im.mode == "RGB"
        assert im.size == (1280, 1816)
        arr = np.asarray(im, dtype=np.int16)
        for region in (arr[28:84, 30:1250], arr[1660:1712, 48:820], arr[1726:1788, 48:1230]):
            max_chroma = int(
                max(
                    np.max(np.abs(region[:, :, 0] - region[:, :, 1])),
                    np.max(np.abs(region[:, :, 1] - region[:, :, 2])),
                    np.max(np.abs(region[:, :, 0] - region[:, :, 2])),
                )
            )
            assert max_chroma == 0

    with Image.open(back_path) as im:
        assert im.mode == "RGB"
        assert im.size == (1280, 1816)
        arr = np.asarray(im, dtype=np.int16)
        for region in (
            arr[10:66, 20:1260],
            arr[1046:1422, 40:794],
            arr[1448:1670, 40:1240],
            arr[1694:1782, 40:1240],
        ):
            max_chroma = int(
                max(
                    np.max(np.abs(region[:, :, 0] - region[:, :, 1])),
                    np.max(np.abs(region[:, :, 1] - region[:, :, 2])),
                    np.max(np.abs(region[:, :, 0] - region[:, :, 2])),
                )
            )
            assert max_chroma == 0


def test_recessed_frame_breakout_zero_mirror_genuine_pixels_and_exclusions(tmp_path: Path) -> None:
    """Recessed-frame breakouts expose #F4F5F8 gutter, redraw recessed chrome, never mirror RGB,
    follow diagonal contours, skip is_inset panels, reject full-width scenery/fragment noise, and honor RGBA masks."""
    from panelpress.compositor.koma import render_koma_page
    from panelpress.models import Page, PageChromeConfig, Slot

    # 1. Distinct horizontal color bands at exact native coordinates to prove ZERO mirroring:
    #    y=0..10 green crown, y=10..24 magenta visor, y=24..160 cyan/orange cloak
    tpl = "establishing_5panel"
    s3_meta = KOMA_TEMPLATES[tpl]["slots"][2]
    s3_bbox = s3_meta["bbox"]
    pw3, ph3 = s3_bbox[2] - s3_bbox[0], s3_bbox[3] - s3_bbox[1]

    fig_im = Image.new("RGB", (pw3, ph3), (18, 22, 34))
    fd = ImageDraw.Draw(fig_im)
    cx_local = pw3 // 2
    # Slant-safe figure starting from row 0 (so even at slanted left/right top edges it touches outer edge)
    fd.rectangle([cx_local - 55, 0, cx_local + 55, 22], fill=(35, 220, 65))      # green crown (top)
    fd.rectangle([cx_local - 55, 22, cx_local + 55, 44], fill=(225, 45, 210))   # magenta visor
    fd.rectangle([cx_local - 65, 44, cx_local + 65, 160], fill=(235, 140, 40))  # orange cloak (interior)
    p_fig = tmp_path / "panels" / "p_fig.png"
    p_fig.parent.mkdir(parents=True, exist_ok=True)
    fig_im.save(p_fig)

    # Full-width scenery slab (must be REJECTED)
    scenery_im = Image.new("RGB", (pw3, ph3), (18, 22, 34))
    ImageDraw.Draw(scenery_im).rectangle([10, 0, pw3 - 10, 120], fill=(210, 90, 60))
    p_scenery = tmp_path / "panels" / "p_scenery.png"
    scenery_im.save(p_scenery)

    # Noisy multi-fragment texture (16 disconnected small dots/sparks, must be REJECTED)
    noisy_im = Image.new("RGB", (pw3, ph3), (18, 22, 34))
    nd = ImageDraw.Draw(noisy_im)
    for k in range(14):
        sx = 25 + k * ((pw3 - 60) // 13)
        nd.rectangle([sx, 2, sx + 12, 22], fill=(240, 200, 60))
        nd.rectangle([sx + 2, ph3 // 4, sx + 12, ph3 // 4 + 12], fill=(240, 200, 60))
    p_noisy = tmp_path / "panels" / "p_noisy.png"
    noisy_im.save(p_noisy)

    slots: dict[str, Slot] = {}
    for sid in KOMA_TEMPLATES[tpl]["slot_ids"]:
        img_rel = "panels/p_fig.png" if sid == "s3" else ("panels/p_scenery.png" if sid == "s2" else "panels/p_noisy.png")
        sl = Slot(
            slot_id=sid,
            panel_id=f"p1_{sid}",
            active_render_id="r1",
            renders=[
                PanelRender(
                    render_id="r1",
                    image_path=img_rel,
                    width=512,
                    height=512,
                    seed=1,
                    engine_id="blueprint-local",
                )
            ],
        )
        if sid in ("s3", "s2", "s4"):
            sl.breakout_edges = ["top"]
            sl.breakout_strength = 0.8
        slots[sid] = sl

    out_png = tmp_path / "recessed_page.png"
    meta: dict = {}
    render_koma_page(
        Page(page_number=1, template_id=tpl, slots=slots),
        out_png,
        comic_title="RECESSED TEST",
        project_root=tmp_path,
        metadata_out=meta,
        page_chrome=PageChromeConfig(border_style="woodblock_double", border_width=4),
    )
    comp = np.asarray(Image.open(out_png))

    # Only s3 succeeded; s2 (full-width scenery) and s4 (multi-fragment noise) were rejected
    applied_ids = [b["slot_id"] for b in meta["breakouts_applied"]]
    assert applied_ids == ["s3"]
    ext = meta["breakouts_applied"][0]["extension_px"]
    assert 20 <= ext <= 40

    # At center x of s3, original top polygon edge is y=468; recessed frame is around y=468+ext
    cx3 = (s3_bbox[0] + s3_bbox[2]) // 2
    y_edge_3 = 468
    # Exposed gutter wing (left of figure, inside [468+6 .. 468+ext-4]) is clean #F4F5F8 (244, 245, 248)
    wing_px = comp[y_edge_3 + 12, s3_bbox[0] + 45]
    assert np.all(wing_px >= 240), f"Expected #F4F5F8 exposed gutter in recessed wing, got {wing_px}"

    # Genuine un-mirrored pixels at exact native coordinates (no [::-1] inversion!):
    # Green crown stays near top (y_edge_3 + 10), magenta visor below it (y_edge_3 + 30)
    px_crown = comp[y_edge_3 + 10, cx3]
    px_visor = comp[y_edge_3 + 30, cx3]
    assert px_crown[1] > 180 and px_crown[0] < 100, f"Expected green crown at native y, got {px_crown}"
    assert px_visor[0] > 180 and px_visor[2] > 160 and px_visor[1] < 100, f"Expected magenta visor below crown, got {px_visor}"

    # Above original polygon border (y_edge_3 - 10) is pure #F4F5F8 gutter (zero outward mirror smear)
    px_above = comp[y_edge_3 - 10, cx3]
    assert np.all(px_above >= 240), f"Mirror smear leaked above original border: {px_above}"

    # Recessed ink border line appears on the wing at y = y_edge_3 + ext (dark ink pixel)
    wing_border_slice = comp[y_edge_3 + ext - 4 : y_edge_3 + ext + 6, s3_bbox[0] + 45]
    assert np.any(np.mean(wing_border_slice, axis=1) < 60), "Recessed ink border missing on wing"

    # 2. Diagonal slanted polygon adherence + is_inset skip + explicit RGBA mask
    tpl_d = "turning_point_4panel"
    # s4 is floating inset -> must be skipped in Pass 1C even with breakout_edges=["top"]
    # s1 has slanted bottom edge -> test explicit RGBA mask on s1 bottom
    s1_bbox = KOMA_TEMPLATES[tpl_d]["slots"][0]["bbox"]
    pw1, ph1 = s1_bbox[2] - s1_bbox[0], s1_bbox[3] - s1_bbox[1]
    im_s1 = Image.new("RGB", (pw1, ph1), (20, 25, 40))
    ImageDraw.Draw(im_s1).rectangle([pw1 // 2 - 60, ph1 - 120, pw1 // 2 + 60, ph1], fill=(230, 70, 70))
    p_s1 = tmp_path / "panels" / "p_s1.png"
    im_s1.save(p_s1)

    rgba_mask = Image.new("RGBA", (pw1, ph1), (255, 255, 255, 0))
    ImageDraw.Draw(rgba_mask).rectangle([pw1 // 2 - 50, ph1 - 110, pw1 // 2 + 50, ph1], fill=(10, 10, 10, 255))
    p_mask = tmp_path / "panels" / "s1_mask.png"
    rgba_mask.save(p_mask)

    slots_d: dict[str, Slot] = {}
    for sid in KOMA_TEMPLATES[tpl_d]["slot_ids"]:
        sl = Slot(
            slot_id=sid,
            panel_id=f"p2_{sid}",
            active_render_id="r1",
            renders=[
                PanelRender(
                    render_id="r1",
                    image_path="panels/p_s1.png",
                    width=512,
                    height=512,
                    seed=1,
                    engine_id="blueprint-local",
                )
            ],
        )
        if sid == "s1":
            sl.breakout_edges = ["bottom"]
            sl.breakout_strength = 0.75
            sl.breakout_mask_path = str(p_mask)
        elif sid == "s4":
            sl.breakout_edges = ["top"]
            sl.breakout_strength = 0.9
        slots_d[sid] = sl

    meta_d: dict = {}
    out_d = tmp_path / "recessed_diag_inset.png"
    render_koma_page(
        Page(page_number=1, template_id=tpl_d, slots=slots_d),
        out_d,
        comic_title="INSET SKIP",
        project_root=tmp_path,
        metadata_out=meta_d,
    )
    assert [b["slot_id"] for b in meta_d["breakouts_applied"]] == ["s1"]
    assert meta_d["breakouts_applied"][0]["recessed"] is True








