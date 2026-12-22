"""Clean-room Wave 1 & Wave 2 tests for cast resolution, turnaround safety, receipts, and wardrobe states."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import AdapterRenderRequest, AdapterRenderResult
from panelpress.app import create_app
from panelpress.mcp_server import PanelPressMCPServer, build_mcp_server_for_app
from panelpress.models import (
    Balloon,
    CastMember,
    CastSheetQaReport,
    CastWardrobeState,
    EngineConfig,
    ProjectState,
    RenderRequest,
    Slot,
)
from panelpress.render_service import (
    _cast_sheet_path,
    find_missing_cast_sheets_for_slot,
    resolve_slot_cast_members,
    resolve_slot_reference_images,
)


def _write_clean_studio_yaml(cfg_path: Path) -> None:
    cfg_path.write_text(
        "version: 1\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: test-comfy\n"
        "    name: Test Comfy Studio\n"
        "    role: image\n"
        "    adapter: comfyui\n"
        "    endpoint: http://127.0.0.1:8188\n"
        "    default_model: qwen_image_2.1_turbo_q8p.ckpt\n"
        "    enabled: true\n",
        encoding="utf-8",
    )


def _make_studio_png(path: Path, *, size: tuple[int, int] = (512, 512)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(im)
    w, h = size
    draw.rectangle([w // 3, h // 6, (2 * w) // 3, (5 * h) // 6], fill=(40, 80, 140))
    im.save(path, format="PNG")
    return path


class _RecordingImageAdapter:
    adapter_type = "comfyui"

    def __init__(self) -> None:
        self.requests: list[AdapterRenderRequest] = []

    def probe(self, engine: EngineConfig) -> Any:
        from panelpress.adapters.base import EngineProbeResult

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            models=["qwen_image_2.1_turbo_q8p.ckpt", "flux_3_klein_q8p.ckpt"],
        )

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: Any = None,
    ) -> AdapterRenderResult:
        del emit_event
        self.requests.append(req)
        req.out_path.parent.mkdir(parents=True, exist_ok=True)
        _make_studio_png(req.out_path, size=(req.width, req.height))
        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=req.width,
            height=req.height,
            seed=req.seed,
            engine_id=engine.id,
            model=str(req.model or engine.default_model or ""),
            sampler=req.sampler,
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=False,
        )


def _make_sample_project(cast: dict[str, CastMember]) -> ProjectState:
    return ProjectState(
        slug="clockwork-alley",
        title="Clockwork Alley",
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        cast=cast,
    )


def test_wave1_cast_resolution_stopwords_shared_tokens_gaze_props_and_pins() -> None:
    cast = {
        "theo": CastMember(id="theo", name="Theo the Baker"),
        "elena": CastMember(id="elena", name="Elena Vance"),
        "marcus": CastMember(id="marcus", name="Marcus Vance"),
        "ada": CastMember(id="ada", name="Ada Boss"),
    }
    proj = _make_sample_project(cast)

    # 1. Stopword 'the' and 'baker' and 'boss' must NOT match unpinned prompt prose
    s_stop = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=[
            "Elena standing at the counter inside the dark bakery near the boss desk",
            "warm coat",
            "checking a pocket watch",
            "morning sunlight",
        ],
    )
    assert [m.id for m in resolve_slot_cast_members(s_stop, proj)] == ["elena"]

    # 2. Shared surname 'Vance' across Elena Vance and Marcus Vance must NOT pull either
    s_shared = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=["Detective Vance reviewing a ledger on the desk", "", "", ""],
    )
    assert resolve_slot_cast_members(s_shared, proj) == []

    # 3. Prop-only cues skip text scan and single-cast fallback
    single_proj = _make_sample_project({"elena": cast["elena"]})
    for cue in (
        "Close view of a brass pocket watch on oak table",
        "Hands holding a letter, no face visible",
        "Empty cobblestone street, no humans",
    ):
        s_prop = Slot(slot_id="s1", panel_id="p1_s1", chunks=[cue, "", "", ""])
        assert resolve_slot_cast_members(s_prop, single_proj) == []
        assert resolve_slot_cast_members(s_prop, proj) == []

    # 4. Expanded gaze phrases strip target when shared interaction tokens are absent
    s_gaze = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=[
            "Elena glaring at Marcus, nodding at Theo, smiling at ada toward marcus",
            "",
            "",
            "",
        ],
    )
    assert [m.id for m in resolve_slot_cast_members(s_gaze, proj)] == ["elena"]

    # 5. Pinned character_profile_ids returns immediately without running text scan
    s_pinned = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        character_profile_ids=["marcus"],
        chunks=["Marcus and Elena talking together at the dock", "", "", ""],
        balloons=[Balloon(speaker="Theo the Baker", text="Watch out!")],
    )
    assert [m.id for m in resolve_slot_cast_members(s_pinned, proj)] == ["marcus"]

    # 6. Environment slots always resolve []
    s_env = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        panel_type="environment",
        character_profile_ids=["elena"],
        chunks=["Elena and Marcus", "", "", ""],
    )
    assert resolve_slot_cast_members(s_env, proj) == []


def test_wave1_turnaround_fallback_guardrail(tmp_path: Path) -> None:
    pdir = tmp_path / "proj"
    turn_path = _make_studio_png(pdir / "cast" / "elena_turnaround_ren_1.png", size=(1024, 512))
    front_path = _make_studio_png(pdir / "cast" / "elena_front_1.png")
    portrait_path = _make_studio_png(pdir / "cast" / "elena_sheet_ren_2.png")
    qa_marked_turn = _make_studio_png(pdir / "cast" / "elena_grid_ren_3.png")

    # Case A: turnaround listed first, single-figure sheet exists -> picks single-figure
    m_a = CastMember(
        id="elena",
        name="Elena Vance",
        sheet_paths=[f"cast/{turn_path.name}", f"cast/{portrait_path.name}"],
    )
    assert _cast_sheet_path(m_a, pdir) == f"cast/{portrait_path.name}"

    # Case B: only turnaround in sheet_paths, but variant_sheets["turnaround_views"][0] exists -> picks front view
    m_b = CastMember(
        id="elena",
        name="Elena Vance",
        sheet_paths=[f"cast/{turn_path.name}"],
        variant_sheets={"turnaround_views": [f"cast/{front_path.name}"]},
    )
    assert _cast_sheet_path(m_b, pdir) == f"cast/{front_path.name}"

    # Case C: QA-marked turnaround sheet skipped in favor of single-figure sheet
    m_c = CastMember(
        id="elena",
        name="Elena Vance",
        sheet_paths=[f"cast/{qa_marked_turn.name}", f"cast/{portrait_path.name}"],
        latest_sheet_qa=CastSheetQaReport(
            effective_layout="turnaround",
            sheet_path=f"cast/{qa_marked_turn.name}",
        ),
    )
    assert _cast_sheet_path(m_c, pdir) == f"cast/{portrait_path.name}"

    # Case D: only turnaround exists on disk -> falls back to turnaround
    m_d = CastMember(
        id="elena",
        name="Elena Vance",
        sheet_paths=[f"cast/{turn_path.name}"],
    )
    assert _cast_sheet_path(m_d, pdir) == f"cast/{turn_path.name}"


def test_wave1_multichar_guardrail_and_render_receipt_sse_telemetry(tmp_path: Path) -> None:
    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    adapter = _RecordingImageAdapter()
    app.state.engine_registry.register_image_adapter("comfyui", adapter)
    store = app.state.project_store
    render_svc = app.state.render_service

    proj = store.create_project(
        slug="receipt-demo",
        title="Receipt Demo",
        default_image_engine_id="test-comfy",
        telemetry_enabled=True,
    )
    pdir = store.project_dir("receipt-demo")
    elena_sheet = _make_studio_png(pdir / "cast" / "elena_sheet_ren_1.png")
    marcus_sheet = _make_studio_png(pdir / "cast" / "marcus_sheet_ren_1.png")

    proj.cast = {
        "elena": CastMember(
            id="elena",
            name="Elena Vance",
            canonical_hair_lock="chestnut bob",
            default_wardrobe="navy trenchcoat",
            sheet_paths=[f"cast/{elena_sheet.name}"],
        ),
        "marcus": CastMember(
            id="marcus",
            name="Marcus Vance",
            canonical_hair_lock="short slate hair",
            default_wardrobe="charcoal wool coat",
            sheet_paths=[f"cast/{marcus_sheet.name}"],
        ),
    }

    # Slot 1: unpinned with two resolved members (elena in chunks, marcus in balloon)
    # -> multi-char guardrail MUST NOT append "Also in frame" when character_profile_ids is empty
    # Slot 2: pinned 2 members where Marcus is omitted -> guardrail MUST append Marcus
    page = proj.pages[0]
    page.slots["s1"] = page.slots["s1"].model_copy(
        update={
            "character_profile_ids": [],
            "chunks": [
                "Elena standing by the train window",
                "navy trenchcoat",
                "watching the rain",
                "vintage station platform",
            ],
            "balloons": [Balloon(speaker="Marcus Vance", text="Train's early.")],
        }
    )
    page.slots["s2"] = page.slots["s2"].model_copy(
        update={
            "character_profile_ids": ["elena", "marcus"],
            "chunks": [
                "Elena holding a ticket",
                "navy trenchcoat",
                "determined glance",
                "vintage station platform",
            ],
        }
    )
    store.save_project(proj)

    res1 = render_svc.render_slot(
        "receipt-demo",
        "s1",
        RenderRequest(page_number=1, engine_id="test-comfy", ensure_cast_sheets=False),
    )
    assert "Also in frame sharing the scene" not in adapter.requests[-1].chunks[0]
    ren1 = res1["render"]
    assert ren1["resolved_cast_ids"] == ["elena", "marcus"]
    assert ren1["reference_images_used"] == [
        f"cast/{elena_sheet.name}",
        f"cast/{marcus_sheet.name}",
    ]
    assert ren1["used_reference_labels"] == ["Elena Vance", "Marcus Vance"]
    assert ren1["cast_wardrobe_override_mode"] == {"elena": "canonical", "marcus": "canonical"}
    assert "Elena" in ren1["compiled_prompt"]
    assert ren1["compiled_negative_prompt"]

    res2 = render_svc.render_slot(
        "receipt-demo",
        "s2",
        RenderRequest(page_number=1, engine_id="test-comfy", ensure_cast_sheets=False),
    )
    assert "Also in frame sharing the scene: Marcus Vance" in adapter.requests[-1].chunks[0]
    ren2 = res2["render"]
    assert ren2["resolved_cast_ids"] == ["elena", "marcus"]
    assert ren2["reference_images_used"] == [
        f"cast/{elena_sheet.name}",
        f"cast/{marcus_sheet.name}",
    ]
    assert ren2["used_reference_labels"] == ["Elena Vance", "Marcus Vance"]

    # Verify SSE render.completed payload carries receipt fields
    sse_events = app.state.sse_bus.channel("receipt-demo").buffered_events()
    completed_events = [ev for ev in sse_events if ev.event == "render.completed"]
    assert len(completed_events) >= 2
    sse_render = completed_events[-1].data["render"]
    assert sse_render["resolved_cast_ids"] == ["elena", "marcus"]
    assert sse_render["reference_images_used"] == [
        f"cast/{elena_sheet.name}",
        f"cast/{marcus_sheet.name}",
    ]
    assert sse_render["compiled_prompt"] == ren2["compiled_prompt"]

    # Verify telemetry JSONL records receipt fields
    telem_path = tmp_path / "projects" / "_logs" / "studio_events.jsonl"
    assert telem_path.is_file()
    telem_rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    comp_rows = [row for row in telem_rows if row.get("event") == "render.completed"]
    assert comp_rows
    assert comp_rows[-1]["resolved_cast_ids"] == ["elena", "marcus"]
    assert comp_rows[-1]["used_reference_count"] == 2
    assert comp_rows[-1]["reference_images_used"] == [
        f"cast/{elena_sheet.name}",
        f"cast/{marcus_sheet.name}",
    ]


def test_wave2_wardrobe_state_anchoring_inheritance_api_and_mcp(tmp_path: Path) -> None:
    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    adapter = _RecordingImageAdapter()
    app.state.engine_registry.register_image_adapter("comfyui", adapter)
    client = TestClient(app)

    # 1. Create project with style_preset + locked cast_sheet_engine_id / cast_sheet_model
    c_resp = client.post(
        "/api/projects",
        json={
            "slug": "wardrobe-states-demo",
            "title": "Wardrobe States Demo",
            "style_preset": "color_shonen",
            "default_image_engine_id": "test-comfy",
            "cast_sheet_engine_id": "test-comfy",
            "cast_sheet_model": "flux_3_klein_q8p.ckpt",
        },
    )
    assert c_resp.status_code == 201, c_resp.text
    proj_json = c_resp.json()["project"]
    assert proj_json["cast_sheet_engine_id"] == "test-comfy"
    assert proj_json["cast_sheet_model"] == "flux_3_klein_q8p.ckpt"
    assert proj_json["writing_pacing"] == "co_write"

    # 2. Upsert cast via MCP with wardrobe_states
    mcp: PanelPressMCPServer = build_mcp_server_for_app(app)

    async def _run_mcp_setup() -> tuple[dict[str, Any], dict[str, Any]]:
        up_res = await mcp.call_tool(
            "upsert_cast",
            {
                "slug": "wardrobe-states-demo",
                "profile_id": "elena",
                "name": "Elena Vance",
                "canonical_hair_lock": "chestnut bob, amber eyes",
                "default_wardrobe": "navy trenchcoat",
                "accessories": "brass compass",
                "wardrobe_states": {
                    "gala": {
                        "id": "gala",
                        "label": "Evening Gala",
                        "wardrobe": "emerald velvet evening gown",
                        "accessories": "silver crescent brooch",
                        "sheet_notes": "formal ballroom silhouette",
                        "sheet_paths": [],
                    }
                },
            },
        )
        assert up_res["isError"] is False
        up_payload = json.loads(up_res["content"][0]["text"])
        assert "gala" in up_payload["member"]["wardrobe_states"]

        # Render base portrait first via REST (inherits project cast_sheet_engine_id/model & style_preset)
        base_resp = client.post(
            "/api/projects/wardrobe-states-demo/cast/elena/sheet",
            json={"generate": True, "auto_qa": False},
        )
        assert base_resp.status_code == 200, base_resp.text
        base_body = base_resp.json()
        assert base_body["engine_id"] == "test-comfy"
        assert base_body["model"] == "flux_3_klein_q8p.ckpt"
        assert "vibrant modern anime-inspired graphic novel" in base_body["art_style"]
        assert base_body["cast_member"]["sheet_engine_id"] == "test-comfy"
        assert base_body["cast_member"]["sheet_model"] == "flux_3_klein_q8p.ckpt"

        # Now render state_id="gala" via MCP render_cast_sheet
        gala_res = await mcp.call_tool(
            "render_cast_sheet",
            {
                "slug": "wardrobe-states-demo",
                "profile_id": "elena",
                "state_id": "gala",
                "auto_qa": True,
                "use_vlm": False,
            },
        )
        assert gala_res["isError"] is False
        gala_payload = json.loads(gala_res["content"][0]["text"])
        return up_payload, gala_payload

    _, gala_body = asyncio.run(_run_mcp_setup())

    # Base portrait must be anchored as reference_images on gala render, without mutating base member
    assert len(adapter.requests) == 2
    gala_req = adapter.requests[1]
    assert len(gala_req.reference_images) == 1
    assert gala_req.reference_images[0].name.startswith("elena_sheet_")
    assert "emerald velvet evening gown" in gala_body["positive_prompt"]
    assert "silver crescent brooch" in gala_body["positive_prompt"]
    assert gala_body["sheet_path"].startswith("cast/elena_gala_")

    member_after_gala = gala_body["cast_member"]
    assert member_after_gala["default_wardrobe"] == "navy trenchcoat"
    assert member_after_gala["sheet_paths"][0].startswith("cast/elena_sheet_")
    assert member_after_gala["wardrobe_states"]["gala"]["sheet_paths"] == [gala_body["sheet_path"]]
    assert member_after_gala["wardrobe_states"]["gala"]["latest_sheet_qa"] is not None
    assert member_after_gala["latest_sheet_qa"] is None  # base QA untouched

    # 3. Unknown state_id returns 404 cleanly
    bad_state_resp = client.post(
        "/api/projects/wardrobe-states-demo/cast/elena/sheet",
        json={"generate": True, "state_id": "nonexistent"},
    )
    assert bad_state_resp.status_code == 404

    # 4. POST /sheet/qa with state_id audits gala look sheet and saves QA onto wardrobe_states["gala"]
    qa_resp = client.post(
        "/api/projects/wardrobe-states-demo/cast/elena/sheet/qa",
        json={"state_id": "gala", "use_vlm": False},
    )
    assert qa_resp.status_code == 200, qa_resp.text
    qa_body = qa_resp.json()
    assert qa_body["sheet_path"] == gala_body["sheet_path"]
    assert qa_body["cast_member"]["wardrobe_states"]["gala"]["latest_sheet_qa"]["sheet_path"] == gala_body["sheet_path"]
    assert qa_body["cast_member"]["latest_sheet_qa"] is None

    # 5. Bind character_states={"elena": "gala"} via MCP update_page_slots and verify ref + canonical_wardrobes
    async def _bind_state() -> dict[str, Any]:
        upd = await mcp.call_tool(
            "update_page_slots",
            {
                "slug": "wardrobe-states-demo",
                "page_number": 1,
                "slots": {
                    "s1": {
                        "character_profile_ids": ["elena"],
                        "character_states": {"elena": "gala"},
                        "chunks": [
                            "Elena entering the grand staircase",
                            "emerald velvet evening gown",
                            "poised smile",
                            "chandeliers",
                        ],
                    }
                },
            },
        )
        assert upd["isError"] is False
        return json.loads(upd["content"][0]["text"])

    upd_payload = asyncio.run(_bind_state())
    assert upd_payload["slots"]["s1"]["character_states"] == {"elena": "gala"}

    store = app.state.project_store
    proj_loaded = store.get_project("wardrobe-states-demo")
    pdir = store.project_dir("wardrobe-states-demo")
    slot_s1 = proj_loaded.pages[0].slots["s1"]
    refs, labels = resolve_slot_reference_images(slot_s1, proj_loaded, pdir)
    assert [p.relative_to(pdir).as_posix() for p in refs] == [gala_body["sheet_path"]]
    assert labels == ["Elena Vance"]
    assert find_missing_cast_sheets_for_slot(slot_s1, proj_loaded, pdir) == []

    # Render slot s1 and confirm receipt records state:gala and gala sheet path
    render_res = app.state.render_service.render_slot(
        "wardrobe-states-demo",
        "s1",
        RenderRequest(page_number=1, engine_id="test-comfy", ensure_cast_sheets=False),
    )
    assert render_res["render"]["reference_images_used"] == [gala_body["sheet_path"]]
    assert render_res["render"]["cast_wardrobe_override_mode"] == {"elena": "state:gala"}
    assert "emerald velvet evening gown" in adapter.requests[-1].canonical_wardrobes[0]

    # 6. DELETE .../sheet?state_id=gala clears only state sheet, keeping base portrait intact
    del_resp = client.delete(
        "/api/projects/wardrobe-states-demo/cast/elena/sheet",
        params={"state_id": "gala"},
    )
    assert del_resp.status_code == 200, del_resp.text
    del_member = del_resp.json()["cast_member"]
    assert del_member["wardrobe_states"]["gala"]["sheet_paths"] == []
    assert del_member["wardrobe_states"]["gala"]["latest_sheet_qa"] is None
    assert len(del_member["sheet_paths"]) == 1

    # 7. Pin existing image_path onto state_id with generate=false
    pin_resp = client.post(
        "/api/projects/wardrobe-states-demo/cast/elena/sheet",
        json={"generate": False, "state_id": "gala", "image_path": gala_body["sheet_path"]},
    )
    assert pin_resp.status_code == 200, pin_resp.text
    assert pin_resp.json()["cast_member"]["wardrobe_states"]["gala"]["sheet_paths"] == [gala_body["sheet_path"]]


def test_cast_sheet_output_path_containment_rejects_traversal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    adapter = _RecordingImageAdapter()
    app.state.engine_registry.register_image_adapter("comfyui", adapter)
    store = app.state.project_store
    render_svc = app.state.render_service

    proj = store.create_project(
        slug="cast-escape-check",
        title="Cast Escape Check",
        default_image_engine_id="test-comfy",
    )
    bad_state_id = "../../escape"
    crafted_state = CastWardrobeState.model_construct(
        id=bad_state_id,
        label="Bad Traversal State",
        wardrobe="navy coat",
        accessories="",
        sheet_notes="",
        sheet_paths=[],
        latest_sheet_qa=None,
    )
    proj.cast = {
        "elena": CastMember.model_construct(
            id="elena",
            name="Elena Vance",
            canonical_hair_lock="",
            palette_locks=[],
            negative_hair_bans=[],
            default_wardrobe="",
            accessories="",
            voice_description="",
            voice_ref_audio_path=None,
            voice_ref_text="",
            lora_name=None,
            lora_strength=0.75,
            art_style="",
            sheet_layout="auto",
            sheet_pose="relaxed_standing",
            sheet_notes="",
            sheet_engine_id=None,
            sheet_model=None,
            sheet_generation_count=0,
            sheet_paths=[],
            variant_sheets={},
            wardrobe_states={bad_state_id: crafted_state},
            latest_sheet_qa=None,
        )
    }
    monkeypatch.setattr(store, "get_project", lambda _slug: proj)

    with pytest.raises(PermissionError, match="escapes project cast directory"):
        render_svc.render_cast_sheet(
            "cast-escape-check",
            "elena",
            state_id=bad_state_id,
            engine_id="test-comfy",
            auto_qa=False,
        )
    assert adapter.requests == []


def test_refresh_existing_page_composite_forwards_cast_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import panelpress.compositor.koma as koma_mod

    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    store = app.state.project_store
    render_svc = app.state.render_service

    proj = store.create_project(slug="koma-cast-names", title="Koma Cast Names")
    pdir = store.project_dir("koma-cast-names")
    panel_img = _make_studio_png(pdir / "panels" / "p1_s1_ren_seed.png")
    proj.cast = {
        "elena": CastMember(id="elena", name="Elena Vance"),
        "marcus": CastMember(id="marcus", name="Marcus Vance"),
    }
    proj.pages[0].composite_path = "pages/page_001.png"
    proj.pages[0].slots["s1"] = proj.pages[0].slots["s1"].model_copy(
        update={
            "character_profile_ids": ["elena", "marcus"],
            "chunks": ["Elena and Marcus talking", "", "", ""],
        }
    )
    store.save_project(proj)
    assert panel_img.is_file()

    captured_calls: list[dict[str, Any]] = []

    def _spy_render_koma_page(page_spec: Any, output_path: Any, **kwargs: Any) -> str:
        captured_calls.append({"page": page_spec, "output_path": str(output_path), **kwargs})
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        _make_studio_png(out, size=(512, 512))
        return str(out)

    monkeypatch.setattr(koma_mod, "render_koma_page", _spy_render_koma_page)

    render_svc._refresh_existing_page_composite("koma-cast-names", 1)
    assert len(captured_calls) == 1
    assert captured_calls[0]["cast_names"] == {
        "elena": "Elena Vance",
        "marcus": "Marcus Vance",
    }


def test_drawthings_compile_prompts_no_stopword_hair_lock_leak() -> None:
    """compile_drawthings_prompt must not inject 'The ...' cast hair lock into prop or pinned slots."""
    from panelpress.adapters.drawthings_client import compile_drawthings_prompt

    cast = {
        "elena_vance": CastMember(
            id="elena_vance",
            name="Elena Vance",
            canonical_hair_lock="dark chestnut wavy bob",
            default_wardrobe="charcoal trench coat",
        ),
        "the_clockmaker": CastMember(
            id="the_clockmaker",
            name="The Clockmaker",
            canonical_hair_lock="silver swept-back hair",
            default_wardrobe="obsidian tailored overcoat",
        ),
    }

    # Unpinned prop-only slot whose prompt starts with "The" must NOT pull in The Clockmaker
    pos_prop, _ = compile_drawthings_prompt(
        positive="The antique brass chronometer watch on dark velvet, close view of the stolen watch, no face visible",
        negative="",
        panel_type="character",
        model_name="flux_3_klein_q8p.ckpt",
        cast=cast,
        character_profile_ids=[],
        has_references=False,
    )
    assert "silver swept-back hair" not in pos_prop.lower()

    # Explicitly pinned slot must NOT merge The Clockmaker even when "the" appears in prompt
    pos_pinned, _ = compile_drawthings_prompt(
        positive="Elena Vance standing in the alley watching the rain",
        negative="",
        panel_type="character",
        model_name="flux_3_klein_q8p.ckpt",
        cast=cast,
        character_profile_ids=["elena_vance"],
        has_references=True,
    )
    assert "silver swept-back hair" not in pos_pinned.lower()
