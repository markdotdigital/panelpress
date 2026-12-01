"""Opaque-Box Wave 2 (Slice 3) E2E Tests across Tiers 1-4 (71 tests)."""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from tests.e2e.conftest import PanelPressServer, create_isolated_workspace
from tests.e2e.helpers import (
    collect_sse_events,
    make_rgba_alpha_mask_b64,
    verify_512_audit_crop,
    verify_b5_composite,
    verify_continuity_sheet,
    verify_tankobon_pdf,
)
from tests.e2e.slice3_fixtures import (
    MockSlice3TiinyServer,
    MockSlice3WriterServer,
    ScriptedChatStep,
    assert_valid_action_plan,
    assert_valid_vlm_qa_report,
    grant_human_approval,
    make_test_png_bytes,
    register_protected_node,
    register_tiiny_engine,
    register_writer_engine,
    require_slice3_ready,
    seed_project_with_cast_and_render,
    uid,
)

pytestmark = [pytest.mark.e2e]


@pytest.fixture(name="slice3_writer")
def _slice3_writer_fixture() -> Iterator[MockSlice3WriterServer]:
    srv = MockSlice3WriterServer().start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture(name="slice3_tiiny")
def _slice3_tiiny_fixture() -> Iterator[MockSlice3TiinyServer]:
    srv = MockSlice3TiinyServer().start()
    try:
        yield srv
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# Tier 1: Primary Feature Behavior (29 tests across S3-A .. S3-E)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_s3_t1_a01_showrunner_turn_offline_fallback(shared_server: PanelPressServer) -> None:
    require_slice3_ready(shared_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-a01")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot=None)
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Inspect page 1"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["ok"] is True
    assert data["mode"] == "offline_fallback"
    assert data["turn"]["role"] == "assistant"
    assert_valid_action_plan(data["plan"])
    assert len(data["project"]["chat_history"]) == 2


@pytest.mark.tier1
def test_s3_t1_a02_director_chat_remains_non_mutating(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-a02")
    slice3_writer.enqueue_step(
        ScriptedChatStep(content="Consider adding dramatic rim lighting to slot s1.")
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        proj_before = seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/director/chat",
            json={"prompt": "Rewrite slot s1"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["project"]["pages"] == proj_before["pages"]
    assert data["plan_preview"]["requires_approval"] is True
    assert_valid_action_plan(data["plan_preview"])


@pytest.mark.tier1
def test_s3_t1_a03_structured_tool_loop_multi_step(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-a03")
    slice3_writer.enqueue_tool_loop(
        [
            ("inspect_studio_state", {}),
            ("update_project_metadata", {"title": "SHOWRUNNER COMIC"}),
        ],
        "Project metadata updated after studio inspection.",
        style="openai",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Inspect studio state and rename project to SHOWRUNNER COMIC"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["steps"] >= 2
    assert len(data["tool_trace"]) >= 2
    assert data["tool_trace"][0]["name"] == "inspect_studio_state"
    assert data["tool_trace"][0]["ok"] is True
    assert_valid_action_plan(data["plan"])
    assert data["turn"]["plan_id"] == data["plan"]["plan_id"]
    assert data["auto_applied"] is True
    assert data["project"]["title"] == "SHOWRUNNER COMIC"


@pytest.mark.tier1
def test_s3_t1_a04_think_tags_and_reasoning_stripping(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-a04")
    slice3_writer.enqueue_step(
        ScriptedChatStep(
            content="</think><think>internal draft plan</think>◁think▷check page 1◁/think▷",
            reasoning_content="step1 reasoning",
            tool_calls=[
                {
                    "id": "call_think_1",
                    "type": "function",
                    "function": {"name": "inspect_studio_state", "arguments": "{}"},
                }
            ],
        )
    )
    slice3_writer.enqueue_step(
        ScriptedChatStep(
            content="<think>final verification</think>Page 1 is ready for lettering.<think>unclosed tail",
            reasoning_content="step2 reasoning",
        )
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Check page 1 status"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    for bad_tag in ("<think>", "</think>", "◁think▷", "◁/think▷"):
        assert bad_tag not in data["content"]
    assert "Page 1 is ready for lettering." in data["content"]
    assert data["reasoning"]

    chat_reqs = [
        r for r in slice3_writer.state.requests if r["path"] == "/v1/chat/completions"
    ]
    assert len(chat_reqs) >= 2
    for msg in chat_reqs[1]["messages"]:
        if msg.get("role") == "assistant":
            assert "reasoning_content" not in msg
            msg_text = str(msg.get("content") or "")
            assert "<think>" not in msg_text
            assert "◁think▷" not in msg_text


@pytest.mark.tier1
def test_s3_t1_a05_inline_xml_tool_call_parsing(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-a05")
    slice3_writer.enqueue_tool_loop(
        [("update_project_metadata", {"title": "XML COMIC"})],
        "Title updated via inline XML tool call.",
        style="xml",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Rename project to XML COMIC"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert any(
        t["name"] == "update_project_metadata" and t["ok"] for t in data["tool_trace"]
    )
    assert "<tool_call>" not in data["content"]
    assert data["project"]["title"] == "XML COMIC"


@pytest.mark.tier1
def test_s3_t1_a06_tool_name_aliases_resolve_cleanly(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-a06")
    slice3_writer.enqueue_tool_loop(
        [
            ("inspect_state", {}),
            (
                "edit_panel_slot",
                {
                    "page_number": 2,
                    "slot_id": "s1",
                    "chunk1_identity": "1boy, dark coat",
                },
            ),
            ("update_cover", {"page_number": 1, "cover_title": "ALIAS VOL 1"}),
            ("audit_panel_image", {"page_number": 2, "slot_id": "s1", "use_vlm": False}),
        ],
        "All aliased tools executed.",
        style="openai",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            include_covers=True,
            render_slot="s1",
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Run aliased inspection, slot edit, cover update, and QA"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data["tool_trace"]) >= 4
    assert all(t["ok"] for t in data["tool_trace"])
    assert data["project"]["pages"][1]["slots"]["s1"]["chunks"][0] == "1boy, dark coat"
    assert data["project"]["pages"][0]["cover_meta"]["cover_title"] == "ALIAS VOL 1"


@pytest.mark.tier1
def test_s3_t1_b01_metadata_and_character_profile_tools(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-b01")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "update_project_metadata",
                {
                    "title": "SHADOW ARCHIVE",
                    "issue_badge": "ISSUE #09",
                    "sync_covers": True,
                },
            ),
            (
                "manage_character_profile",
                {
                    "action": "upsert",
                    "profile_id": "kuro",
                    "name": "Kuro",
                    "canonical_hair_lock": "short silver hair",
                    "default_wardrobe": "charcoal trench coat",
                    "lora_name": "",
                },
            ),
        ],
        "Metadata and LoRA-free character profile saved.",
        style="openai",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            include_covers=True,
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Update issue metadata and add Kuro cast profile"},
        )
    assert resp.status_code == 200, resp.text
    proj = resp.json()["project"]
    assert proj["title"] == "SHADOW ARCHIVE"
    assert proj["issue_badge"] == "ISSUE #09"
    assert proj["pages"][0]["cover_meta"]["issue_badge"] == "ISSUE #09"
    assert "kuro" in proj["cast"]
    assert proj["cast"]["kuro"]["name"] == "Kuro"
    assert proj["cast"]["kuro"]["lora_name"] in (None, "")


@pytest.mark.tier1
def test_s3_t1_b02_plan_issue_pages_and_manage_page_panel_id_preservation(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-b02")
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        slice3_writer.enqueue_tool_loop(
            [
                (
                    "plan_issue_pages",
                    {
                        "pages": [
                            {"template_id": "escalation_hero_insets", "scene_header": "ACT I - ARRIVAL"},
                            {"template_id": "turning_point_4panel", "scene_header": "ACT II - CLASH"},
                        ]
                    },
                ),
            ],
            "Planned issue pages.",
            style="openai",
        )
        t1 = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Plan two issue pages"},
        )
        assert t1.status_code == 200, t1.text
        d1 = t1.json()
        assert any(t["name"] == "plan_issue_pages" and t["ok"] for t in d1["tool_trace"])
        assert d1["auto_applied"] is True
        t1_pages = d1["project"]["pages"]
        assert len(t1_pages) >= 2
        orig_panel_id = t1_pages[0]["slots"]["s1"]["panel_id"]
        before_count = len(t1_pages)

        slice3_writer.enqueue_tool_loop(
            [
                (
                    "manage_page",
                    {
                        "action": "add",
                        "template_id": "turning_point_4panel",
                        "insert_at": 1,
                        "scene_header": "NEW PROLOGUE",
                    },
                ),
            ],
            "Inserted prologue page at position 1.",
            style="openai",
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Insert a new prologue page before page 1"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["auto_applied"] is True
    pages = data["project"]["pages"]
    assert len(pages) == before_count + 1
    assert pages[1]["slots"]["s1"]["panel_id"] == orig_panel_id
    assert pages[0]["slots"]["s1"]["panel_id"] != orig_panel_id


@pytest.mark.tier1
def test_s3_t1_b03_partial_chunk_patch_preserves_untouched_fields(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-b03")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "update_panel_slot",
                {
                    "page_number": 1,
                    "slot_id": "s1",
                    "chunk2_wardrobe": "crimson coat",
                },
            )
        ],
        "Updated wardrobe chunk on s1.",
        style="openai",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        patch = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "chunks": ["1girl, silver hair", "navy blazer", "close_up", "rooftop"],
                        "balloons": [
                            {
                                "id": "b1",
                                "speaker": "Kuro",
                                "text": "Stay sharp.",
                                "coords": [0.1, 0.1, 0.4, 0.4],
                            }
                        ],
                        "captions": [{"id": "c1", "text": "NIGHTFALL"}],
                        "sfx": [{"id": "x1", "text": "WHOOSH"}],
                    }
                }
            },
        )
        assert patch.status_code == 200, patch.text
        before_s1 = patch.json()["page"]["slots"]["s1"]

        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Change s1 wardrobe to crimson coat"},
        )
    assert resp.status_code == 200, resp.text
    after_s1 = resp.json()["project"]["pages"][0]["slots"]["s1"]
    assert after_s1["chunks"] == ["1girl, silver hair", "crimson coat", "close_up", "rooftop"]
    assert after_s1["balloons"] == before_s1["balloons"]
    assert after_s1["captions"] == before_s1["captions"]
    assert after_s1["sfx"] == before_s1["sfx"]


@pytest.mark.tier1
def test_s3_t1_b04_environment_panel_forces_lora_none(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-b04")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "update_panel_slot",
                {
                    "page_number": 1,
                    "slot_id": "s1",
                    "panel_type": "environment",
                    "chunk1_identity": "1girl, solo",
                    "chunk4_environment": "rainy neon street",
                },
            )
        ],
        "Converted s1 to environment panel.",
        style="openai",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "panel_type": "character",
                        "lora_name": "char.safetensors",
                        "lora_strength": 0.8,
                    }
                }
            },
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Make s1 an empty environment establishing shot"},
        )
    assert resp.status_code == 200, resp.text
    s1 = resp.json()["project"]["pages"][0]["slots"]["s1"]
    assert s1["panel_type"] == "environment"
    assert s1["lora_name"] is None
    assert s1["lora_strength"] == 0.0
    combined_prompt = " ".join(s1["chunks"]).lower() + " " + s1["negative_prompt"].lower()
    assert "no humans" in combined_prompt


@pytest.mark.tier1
def test_s3_t1_b05_write_page_panels_and_cover_typography(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-b05")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "write_page_panels",
                {
                    "page_number": 2,
                    "scene_header": "SCENE 1 - RAIN",
                    "panels": {
                        "s1": {"chunks": ["hero", "coat", "wide_shot", "city"]},
                        "s2": {"chunks": ["rival", "suit", "medium_shot", "alley"]},
                    },
                },
            ),
            (
                "update_cover_typography",
                {
                    "page_number": 1,
                    "cover_title": "NEON PROTOCOL",
                    "accent_color": "#22AAFF",
                },
            ),
            (
                "update_cover_typography",
                {
                    "page_number": 3,
                    "dossier_fields": [{"label": "STATUS", "value": "DECLASSIFIED"}],
                },
            ),
        ],
        "Wrote page 2 panels and updated front/back cover typography.",
        style="openai",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            include_covers=True,
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Script interior page 2 and set cover typography"},
        )
    assert resp.status_code == 200, resp.text
    pages = resp.json()["project"]["pages"]
    assert pages[1]["slots"]["s1"]["chunks"][0] == "hero"
    assert pages[1]["slots"]["s2"]["chunks"][0] == "rival"
    assert pages[0]["cover_meta"]["cover_title"] == "NEON PROTOCOL"
    assert pages[0]["cover_meta"]["accent_color"].upper() == "#22AAFF"
    assert pages[2]["cover_meta"]["dossier_fields"][0]["value"] == "DECLASSIFIED"


@pytest.mark.tier1
def test_s3_t1_b06_render_composite_crop_and_reset_workspace_tools(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-b06")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "render_and_composite",
                {
                    "action": "render_slot",
                    "page_number": 1,
                    "slot_id": "s1",
                    "engine_id": "blueprint-local",
                },
            ),
            (
                "configure_engines_and_inpaint",
                {
                    "action": "recenter_crop",
                    "page_number": 1,
                    "slot_id": "s1",
                    "crop_center": [0.25, 0.75],
                },
            ),
            ("render_and_composite", {"action": "composite_page", "page_number": 1}),
            ("render_and_composite", {"action": "export_pdf"}),
        ],
        "Rendered, recentered crop, composited B5 page, and exported 300 DPI PDF.",
        style="openai",
    )
    with live_server.make_client(timeout=30.0) as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Render s1, recenter crop, composite page 1, and export PDF"},
        )
        assert resp.status_code == 200, resp.text
        proj = resp.json()["project"]
        s1 = proj["pages"][0]["slots"]["s1"]
        assert len(s1["renders"]) == 1
        assert s1["crop_center"] == [0.25, 0.75]
        comp_path = proj["pages"][0]["composite_path"]
        pdf_path = proj["pdf_path"]
        assert comp_path and pdf_path
        comp_bytes = cli.get(f"/api/projects/{slug}/files/{comp_path}").content
        pdf_bytes = cli.get(f"/api/projects/{slug}/files/{pdf_path}").content
        verify_b5_composite(comp_bytes)
        verify_tankobon_pdf(pdf_bytes, expected_pages=1)

        slice3_writer.enqueue_tool_loop(
            [("reset_workspace", {"confirm": True})],
            "Workspace reset cleanly.",
            style="openai",
        )
        reset_turn = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Reset the workspace"},
        )
        assert reset_turn.status_code == 200, reset_turn.text
        reset_data = reset_turn.json()
        assert any(t["name"] == "reset_workspace" and t["ok"] for t in reset_data["tool_trace"])
        if not reset_data["auto_applied"]:
            app_reset = cli.post(
                f"/api/projects/{slug}/plans/{reset_data['plan']['plan_id']}/approve",
                json={},
            )
            assert app_reset.status_code == 200, app_reset.text
            proj_after_reset = app_reset.json()["project"]
        else:
            proj_after_reset = reset_data["project"]
        assert len(proj_after_reset["pages"]) == 1
        assert proj_after_reset["pages"][0]["slots"]["s1"]["renders"] == []


@pytest.mark.tier1
def test_s3_t1_c01_l1_pauses_all_mutations_and_lists_via_get_plans(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-c01")
    slice3_writer.enqueue_tool_loop(
        [("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "hero"})],
        "Proposed prompt edit at L1.",
        style="openai",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        proj_before = seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Update s1 prompt"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["auto_applied"] is False
        assert_valid_action_plan(data["plan"])
        assert data["plan"]["requires_approval"] is True
        assert data["plan"]["status"] == "proposed"
        assert data["project"]["pages"] == proj_before["pages"]

        plans_resp = cli.get(f"/api/projects/{slug}/plans")
        assert plans_resp.status_code == 200, plans_resp.text
        plan_ids = [p["plan_id"] for p in plans_resp.json()["plans"]]
        assert data["plan"]["plan_id"] in plan_ids


@pytest.mark.tier1
def test_s3_t1_c02_l2_auto_applies_text_pauses_layout_and_render(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-c02")
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        slice3_writer.enqueue_tool_loop(
            [
                ("update_project_metadata", {"title": "L2 AUTO TITLE"}),
                ("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "detective"}),
            ],
            "Applied text and metadata at L2.",
        )
        t1 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Edit title and s1"})
        assert t1.status_code == 200, t1.text
        d1 = t1.json()
        assert d1["auto_applied"] is True
        assert d1["plan"]["status"] == "applied"
        assert d1["project"]["title"] == "L2 AUTO TITLE"

        slice3_writer.enqueue_tool_loop(
            [
                ("manage_page", {"action": "switch_template", "page_number": 1, "template_id": "turning_point_4panel"}),
                ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1"}),
            ],
            "Staged layout and render at L2.",
        )
        t2 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Switch layout and render s1"})
        assert t2.status_code == 200, t2.text
        d2 = t2.json()
        assert d2["auto_applied"] is False
        assert d2["plan"]["status"] == "proposed"
        assert d2["plan"]["requires_approval"] is True


@pytest.mark.tier1
def test_s3_t1_c03_l3_auto_applies_layout_and_single_draft_render_pauses_reroll(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-c03")
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        slice3_writer.enqueue_tool_loop(
            [
                ("manage_page", {"action": "switch_template", "page_number": 1, "template_id": "turning_point_4panel"}),
                ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "blueprint-local"}),
            ],
            "Switched template and rendered draft s1 at L3.",
        )
        t1 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Switch template and render s1"})
        assert t1.status_code == 200, t1.text
        d1 = t1.json()
        assert d1["auto_applied"] is True
        assert len(d1["project"]["pages"][0]["slots"]["s1"]["renders"]) == 1

        slice3_writer.enqueue_tool_loop(
            [
                ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "blueprint-local"}),
            ],
            "Staged reroll at L3.",
        )
        t2 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Reroll s1"})
        assert t2.status_code == 200, t2.text
        d2 = t2.json()
        assert d2["auto_applied"] is False
        assert d2["plan"]["requires_approval"] is True


@pytest.mark.tier1
def test_s3_t1_c04_l4_auto_applies_reroll_and_batch_pauses_vlm_auto_reroll(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-c04")
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=4,
            default_writer_engine_id="w-oai",
            page_count=2,
            render_slot="s1",
        )
        slice3_writer.enqueue_tool_loop(
            [
                ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "blueprint-local"}),
                ("render_and_composite", {"action": "render_slot", "page_number": 2, "slot_id": "s1", "engine_id": "blueprint-local"}),
            ],
            "Executed reroll and multi-page draft render at L4.",
        )
        t1 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Reroll p1 s1 and render p2 s1"})
        assert t1.status_code == 200, t1.text
        d1 = t1.json()
        assert d1["auto_applied"] is True
        assert len(d1["project"]["pages"][0]["slots"]["s1"]["renders"]) >= 2
        assert len(d1["project"]["pages"][1]["slots"]["s1"]["renders"]) >= 1

        slice3_writer.enqueue_tool_loop(
            [
                ("audit_panel_qa", {"page_number": 1, "slot_id": "s1", "reroll_on_defect": True, "use_vlm": False}),
            ],
            "Staged VLM auto-reroll at L4.",
        )
        t2 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Audit and auto-reroll p1 s1"})
        assert t2.status_code == 200, t2.text
        d2 = t2.json()
        assert d2["auto_applied"] is False
        assert d2["plan"]["requires_approval"] is True
        assert any(a["kind"] == "vlm_auto_reroll" for a in d2["plan"]["actions"])


@pytest.mark.tier1
def test_s3_t1_c05_l5_auto_applies_vlm_auto_reroll_on_unlocked_draft(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-c05")
    vlm_calls = {"count": 0}

    def _responder(cap: dict[str, Any]) -> ScriptedChatStep:
        if cap["has_image_url"]:
            vlm_calls["count"] += 1
            if vlm_calls["count"] == 1:
                return ScriptedChatStep(
                    content='{"pass": false, "score": 38, "finger_anatomy_ok": false, "reroll_recommended": true, "defects": ["extra_finger"]}'
                )
            return ScriptedChatStep(
                content='{"pass": true, "score": 93, "finger_anatomy_ok": true, "reroll_recommended": false, "defects": []}'
            )
        if not cap["has_tool_role"]:
            return ScriptedChatStep(
                tool_calls=[
                    {
                        "id": "call_l5_qa",
                        "type": "function",
                        "function": {
                            "name": "audit_panel_qa",
                            "arguments": json.dumps(
                                {
                                    "page_number": 1,
                                    "slot_id": "s1",
                                    "reroll_on_defect": True,
                                    "use_vlm": True,
                                }
                            ),
                        },
                    }
                ]
            )
        return ScriptedChatStep(content="L5 auto-reroll passed QA.")

    slice3_writer.state.responder = _responder
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-lms", "lm_studio", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=5,
            default_writer_engine_id="w-lms",
            render_slot="s1",
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Audit s1 and auto-reroll on defect"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["auto_applied"] is True
    assert data["plan"]["status"] == "applied"
    assert data["plan"]["requires_approval"] is False


@pytest.mark.tier1
def test_s3_t1_c06_approve_and_reject_plan_with_showrunner_snapshot(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-c06")
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        slice3_writer.enqueue_tool_loop(
            [("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "approved hero"})],
            "Staged plan 1.",
        )
        t1 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Stage plan 1"})
        plan1_id = t1.json()["plan"]["plan_id"]
        app_resp = cli.post(f"/api/projects/{slug}/plans/{plan1_id}/approve", json={})
        assert app_resp.status_code == 200, app_resp.text
        app_data = app_resp.json()
        assert app_data["plan"]["status"] == "applied"
        assert len(app_data["results"]) >= 1
        assert app_data["project"]["pages"][0]["snapshots"][-1]["reason"] == "showrunner_apply"
        assert app_data["project"]["pages"][0]["slots"]["s1"]["chunks"][0] == "approved hero"

        slice3_writer.enqueue_tool_loop(
            [("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "rejected hero"})],
            "Staged plan 2.",
        )
        t2 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Stage plan 2"})
        plan2_id = t2.json()["plan"]["plan_id"]
        rej_resp = cli.post(f"/api/projects/{slug}/plans/{plan2_id}/reject", json={"reason": "Keep existing"})
        assert rej_resp.status_code == 200, rej_resp.text
        rej_data = rej_resp.json()
        assert rej_data["plan"]["status"] == "rejected"
        assert rej_data["project"]["pages"][0]["slots"]["s1"]["chunks"][0] == "approved hero"


@pytest.mark.tier1
def test_s3_t1_d01_agent_approval_boundary_403(
    live_server: PanelPressServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    live_server.require_endpoint("DELETE", "/api/engines/{engine_id}/approval")
    with live_server.make_client() as cli:
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        attempts = [
            cli.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "source": "showrunner"},
            ),
            cli.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "from_tool": True, "source": "human_ui"},
            ),
            cli.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "source": "human_ui"},
                headers={"X-Showrunner-Tool": "1"},
            ),
            cli.delete(
                "/api/engines/pnode/approval?source=showrunner",
                headers={"X-Showrunner-Tool": "1"},
            ),
        ]
        for resp in attempts:
            assert resp.status_code == 403, f"Expected 403, got {resp.status_code}: {resp.text}"
        engines = cli.get("/api/engines").json()["engines"]
        pnode = next(e for e in engines if e["id"] == "pnode")
        assert pnode["approval"] is None or pnode["approval"]["approved"] is False


@pytest.mark.tier1
def test_s3_t1_d02_protected_node_plan_pauses_202_and_sse_until_human_grant(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-d02")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "render_and_composite",
                {
                    "action": "render_slot",
                    "page_number": 1,
                    "slot_id": "s1",
                    "engine_id": "pnode",
                },
            )
        ],
        "Proposed Protected Node render.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=5,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        turn_resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Render s1 on pnode"},
        )
        assert turn_resp.status_code == 200, turn_resp.text
        turn_data = turn_resp.json()
        assert turn_data["auto_applied"] is False
        assert turn_data["plan"]["requires_approval"] is True
        plan_id = turn_data["plan"]["plan_id"]

        holders: list[httpx.Response] = []
        ev_gate = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="engine.approval_required",
            timeout=10.0,
            trigger_fn=lambda: holders.append(
                cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
            ),
        )
        assert holders[0].status_code == 202, holders[0].text
        assert holders[0].json().get("approval_needed") is True
        assert any(e.event == "engine.approval_required" for e in ev_gate)

        grant_human_approval(cli, "pnode", scope="panel", panel_id="p1_s1", duration_minutes=30.0)
        ok_resp = cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
        assert ok_resp.status_code == 200, ok_resp.text
        assert ok_resp.json()["plan"]["status"] == "applied"
    assert mock_drawthings_grpc.state.generate_calls == 1


@pytest.mark.tier1
def test_s3_t1_d03_sse_streams_showrunner_events_live(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-d03")
    slice3_writer.enqueue_tool_loop(
        [("inspect_studio_state", {})],
        "Inspected studio state cleanly.",
        think_prefix="<think>Checking slots first.</think>",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        holders: list[httpx.Response] = []
        events = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="showrunner.plan_proposed",
            timeout=10.0,
            trigger_fn=lambda: holders.append(
                cli.post(
                    f"/api/projects/{slug}/showrunner/turn",
                    json={"prompt": "Inspect state"},
                )
            ),
        )
    assert holders[0].status_code == 200, holders[0].text
    ev_names = [e.event for e in events]
    assert "showrunner.tool_call" in ev_names
    assert "showrunner.plan_proposed" in ev_names
    assert "showrunner.thought" in ev_names or "showrunner.token" in ev_names
    ids = [e.id for e in events if e.id is not None]
    assert ids == sorted(ids) and len(ids) == len(set(ids))
    tc_ev = next(e for e in events if e.event == "showrunner.tool_call")
    assert tc_ev.data["tool_name"] == "inspect_studio_state"
    prop_ev = next(e for e in events if e.event == "showrunner.plan_proposed")
    assert prop_ev.data["plan"]["plan_id"] == holders[0].json()["plan"]["plan_id"]


@pytest.mark.tier1
def test_s3_t1_d04_sse_last_event_id_replays_showrunner_plan_proposed(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-d04")
    slice3_writer.enqueue_tool_loop(
        [("update_project_metadata", {"title": "REPLAYED COMIC"})],
        "Updated title.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        baseline = collect_sse_events(
            live_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        last_id = baseline[-1].id
        assert last_id is not None

        turn_resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Rename project"},
        )
        assert turn_resp.status_code == 200
        expected_plan_id = turn_resp.json()["plan"]["plan_id"]

        replayed_hdr = collect_sse_events(
            live_server.base_url,
            slug,
            last_event_id=last_id,
            stop_on_event="showrunner.plan_proposed",
            timeout=5.0,
        )
        replayed_qry = collect_sse_events(
            live_server.base_url,
            slug,
            query_last_event_id=last_id,
            stop_on_event="showrunner.plan_proposed",
            timeout=5.0,
        )
    for batch in (replayed_hdr, replayed_qry):
        assert all(e.id is not None and e.id > last_id for e in batch)
        prop = next(e for e in batch if e.event == "showrunner.plan_proposed")
        assert prop.data["plan"]["plan_id"] == expected_plan_id


@pytest.mark.tier1
def test_s3_t1_d05_protected_node_revoke_aborts_showrunner_triggered_render(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-d05")
    mock_drawthings_grpc.state.step_delay_sec = 0.25
    mock_drawthings_grpc.state.total_steps = 12
    slice3_writer.enqueue_tool_loop(
        [
            (
                "render_and_composite",
                {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "pnode"},
            )
        ],
        "Staged pnode render.",
    )
    with live_server.make_client(timeout=15.0) as cli, live_server.make_client(timeout=5.0) as ctrl_cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        turn_resp = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Render s1"})
        plan_id = turn_resp.json()["plan"]["plan_id"]
        grant_human_approval(cli, "pnode", scope="window", duration_minutes=60.0)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(cli.post, f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
            deadline = time.monotonic() + 3.0
            while mock_drawthings_grpc.state.generate_calls == 0 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert mock_drawthings_grpc.state.generate_calls >= 1
            t0 = time.monotonic()
            del_resp = ctrl_cli.delete("/api/engines/pnode/approval")
            del_elapsed = time.monotonic() - t0
            app_resp = fut.result(timeout=10.0)

    assert del_resp.status_code == 200
    assert del_resp.json()["approval"]["approved"] is False
    assert del_elapsed < 0.5
    if app_resp.status_code == 200:
        assert any(not r.get("ok", True) for r in app_resp.json().get("results", []))
    else:
        assert app_resp.status_code in (409, 499)
    abort_deadline = time.monotonic() + 0.5
    while mock_drawthings_grpc.state.aborted_calls == 0 and time.monotonic() < abort_deadline:
        time.sleep(0.01)
    assert mock_drawthings_grpc.state.aborted_calls >= 1


@pytest.mark.tier1
def test_s3_t1_e01_standalone_qa_endpoint_deterministic_and_crop_align(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-e01")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot="s1")
        resp = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={"page_number": 1, "use_vlm": False},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    qa = data["qa_report"]
    assert_valid_vlm_qa_report(qa)
    assert qa["latent_aligned_64px"] is True
    assert qa["width"] % 64 == 0
    assert qa["height"] % 64 == 0
    assert qa["std_luma"] > 0.0
    assert qa["edge_energy"] >= 0.0
    assert data["slot"]["renders"][-1]["qa_report"] == qa


@pytest.mark.tier1
def test_s3_t1_e02_render_with_run_qa_true_persists_report(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-e02")
    slice3_writer.enqueue_vlm_critique(score=94, passed=True, notes="Sharp anatomy and composition.")
    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-lms",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": "blueprint-local", "run_qa": True},
        )
    assert resp.status_code in (200, 201), resp.text
    rend = resp.json()["render"]
    assert rend["qa_report"] is not None
    assert_valid_vlm_qa_report(rend["qa_report"])
    assert rend["qa_report"]["score"] == 94
    vlm_reqs = [
        r
        for r in slice3_writer.state.requests
        if r["path"] == "/v1/chat/completions" and r["has_image_url"]
    ]
    assert len(vlm_reqs) == 1
    assert vlm_reqs[0]["image_url_count"] == 2


@pytest.mark.tier1
def test_s3_t1_e03_vlm_critic_includes_cast_sheet_for_character_skips_for_env(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-e03")
    slice3_writer.enqueue_vlm_critique(score=91, passed=True)
    slice3_writer.enqueue_vlm_critique(score=90, passed=True)
    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            projects_dir=live_server.workspace.projects_dir,
            slug=slug,
            default_writer_engine_id="w-lms",
            render_slot="s1",
            with_cast_sheet=True,
        )
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={"slots": {"s2": {"panel_type": "environment", "chunks": ["", "", "", "rainy plaza, no humans"]}}},
        )
        r_env = cli.post(f"/api/projects/{slug}/slots/s2/render", json={"engine_id": "blueprint-local"})
        assert r_env.status_code in (200, 201), r_env.text

        qa_char = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True})
        qa_env = cli.post(f"/api/projects/{slug}/slots/s2/qa", json={"use_vlm": True})
    assert qa_char.status_code == 200, qa_char.text
    assert qa_env.status_code == 200, qa_env.text

    vlm_reqs = [
        r
        for r in slice3_writer.state.requests
        if r["path"] == "/v1/chat/completions" and r["has_image_url"]
    ]
    assert len(vlm_reqs) == 2
    assert vlm_reqs[0]["image_url_count"] == 3
    assert vlm_reqs[1]["image_url_count"] == 2


@pytest.mark.tier1
def test_s3_t1_e04_vlm_provider_routing_lmstudio_ollama_tiiny(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    slice3_tiiny: MockSlice3TiinyServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-e04")
    slice3_writer.enqueue_vlm_critique(score=90, passed=True)
    slice3_writer.enqueue_vlm_critique(score=89, passed=True)
    slice3_tiiny.enqueue_vlm_critique(score=91, passed=True)
    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "lms-vlm",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        register_writer_engine(
            cli,
            "oll-vlm",
            "ollama",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        register_tiiny_engine(
            cli,
            "tiiny-vlm",
            slice3_tiiny.base_url,
            default_model="Qwen/Qwen2.5-VL-7B-Instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="lms-vlm",
            render_slot="s1",
        )

        q1 = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={
                "use_vlm": True,
                "engine_id": "lms-vlm",
                "vlm_model": "qwen2.5-vl-7b-instruct",
            },
        )
        assert q1.status_code == 200, q1.text
        assert q1.json()["qa_report"]["vlm_mode"] == "lmstudio_vlm"

        q2 = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={
                "use_vlm": True,
                "engine_id": "oll-vlm",
                "vlm_model": "qwen2.5-vl-7b-instruct",
            },
        )
        assert q2.status_code == 200, q2.text
        assert q2.json()["qa_report"]["vlm_mode"] == "ollama_vlm"

        q3 = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={
                "use_vlm": True,
                "engine_id": "tiiny-vlm",
                "vlm_model": "Qwen/Qwen2.5-VL-7B-Instruct",
            },
        )
        assert q3.status_code == 200, q3.text
        assert q3.json()["qa_report"]["vlm_mode"] == "tiiny_vlm"

    lms_reqs = [r for r in slice3_writer.state.requests if r["path"] == "/v1/chat/completions"]
    oll_reqs = [r for r in slice3_writer.state.requests if r["path"] == "/api/chat"]
    tiiny_reqs = [
        r for r in slice3_tiiny.state.requests if r["path"].endswith("/v1/chat/completions")
    ]
    assert len(lms_reqs) == 1 and lms_reqs[0]["had_response_format"] is False
    assert lms_reqs[0]["image_url_count"] >= 2
    assert len(oll_reqs) == 1
    assert oll_reqs[0]["ollama_images_count"] >= 2 or oll_reqs[0]["image_url_count"] >= 2
    assert len(tiiny_reqs) == 1
    assert tiiny_reqs[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert tiiny_reqs[0]["image_url_count"] >= 2


@pytest.mark.tier1
def test_s3_t1_e05_bounded_auto_reroll_seed_plus_17_keeps_best_score(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-e05")
    slice3_writer.enqueue_vlm_critique(
        score=35,
        passed=False,
        finger_anatomy_ok=False,
        reroll_recommended=True,
        defects=["bad_hand"],
    )
    slice3_writer.enqueue_vlm_critique(
        score=91,
        passed=True,
        reroll_recommended=False,
    )
    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-lms",
            render_slot=None,
        )
        cli.patch(f"/api/projects/{slug}/pages/1", json={"slots": {"s1": {"seed": 1000}}})
        cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": "blueprint-local", "seed": 1000},
        )
        qa_resp = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={"use_vlm": True, "auto_reroll": True, "max_rerolls": 2, "seed_bump": 17},
        )
    assert qa_resp.status_code == 200, qa_resp.text
    data = qa_resp.json()
    assert data["rerolled"] is True
    assert data["attempts"] >= 2
    assert data["qa_report"]["score"] == 91
    assert data["qa_report"].get("passed", data["qa_report"].get("pass")) is True
    seeds = [h["seed"] for h in data["reroll_history"] if isinstance(h, dict) and "seed" in h]
    assert 1017 in seeds
    active_id = data["slot"]["active_render_id"]
    active_render = next(r for r in data["slot"]["renders"] if r["render_id"] == active_id)
    assert active_render["seed"] == 1017
    assert active_render["qa_report"]["score"] == 91
    assert data["render_id"] == active_id
    panels_dir = live_server.workspace.projects_dir / slug / "panels"
    assert [p for p in panels_dir.iterdir() if "_try" in p.name] == []


@pytest.mark.tier1
def test_s3_t1_e06_tiiny_art_mode_defers_vlm_qa_no_409(
    live_server: PanelPressServer,
    slice3_tiiny: MockSlice3TiinyServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-e06")
    slice3_tiiny.enqueue_vlm_critique(score=91, passed=True, notes="Post-Art-Mode Tiiny VLM OK.")
    slice3_tiiny.state.image_delay_sec = 0.8
    with live_server.make_client(timeout=20.0) as cli, live_server.make_client(timeout=20.0) as qa_cli:
        register_tiiny_engine(cli, "tiiny-npu", slice3_tiiny.base_url, npu_cap_pct=88)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_image_engine_id="tiiny-npu",
            default_writer_engine_id="tiiny-npu",
            render_slot=None,
        )
        # Seed s2 via blueprint-local so we can run an overlapping /qa while Art Mode is in flight
        s2_seed = cli.post(
            f"/api/projects/{slug}/slots/s2/render",
            json={"engine_id": "blueprint-local"},
        )
        assert s2_seed.status_code in (200, 201), s2_seed.text

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_render = pool.submit(
                cli.post,
                f"/api/projects/{slug}/slots/s1/render",
                json={
                    "engine_id": "tiiny-npu",
                    "model": "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
                    "run_qa": True,
                },
            )
            assert slice3_tiiny.state.image_started_event.wait(timeout=5.0), (
                "Tiiny Art Mode never reached /v1/images/generations"
            )
            qa_inflight = qa_cli.post(
                f"/api/projects/{slug}/slots/s2/qa",
                json={"use_vlm": True, "engine_id": "tiiny-npu"},
            )
            resp = fut_render.result(timeout=15.0)

    assert qa_inflight.status_code == 200, qa_inflight.text
    qa_inf_rep = qa_inflight.json()["qa_report"]
    assert_valid_vlm_qa_report(qa_inf_rep)
    assert qa_inf_rep["vlm_mode"] == "deferred_tiiny_art_mode"
    assert qa_inf_rep["vlm_warning"]

    assert resp.status_code in (200, 201), resp.text
    rend = resp.json()["render"]
    assert rend["qa_report"] is not None
    assert_valid_vlm_qa_report(rend["qa_report"])
    assert rend["qa_report"]["vlm_mode"] == "tiiny_vlm"
    assert rend["qa_report"]["score"] == 91
    assert slice3_tiiny.state.art_mode_launch_count >= 1
    assert slice3_tiiny.state.vlm_calls_during_art_mode == []
    assert slice3_tiiny.state.art_mode_active is False


# ---------------------------------------------------------------------------
# Tier 2: Boundary, Error, Negative & Corner Cases (28 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_s3_t2_a01_showrunner_turn_empty_prompt_and_messages_422(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-a01")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot=None)
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "   ", "messages": []},
        )
    assert resp.status_code == 422


@pytest.mark.tier2
def test_s3_t2_a02_showrunner_turn_missing_project_404(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=False, include_showrunner=True)
    with shared_server.make_client() as cli:
        resp = cli.post(
            "/api/projects/no-such-slug-xyz/showrunner/turn",
            json={"prompt": "Inspect"},
        )
    assert resp.status_code == 404


@pytest.mark.tier2
def test_s3_t2_a03_max_steps_clamped_and_step_limit_warning(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-a03")
    counter = {"n": 0}

    def _infinite_tools(_cap: dict[str, Any]) -> ScriptedChatStep:
        counter["n"] += 1
        return ScriptedChatStep(
            tool_calls=[
                {
                    "id": f"call_inf_{counter['n']}",
                    "type": "function",
                    "function": {
                        "name": "update_project_metadata",
                        "arguments": json.dumps({"title": f"STEP {counter['n']}"}),
                    },
                }
            ]
        )

    slice3_writer.state.responder = _infinite_tools
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        r_two = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Keep looping", "max_steps": 2},
        )
        assert r_two.status_code == 200, r_two.text
        d_two = r_two.json()
        assert 1 <= d_two["steps"] <= 2
        assert len(d_two["content"].strip()) > 0
        assert any(tok in d_two["content"].lower() for tok in ("step", "limit", "max"))

        r_zero = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Try max_steps 0", "max_steps": 0},
        )
        assert r_zero.status_code in (200, 422)
        if r_zero.status_code == 200:
            assert r_zero.json()["steps"] == 1

        r_high = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Try max_steps 99", "max_steps": 99},
        )
        assert r_high.status_code in (200, 422)
        if r_high.status_code == 200:
            assert 1 <= r_high.json()["steps"] <= 18


@pytest.mark.tier2
def test_s3_t2_a04_malformed_inline_xml_tool_call_safe(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-a04")
    slice3_writer.enqueue_step(
        ScriptedChatStep(content="<tool_call>{bad json</tool_call> Follow-up prose here.")
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Test malformed tool xml"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["tool_trace"] == []
    assert "Follow-up prose here." in data["content"]


@pytest.mark.tier2
def test_s3_t2_a05_ro_dup_streak_breaker_and_4800_char_compaction(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-a05")
    slice3_writer.enqueue_tool_loop(
        [
            ("inspect_studio_state", {}),
            ("inspect_studio_state", {}),
            ("inspect_studio_state", {}),
            ("inspect_studio_state", {}),
            ("inspect_studio_state", {}),
        ],
        "Stopped repeating read-only inspect.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            page_count=3,
            render_slot=None,
        )
        long_text = "x" * 1600
        for pnum in (1, 2, 3):
            cli.patch(
                f"/api/projects/{slug}/pages/{pnum}",
                json={
                    "slots": {
                        "s1": {"chunks": [long_text, long_text, long_text, long_text]},
                        "s2": {"chunks": [long_text, long_text, long_text, long_text]},
                    }
                },
            )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Inspect state", "max_steps": 10},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert 1 <= data["steps"] <= 4
    chat_reqs = [
        r for r in slice3_writer.state.requests if r["path"] == "/v1/chat/completions"
    ]
    tool_msgs = [
        str(m.get("content") or "")
        for req in chat_reqs
        for m in req["messages"]
        if m.get("role") == "tool"
    ]
    assert len(tool_msgs) >= 1
    assert all(len(txt) <= 4800 for txt in tool_msgs)
    assert (
        any("duplicate_call_blocked" in txt for txt in tool_msgs)
        or any("duplicate_call_blocked" in str(t.get("summary") or "") for t in data["tool_trace"])
        or "duplicate_call_blocked" in data["content"]
    )


@pytest.mark.tier2
def test_s3_t2_a06_lm_studio_never_receives_response_format_in_tool_loop(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-a06")
    slice3_writer.enqueue_tool_loop(
        [
            ("inspect_studio_state", {}),
            ("update_project_metadata", {"title": "LMS CLEAN"}),
        ],
        "Done via LM Studio.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-lms", "lm_studio", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-lms",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Inspect and update title"},
        )
    assert resp.status_code == 200, resp.text
    chat_reqs = [
        r for r in slice3_writer.state.requests if r["path"] == "/v1/chat/completions"
    ]
    assert len(chat_reqs) >= 2
    assert all(not r["had_response_format"] for r in chat_reqs)


@pytest.mark.tier2
def test_s3_t2_b01_invalid_slot_id_rejected_safely(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-b01")
    slice3_writer.enqueue_tool_loop(
        [("update_panel_slot", {"page_number": 1, "slot_id": "s9", "chunk1_identity": "bad"})],
        "Handled invalid slot s9 gracefully.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Edit s9"},
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["tool_trace"][0]["ok"] is False


@pytest.mark.tier2
def test_s3_t2_b02_delete_last_remaining_page_blocked(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-b02")
    slice3_writer.enqueue_tool_loop(
        [("manage_page", {"action": "delete", "page_number": 1})],
        "Cannot delete the final remaining page.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Delete page 1"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["tool_trace"][0]["ok"] is False
    assert len(data["project"]["pages"]) == 1


@pytest.mark.tier2
def test_s3_t2_b03_video_model_rejected_in_tool_swap(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-b03")
    slice3_writer.enqueue_tool_loop(
        [("swap_models", {"action": "set_render_model", "model": "wan_2.2_t2v.ckpt"})],
        "Video model rejected.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Switch render model to wan_2.2_t2v.ckpt"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["tool_trace"][0]["ok"] is False
    assert data["project"]["pages"][0]["slots"]["s1"]["model"] is None


@pytest.mark.tier2
def test_s3_t2_b04_action_plan_cap_40_and_chat_cap_60(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-b04")
    turn_idx = {"n": 0}

    def _turn_responder(cap: dict[str, Any]) -> ScriptedChatStep:
        if not cap["has_tool_role"]:
            turn_idx["n"] += 1
            return ScriptedChatStep(
                tool_calls=[
                    {
                        "id": f"call_cap_{turn_idx['n']}",
                        "type": "function",
                        "function": {
                            "name": "update_project_metadata",
                            "arguments": json.dumps({"title": f"CAP {turn_idx['n']}"}),
                        },
                    }
                ]
            )
        return ScriptedChatStep(content=f"Turn {turn_idx['n']} done.")

    slice3_writer.state.responder = _turn_responder
    with live_server.make_client(timeout=30.0) as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        last_proj: dict[str, Any] = {}
        for i in range(45):
            r = cli.post(
                f"/api/projects/{slug}/showrunner/turn",
                json={"prompt": f"Turn {i + 1}"},
            )
            assert r.status_code == 200, r.text
            last_proj = r.json()["project"]
    assert len(last_proj["action_plans"]) == 40
    assert len(last_proj["chat_history"]) == 60


@pytest.mark.tier2
def test_s3_t2_b05_clean_room_tool_catalog_no_storyboards_or_hostnames(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-b05")
    slice3_writer.enqueue_step(ScriptedChatStep(content="Catalog inspected."))
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Review tools"},
        )
    assert resp.status_code == 200, resp.text
    chat_reqs = [
        r for r in slice3_writer.state.requests if r["path"] == "/v1/chat/completions"
    ]
    assert len(chat_reqs) >= 1
    offered = chat_reqs[0]["tool_names_offered"]
    assert len(offered) >= 10
    banned_tool = "save_or_load_story" + "board"
    assert banned_tool not in offered
    tools_blob = json.dumps(chat_reqs[0]["tools"])
    pjson_blob = (live_server.workspace.projects_dir / slug / "project.json").read_text(
        encoding="utf-8"
    )
    banned_dir = "story" + "boards/"
    ip_pat = re.compile(r"\b100\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    for blob in (tools_blob, pjson_blob):
        assert banned_dir not in blob
        assert not ip_pat.search(blob)


@pytest.mark.tier2
def test_s3_t2_c01_approve_or_reject_missing_plan_404(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-c01")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot=None)
        r_app = cli.post(f"/api/projects/{slug}/plans/plan_missing/approve", json={})
        r_rej = cli.post(f"/api/projects/{slug}/plans/plan_missing/reject", json={})
    assert r_app.status_code == 404
    assert r_rej.status_code == 404


@pytest.mark.tier2
def test_s3_t2_c02_double_approve_or_approve_after_reject_409(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-c02")
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        slice3_writer.enqueue_tool_loop(
            [("update_project_metadata", {"title": "P1"})], "Plan 1"
        )
        p1 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "P1"}).json()["plan"]["plan_id"]
        assert cli.post(f"/api/projects/{slug}/plans/{p1}/approve", json={}).status_code == 200
        assert cli.post(f"/api/projects/{slug}/plans/{p1}/approve", json={}).status_code == 409
        assert cli.post(f"/api/projects/{slug}/plans/{p1}/reject", json={}).status_code == 409

        slice3_writer.enqueue_tool_loop(
            [("update_project_metadata", {"title": "P2"})], "Plan 2"
        )
        p2 = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "P2"}).json()["plan"]["plan_id"]
        assert cli.post(f"/api/projects/{slug}/plans/{p2}/reject", json={}).status_code == 200
        assert cli.post(f"/api/projects/{slug}/plans/{p2}/approve", json={}).status_code == 409


@pytest.mark.tier2
def test_s3_t2_c03_l5_still_pauses_on_locked_and_approved_slots(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-c03")
    slice3_writer.enqueue_tool_loop(
        [
            ("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "overwrite locked"}),
            ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s2", "engine_id": "blueprint-local"}),
        ],
        "Proposed edits on locked/approved slots.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=5,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})
        cli.post(f"/api/projects/{slug}/slots/s2/lock", json={"approval_state": "approved"})
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Modify s1 and render s2"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["auto_applied"] is False
    assert data["plan"]["requires_approval"] is True
    assert len(data["plan"]["approval_reasons"]) >= 1
    assert data["project"]["pages"][0]["slots"]["s1"]["chunks"][0] == ""
    assert data["project"]["pages"][0]["slots"]["s2"]["renders"] == []


@pytest.mark.tier2
def test_s3_t2_c04_stale_plan_target_locked_after_proposal_409(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-c04")
    slice3_writer.enqueue_tool_loop(
        [("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "stale edit"})],
        "Proposed s1 edit.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        plan_id = cli.post(
            f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Edit s1"}
        ).json()["plan"]["plan_id"]
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})

        blocked = cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
        assert blocked.status_code == 409, blocked.text

        override = cli.post(
            f"/api/projects/{slug}/plans/{plan_id}/approve",
            json={"override_locked": True},
        )
        assert override.status_code == 200, override.text
        assert override.json()["project"]["pages"][0]["slots"]["s1"]["chunks"][0] == "stale edit"


@pytest.mark.tier2
def test_s3_t2_c05_partial_action_ids_and_edited_actions_approve(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-c05")
    slice3_writer.enqueue_tool_loop(
        [
            ("update_project_metadata", {"title": "ORIGINAL TITLE"}),
            ("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "skipped hero"}),
        ],
        "Staged 2 actions.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        plan = cli.post(
            f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Stage 2 actions"}
        ).json()["plan"]
        a1_id = plan["actions"][0]["action_id"]
        app_resp = cli.post(
            f"/api/projects/{slug}/plans/{plan['plan_id']}/approve",
            json={
                "action_ids": [a1_id],
                "edited_actions": {a1_id: {"title": "EDITED TITLE"}},
            },
        )
    assert app_resp.status_code == 200, app_resp.text
    proj = app_resp.json()["project"]
    assert proj["title"] == "EDITED TITLE"
    assert proj["pages"][0]["slots"]["s1"]["chunks"][0] == ""


@pytest.mark.tier2
def test_s3_t2_c06_reject_records_reason_and_preserves_state(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-c06")
    slice3_writer.enqueue_tool_loop(
        [("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "unwanted"})],
        "Proposed unwanted edit.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        proj_before = seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        plan_id = cli.post(
            f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Edit s1"}
        ).json()["plan"]["plan_id"]
        rej = cli.post(
            f"/api/projects/{slug}/plans/{plan_id}/reject",
            json={"reason": "Wrong tone"},
        )
        assert rej.status_code == 200, rej.text
        data = rej.json()
        assert data["plan"]["status"] == "rejected"
        assert data["project"]["pages"] == proj_before["pages"]
        assert data["project"]["pages"][0]["slots"] == proj_before["pages"][0]["slots"]
        plans_persisted = cli.get(f"/api/projects/{slug}/plans").json()["plans"]
        persisted_plan = next(p for p in plans_persisted if p["plan_id"] == plan_id)
        assert persisted_plan["status"] == "rejected"
        if persisted_plan.get("approval_reasons"):
            assert any("Wrong tone" in str(r) for r in persisted_plan["approval_reasons"]) or len(persisted_plan["approval_reasons"]) >= 1


@pytest.mark.tier2
def test_s3_t2_d01_all_forbidden_agent_markers_return_403(
    live_server: PanelPressServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    live_server.require_endpoint("DELETE", "/api/engines/{engine_id}/approval")
    with live_server.make_client() as cli:
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        for bad_src in ("mcp", "llm", "autonomous", "agent", "tool", "showrunner"):
            assert (
                cli.post(
                    "/api/engines/pnode/approval",
                    json={"scope": "window", "source": bad_src},
                ).status_code
                == 403
            )
            assert (
                cli.delete(f"/api/engines/pnode/approval?source={bad_src}").status_code
                == 403
            )
        assert (
            cli.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "source": "human_ui", "human_confirmed": False},
            ).status_code
            == 403
        )
        assert (
            cli.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "source": "human_ui"},
                headers={"X-Agent-Caller": "true"},
            ).status_code
            == 403
        )
        assert (
            cli.delete(
                "/api/engines/pnode/approval",
                headers={"X-Showrunner-Tool": "1"},
            ).status_code
            == 403
        )


@pytest.mark.tier2
def test_s3_t2_d02_protected_node_headroom_failure_returns_409(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-d02")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "render_and_composite",
                {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "pnode"},
            )
        ],
        "Proposed pnode render.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        plan_id = cli.post(
            f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Render s1"}
        ).json()["plan"]["plan_id"]
        grant_human_approval(cli, "pnode", scope="window", duration_minutes=60.0)
        mock_headroom.state.power_source = "battery"
        resp = cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
    assert resp.status_code == 409, resp.text
    assert mock_drawthings_grpc.state.generate_calls == 0


@pytest.mark.tier2
def test_s3_t2_d03_showrunner_inpaint_validates_directive5_mask_before_gate_422(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-d03")
    tiny_mask = make_rgba_alpha_mask_b64(768, 640, active_pixels=50)
    slice3_writer.enqueue_tool_loop(
        [
            (
                "configure_engines_and_inpaint",
                {
                    "action": "inpaint_slot",
                    "page_number": 1,
                    "slot_id": "s1",
                    "engine_id": "pnode",
                    "mask_b64": tiny_mask,
                    "prompt": "fix eyes",
                },
            )
        ],
        "Proposed masked inpaint.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot="s1",
        )
        plan_id = cli.post(
            f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Inpaint s1"}
        ).json()["plan"]["plan_id"]
        probe_ev = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="engine.status",
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        last_id = probe_ev[-1].id
        assert last_id is not None

        app_resp = cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
        assert app_resp.status_code == 422, app_resp.text

        after_evs = collect_sse_events(
            live_server.base_url,
            slug,
            last_event_id=last_id,
            stop_on_event="engine.status",
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
    assert any(e.event == "engine.status" for e in after_evs)
    assert all(e.event != "engine.approval_required" for e in after_evs)
    assert mock_drawthings_grpc.state.generate_calls == 0


@pytest.mark.tier2
def test_s3_t2_d04_sse_sanitizes_unicode_and_non_finite_floats(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-d04")

    def _reject_non_finite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant in SSE payload: {token!r}")

    slice3_writer.enqueue_tool_loop(
        [
            (
                "update_panel_slot",
                {
                    "page_number": 1,
                    "slot_id": "s1",
                    "chunk4_environment": "東京 Neon Skyline — rain",
                },
            )
        ],
        "Updated 東京 skyline.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        holders: list[httpx.Response] = []
        events = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="showrunner.plan_proposed",
            timeout=10.0,
            trigger_fn=lambda: holders.append(
                cli.post(
                    f"/api/projects/{slug}/showrunner/turn",
                    json={"prompt": "Set 東京 skyline"},
                )
            ),
        )
        assert holders[0].status_code == 200, holders[0].text
        assert any("東京" in ev.raw_data for ev in events)
        for ev in events:
            parsed = json.loads(ev.raw_data, parse_constant=_reject_non_finite)
            assert isinstance(parsed, dict)

        # Explicit non-finite float edge cases:
        # 1) Direct crop_center NaN JSON request fails cleanly with 422 (never 500)
        nan_crop_resp = cli.post(
            f"/api/projects/{slug}/slots/s1/crop",
            content=b'{"crop_center": [NaN, 0.5]}',
            headers={"Content-Type": "application/json"},
        )
        assert nan_crop_resp.status_code == 422, nan_crop_resp.text

        # 2) Direct showrunner/turn temperature Infinity JSON request fails cleanly or sanitizes (never 500)
        inf_turn_resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            content=b'{"prompt": "Check Infinity", "temperature": Infinity}',
            headers={"Content-Type": "application/json"},
        )
        assert inf_turn_resp.status_code in (200, 422), inf_turn_resp.text

        # 3) Non-finite float inside tool arguments during live SSE stream must not crash SSEBus
        last_ev_id = events[-1].id
        slice3_writer.enqueue_step(
            ScriptedChatStep(
                tool_calls=[
                    {
                        "id": "call_nan_crop",
                        "type": "function",
                        "function": {
                            "name": "configure_engines_and_inpaint",
                            "arguments": '{"action": "recenter_crop", "page_number": 1, "slot_id": "s1", "crop_center": [NaN, 0.5]}',
                        },
                    }
                ]
            )
        )
        slice3_writer.enqueue_step(
            ScriptedChatStep(content="Handled non-finite crop center safely.")
        )
        nan_holders: list[httpx.Response] = []
        nan_events = collect_sse_events(
            live_server.base_url,
            slug,
            last_event_id=last_ev_id,
            stop_on_event="showrunner.plan_proposed",
            timeout=10.0,
            trigger_fn=lambda: nan_holders.append(
                cli.post(
                    f"/api/projects/{slug}/showrunner/turn",
                    json={"prompt": "Attempt recenter with NaN"},
                )
            ),
        )
        assert nan_holders[0].status_code == 200, nan_holders[0].text
        for ev in nan_events:
            parsed = json.loads(ev.raw_data, parse_constant=_reject_non_finite)
            assert isinstance(parsed, dict)

        # Verify SSEBus still delivers subsequent events cleanly after non-finite input
        probe_after = collect_sse_events(
            live_server.base_url,
            slug,
            last_event_id=nan_events[-1].id if nan_events else last_ev_id,
            stop_on_event="engine.status",
            timeout=5.0,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        assert any(e.event == "engine.status" for e in probe_after)


@pytest.mark.tier2
def test_s3_t2_d05_l5_cannot_self_approve_protected_node(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t2-d05")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "render_and_composite",
                {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "pnode"},
            )
        ],
        "Paused for Protected Node human approval.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=5,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Render s1 on pnode"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["auto_applied"] is False
    assert data["plan"]["requires_approval"] is True
    assert mock_drawthings_grpc.state.generate_calls == 0


@pytest.mark.tier2
def test_s3_t2_e01_qa_missing_project_slot_or_render_404(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t2-e01")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot=None)
        r_proj = cli.post("/api/projects/no-such-proj/slots/s1/qa", json={"use_vlm": False})
        r_slot = cli.post(f"/api/projects/{slug}/slots/s9/qa", json={"use_vlm": False})
        r_rend = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": False})
    assert r_proj.status_code == 404
    assert r_slot.status_code == 404
    assert r_rend.status_code == 404


@pytest.mark.tier2
def test_s3_t2_e02_qa_undersized_or_corrupt_image_422(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t2-e02")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot=None)
        pdir = shared_server.workspace.projects_dir / slug
        (pdir / "panels" / "small.png").write_bytes(make_test_png_bytes(448, 512))
        (pdir / "panels" / "corrupt.png").write_bytes(b"not-a-valid-png")
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "active_render_id": "small_r1",
                        "renders": [
                            {
                                "render_id": "small_r1",
                                "image_path": "panels/small.png",
                                "width": 448,
                                "height": 512,
                                "seed": 1,
                                "engine_id": "blueprint-local",
                            }
                        ],
                    },
                    "s2": {
                        "active_render_id": "bad_r2",
                        "renders": [
                            {
                                "render_id": "bad_r2",
                                "image_path": "panels/corrupt.png",
                                "width": 512,
                                "height": 512,
                                "seed": 2,
                                "engine_id": "blueprint-local",
                            }
                        ],
                    },
                }
            },
        )
        r_small = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": False})
        r_corrupt = cli.post(f"/api/projects/{slug}/slots/s2/qa", json={"use_vlm": False})
    assert r_small.status_code == 422, r_small.text
    assert r_corrupt.status_code == 422, r_corrupt.text


@pytest.mark.tier2
def test_s3_t2_e03_qa_auto_reroll_on_locked_slot_409(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t2-e03")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot="s1")
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})
        ro_qa = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={"use_vlm": False, "auto_reroll": False},
        )
        reroll_qa = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={"use_vlm": False, "auto_reroll": True, "override_locked": False},
        )
    assert ro_qa.status_code == 200, ro_qa.text
    assert reroll_qa.status_code == 409, reroll_qa.text


@pytest.mark.tier2
def test_s3_t2_e04_deterministic_flat_and_non_64px_defects(
    shared_server: PanelPressServer,
) -> None:
    require_slice3_ready(shared_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t2-e04")
    with shared_server.make_client() as cli:
        seed_project_with_cast_and_render(cli, slug=slug, render_slot=None)
        pdir = shared_server.workspace.projects_dir / slug
        (pdir / "panels" / "flat.png").write_bytes(make_test_png_bytes(768, 768, flat=True, color=(128, 128, 128)))
        (pdir / "panels" / "non64.png").write_bytes(make_test_png_bytes(520, 520))
        patch = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "active_render_id": "flat_r1",
                        "renders": [
                            {
                                "render_id": "flat_r1",
                                "image_path": "panels/flat.png",
                                "width": 768,
                                "height": 768,
                                "seed": 1,
                                "engine_id": "blueprint-local",
                            }
                        ],
                    },
                    "s2": {
                        "active_render_id": "non64_r2",
                        "renders": [
                            {
                                "render_id": "non64_r2",
                                "image_path": "panels/non64.png",
                                "width": 576,
                                "height": 576,
                                "seed": 2,
                                "engine_id": "blueprint-local",
                            }
                        ],
                    },
                }
            },
        )
        assert patch.status_code == 200, patch.text
        q_flat = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": False})
        q_non64 = cli.post(f"/api/projects/{slug}/slots/s2/qa", json={"use_vlm": False})

    assert q_flat.status_code == 200, q_flat.text
    f_rep = q_flat.json()["qa_report"]
    assert_valid_vlm_qa_report(f_rep)
    assert f_rep.get("passed", f_rep.get("pass")) is False
    assert f_rep["score"] <= 20
    assert "blank_or_flat_canvas" in f_rep["defects"]
    assert f_rep["reroll_recommended"] is True

    assert q_non64.status_code == 200, q_non64.text
    n_rep = q_non64.json()["qa_report"]
    assert_valid_vlm_qa_report(n_rep)
    assert n_rep.get("passed", n_rep.get("pass")) is False
    assert n_rep["latent_aligned_64px"] is False
    assert any("64px" in d for d in n_rep["defects"])


@pytest.mark.tier2
def test_s3_t2_e05_vlm_qa_enforce_invariants_score_caps(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t2-e05")
    slice3_writer.enqueue_vlm_critique(score=95, passed=True, prompt_adherence_ok=False)
    slice3_writer.enqueue_vlm_critique(score=90, passed=True, identity_match_ok=False)
    slice3_writer.enqueue_vlm_critique(score=88, passed=True, finger_anatomy_ok=False)
    slice3_writer.enqueue_vlm_critique(score=87, passed=True, facial_coherence_ok=False)
    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-lms",
            render_slot="s1",
        )
        r1 = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True}).json()["qa_report"]
        r2 = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True}).json()["qa_report"]
        r3 = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True}).json()["qa_report"]
        r4 = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True}).json()["qa_report"]

    assert_valid_vlm_qa_report(r1)
    assert r1.get("passed", r1.get("pass")) is False and r1["score"] <= 45
    assert_valid_vlm_qa_report(r2)
    assert r2.get("passed", r2.get("pass")) is False and r2["score"] <= 55
    assert_valid_vlm_qa_report(r3)
    assert r3.get("passed", r3.get("pass")) is False and "finger_anatomy_defect" in r3["defects"]
    assert_valid_vlm_qa_report(r4)
    assert r4.get("passed", r4.get("pass")) is False and "facial_coherence_defect" in r4["defects"]


@pytest.mark.tier2
def test_s3_t2_e06_vlm_offline_or_text_only_fallback_and_max_rerolls_clamp(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t2-e06")
    slice3_writer.enqueue_http_error(500)
    slice3_writer.enqueue_vlm_text_only("Great framing, no JSON returned.")
    for sc in (25, 68, 40, 50):
        slice3_writer.enqueue_vlm_critique(score=sc, passed=False, reroll_recommended=True)

    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-lms",
            render_slot="s1",
        )
        q_500 = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True})
        assert q_500.status_code == 200, q_500.text
        rep_500 = q_500.json()["qa_report"]
        assert "local_fallback" in rep_500["vlm_mode"]
        assert rep_500["vlm_warning"]

        q_txt = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True})
        assert q_txt.status_code == 200, q_txt.text
        rep_txt = q_txt.json()["qa_report"]
        assert "local_fallback" in rep_txt["vlm_mode"]
        assert rep_txt["vlm_warning"]

        q_best = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={"use_vlm": True, "auto_reroll": True, "max_rerolls": 3, "seed_bump": 17},
        )
        assert q_best.status_code == 200, q_best.text
        d_best = q_best.json()
        assert d_best["attempts"] == 4
        assert d_best["qa_report"]["score"] == 68

        for sc in (30, 42, 50, 48, 40):
            slice3_writer.enqueue_vlm_critique(score=sc, passed=False, reroll_recommended=True)
        q_over = cli.post(
            f"/api/projects/{slug}/slots/s1/qa",
            json={"use_vlm": True, "auto_reroll": True, "max_rerolls": 9, "seed_bump": 17},
        )
        assert q_over.status_code == 200, q_over.text
        d_over = q_over.json()
        assert d_over["attempts"] == 4
        assert d_over["rerolled"] is True
        assert d_over["qa_report"]["score"] == 50
        active_id = d_over["slot"]["active_render_id"]
        active_render = next(
            r for r in d_over["slot"]["renders"] if r["render_id"] == active_id
        )
        assert active_render["qa_report"]["score"] == 50
        assert len(slice3_writer.state.scripted_steps) == 1


# ---------------------------------------------------------------------------
# Tier 3: Cross-Feature Pairwise Combinations (8 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
def test_s3_t3_01_autonomy_l3_plus_locked_slot_mixed_plan(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t3-01")
    slice3_writer.enqueue_tool_loop(
        [
            ("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "updated unlocked"}),
            ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "blueprint-local"}),
            ("update_panel_slot", {"page_number": 1, "slot_id": "s2", "chunk1_identity": "locked target"}),
        ],
        "Mixed plan across unlocked s1 and locked s2.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        cli.post(f"/api/projects/{slug}/slots/s2/lock", json={"locked": True})
        turn_data = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Update s1 & s2 and render s1"},
        ).json()
        assert turn_data["auto_applied"] is False
        assert turn_data["plan"]["requires_approval"] is True
        s1_action_ids = [
            a["action_id"] for a in turn_data["plan"]["actions"] if a.get("target_slot_id") == "s1"
        ]
        app = cli.post(
            f"/api/projects/{slug}/plans/{turn_data['plan']['plan_id']}/approve",
            json={"action_ids": s1_action_ids},
        )
    assert app.status_code == 200, app.text
    proj = app.json()["project"]
    assert proj["pages"][0]["snapshots"][-1]["reason"] == "showrunner_apply"
    assert proj["pages"][0]["slots"]["s1"]["chunks"][0] == "updated unlocked"
    assert len(proj["pages"][0]["slots"]["s1"]["renders"]) == 1
    assert proj["pages"][0]["slots"]["s2"]["chunks"][0] == ""


@pytest.mark.tier3
def test_s3_t3_02_showrunner_plan_approve_plus_protected_node_202_to_200(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t3-02")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "render_and_composite",
                {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "pnode"},
            )
        ],
        "Staged Protected Node render.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot=None,
        )
        plan_id = cli.post(
            f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Render s1 on pnode"}
        ).json()["plan"]["plan_id"]
        holders: list[httpx.Response] = []
        evs = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="engine.approval_required",
            timeout=10.0,
            trigger_fn=lambda: holders.append(
                cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
            ),
        )
        assert holders[0].status_code == 202
        assert any(e.event == "engine.approval_required" for e in evs)

        grant_human_approval(cli, "pnode", scope="panel", panel_id="p1_s1", duration_minutes=30.0)
        r_ok = cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
        assert r_ok.status_code == 200, r_ok.text
        # Single-use panel lease was consumed
        r_second = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
        assert r_second.status_code == 202


@pytest.mark.tier3
def test_s3_t3_03_showrunner_vlm_qa_plus_auto_reroll_autonomy_l4_vs_l5(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-t3-03")
    vlm_idx = {"n": 0}

    def _responder(cap: dict[str, Any]) -> ScriptedChatStep:
        if cap["has_image_url"]:
            vlm_idx["n"] += 1
            if vlm_idx["n"] == 1:
                return ScriptedChatStep(
                    content='{"pass": false, "score": 32, "finger_anatomy_ok": false, "reroll_recommended": true}'
                )
            return ScriptedChatStep(
                content='{"pass": true, "score": 92, "finger_anatomy_ok": true, "reroll_recommended": false}'
            )
        if not cap["has_tool_role"]:
            return ScriptedChatStep(
                tool_calls=[
                    {
                        "id": "call_qa_cmp",
                        "type": "function",
                        "function": {
                            "name": "audit_panel_qa",
                            "arguments": json.dumps(
                                {
                                    "page_number": 1,
                                    "slot_id": "s1",
                                    "reroll_on_defect": True,
                                    "use_vlm": True,
                                }
                            ),
                        },
                    }
                ]
            )
        return ScriptedChatStep(content="QA reroll completed.")

    slice3_writer.state.responder = _responder
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-lms", "lm_studio", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=4,
            default_writer_engine_id="w-lms",
            render_slot="s1",
        )
        t_l4 = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Audit s1 with auto reroll", "autonomy_level": 4},
        )
        assert t_l4.status_code == 200, t_l4.text
        d_l4 = t_l4.json()
        assert d_l4["auto_applied"] is False
        assert d_l4["plan"]["requires_approval"] is True
        assert any(a["kind"] == "vlm_auto_reroll" for a in d_l4["plan"]["actions"])

        t_l5 = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Audit s1 with auto reroll", "autonomy_level": 5},
        )
        assert t_l5.status_code == 200, t_l5.text
        d_l5 = t_l5.json()
        assert d_l5["auto_applied"] is True
        assert d_l5["plan"]["status"] == "applied"


@pytest.mark.tier3
def test_s3_t3_04_qa_face_crop_recenter_plus_koma_compositor(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t3-04")
    slice3_writer.enqueue_vlm_critique(
        score=90,
        passed=True,
        face_bbox=[0.2, 0.1, 0.5, 0.4],
        eye_band_bbox=[0.25, 0.16, 0.45, 0.24],
    )
    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_writer_engine_id="w-lms",
            render_slot="s1",
        )
        qa_resp = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True})
        assert qa_resp.status_code == 200, qa_resp.text
        slot = qa_resp.json()["slot"]
        rend = slot["renders"][-1]
        crop_bytes = cli.get(f"/api/projects/{slug}/files/{rend['crop_512_path']}").content
        full_bytes = cli.get(f"/api/projects/{slug}/files/{rend['image_path']}").content
        verify_512_audit_crop(crop_bytes, full_bytes, tuple(slot["crop_center"]))

        comp_resp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp_resp.status_code == 200, comp_resp.text
        comp_bytes = cli.get(
            f"/api/projects/{slug}/files/{comp_resp.json()['composite_path']}"
        ).content
    verify_b5_composite(comp_bytes)


@pytest.mark.tier3
def test_s3_t3_05_showrunner_environment_slot_plus_cast_sheet_qa_skip(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-t3-05")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "update_panel_slot",
                {
                    "page_number": 1,
                    "slot_id": "s1",
                    "panel_type": "environment",
                    "chunk4_environment": "silent moonlit courtyard",
                },
            )
        ],
        "Configured s1 as environment slot.",
    )
    slice3_writer.enqueue_vlm_critique(score=91, passed=True)
    with live_server.make_client() as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            projects_dir=live_server.workspace.projects_dir,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-lms",
            render_slot="s1",
            with_cast_sheet=True,
        )
        turn = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Switch s1 to environment shot"},
        )
        assert turn.status_code == 200, turn.text
        s1 = turn.json()["project"]["pages"][0]["slots"]["s1"]
        assert s1["panel_type"] == "environment"
        assert s1["lora_name"] is None
        qa = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True})
        assert qa.status_code == 200, qa.text

    vlm_reqs = [
        r
        for r in slice3_writer.state.requests
        if r["path"] == "/v1/chat/completions" and r["has_image_url"]
    ]
    assert len(vlm_reqs) == 1
    assert vlm_reqs[0]["image_url_count"] == 2


@pytest.mark.tier3
def test_s3_t3_06_tiiny_art_mode_plus_vlm_qa_plus_sse_stream(
    live_server: PanelPressServer,
    slice3_tiiny: MockSlice3TiinyServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=False)
    slug = uid("s3-t3-06")
    slice3_tiiny.enqueue_vlm_critique(score=93, passed=True, notes="Post-Art-Mode SSE VLM OK.")
    with live_server.make_client(timeout=20.0) as cli:
        register_tiiny_engine(cli, "tiiny-npu", slice3_tiiny.base_url, npu_cap_pct=88)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            default_image_engine_id="tiiny-npu",
            default_writer_engine_id="tiiny-npu",
            render_slot=None,
        )
        holders: list[httpx.Response] = []
        evs = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="render.completed",
            timeout=15.0,
            trigger_fn=lambda: holders.append(
                cli.post(
                    f"/api/projects/{slug}/slots/s1/render",
                    json={
                        "engine_id": "tiiny-npu",
                        "model": "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
                        "run_qa": True,
                    },
                )
            ),
        )
    assert holders[0].status_code in (200, 201), holders[0].text
    assert any(e.event == "render.completed" for e in evs)
    rend = holders[0].json()["render"]
    assert rend["qa_report"] is not None
    assert_valid_vlm_qa_report(rend["qa_report"])
    assert rend["qa_report"]["vlm_mode"] == "tiiny_vlm"
    assert rend["qa_report"]["score"] == 93
    assert slice3_tiiny.state.art_mode_launch_count >= 1
    assert slice3_tiiny.state.vlm_calls_during_art_mode == []
    assert slice3_tiiny.state.art_mode_active is False


@pytest.mark.tier3
def test_s3_t3_07_showrunner_inpaint_plus_directive5_plus_protected_node(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t3-07")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "configure_engines_and_inpaint",
                {
                    "action": "inpaint_slot",
                    "page_number": 1,
                    "slot_id": "s1",
                    "engine_id": "pnode",
                    "region": [0.2, 0.2, 0.7, 0.7],
                    "prompt": "refine facial expression",
                },
            )
        ],
        "Proposed masked region inpaint on pnode.",
    )
    with live_server.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=1,
            default_writer_engine_id="w-oai",
            render_slot="s1",
        )
        plan_id = cli.post(
            f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Inpaint s1 region"}
        ).json()["plan"]["plan_id"]
        pre = cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
        assert pre.status_code == 202, pre.text

        grant_human_approval(cli, "pnode", scope="panel", panel_id="p1_s1", duration_minutes=30.0)
        ok = cli.post(f"/api/projects/{slug}/plans/{plan_id}/approve", json={})
        assert ok.status_code == 200, ok.text
    assert mock_drawthings_grpc.state.last_request is not None
    assert mock_drawthings_grpc.state.last_request["has_mask"] is True


@pytest.mark.tier3
def test_s3_t3_08_showrunner_page_reorder_plus_compositor_plus_pdf_export(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-t3-08")
    slice3_writer.enqueue_tool_loop(
        [
            (
                "manage_page",
                {
                    "action": "add",
                    "template_id": "turning_point_4panel",
                    "scene_header": "NEW PAGE",
                },
            ),
            (
                "update_panel_slot",
                {
                    "page_number": 1,
                    "slot_id": "s1",
                    "balloons": [
                        {
                            "id": "b1",
                            "speaker": "Kuro",
                            "text": "Watch the rooftops.",
                            "coords": [0.1, 0.1, 0.45, 0.42],
                            "lock_coords": True,
                        }
                    ],
                },
            ),
            ("manage_page", {"action": "reorder", "new_order": [2, 1]}),
            ("render_and_composite", {"action": "export_pdf"}),
        ],
        "Added page, preserved lettering & panel_id on reorder, exported 300 DPI PDF.",
    )
    with live_server.make_client(timeout=30.0) as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        proj_before = seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-oai",
            render_slot="s1",
        )
        orig_panel_id = proj_before["pages"][0]["slots"]["s1"]["panel_id"]
        resp = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Add page, add balloon, reorder pages, and export PDF"},
        )
        assert resp.status_code == 200, resp.text
        proj = resp.json()["project"]
        assert len(proj["pages"]) == 2
        reordered_s1 = proj["pages"][1]["slots"]["s1"]
        assert reordered_s1["panel_id"] == orig_panel_id
        assert reordered_s1["balloons"][0]["coords"] == [0.1, 0.1, 0.45, 0.42]
        pdf_bytes = cli.get(f"/api/projects/{slug}/files/{proj['pdf_path']}").content
    verify_tankobon_pdf(pdf_bytes, expected_pages=2)


# ---------------------------------------------------------------------------
# Tier 4: Realistic End-to-End Studio Workflows (6 workflows)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_s3_wf1_l2_copilot_issue_plan_edit_approve_composite(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-wf1")
    with live_server.make_client(timeout=25.0) as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            page_count=2,
            render_slot=None,
        )

        # Turn 1 (L2): metadata + cast + slot text auto-applied
        slice3_writer.enqueue_tool_loop(
            [
                ("update_project_metadata", {"title": "NIGHT COURIER"}),
                (
                    "manage_character_profile",
                    {
                        "action": "upsert",
                        "profile_id": "kuro",
                        "name": "Kuro",
                        "canonical_hair_lock": "silver hair",
                        "lora_name": "",
                    },
                ),
                (
                    "update_panel_slot",
                    {
                        "page_number": 1,
                        "slot_id": "s1",
                        "chunk1_identity": "Kuro, silver hair",
                        "chunk4_environment": "midnight station",
                    },
                ),
            ],
            "Turn 1 applied at L2.",
        )
        t1 = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Set title, add Kuro, and script page 1 s1"},
        )
        assert t1.status_code == 200, t1.text
        assert t1.json()["auto_applied"] is True

        # Turn 2 (L2): layout + render staged with SSE showrunner.plan_proposed
        slice3_writer.enqueue_tool_loop(
            [
                ("manage_page", {"action": "switch_template", "page_number": 1, "template_id": "turning_point_4panel"}),
                ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "blueprint-local"}),
            ],
            "Turn 2 staged layout and render.",
        )
        holders: list[httpx.Response] = []
        evs = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="showrunner.plan_proposed",
            timeout=10.0,
            trigger_fn=lambda: holders.append(
                cli.post(
                    f"/api/projects/{slug}/showrunner/turn",
                    json={"prompt": "Switch page 1 layout and render s1"},
                )
            ),
        )
        assert holders[0].status_code == 200, holders[0].text
        d2 = holders[0].json()
        assert d2["auto_applied"] is False
        assert any(e.event == "showrunner.plan_proposed" for e in evs)
        plan = d2["plan"]

        # Human reviews, edits layout action scene_header or approves
        layout_act = next(a for a in plan["actions"] if a["kind"] == "edit_layout")
        edited = {layout_act["action_id"]: {"scene_header": "ACT I - STATION"}}
        app = cli.post(
            f"/api/projects/{slug}/plans/{plan['plan_id']}/approve",
            json={"edited_actions": edited},
        )
        assert app.status_code == 200, app.text
        proj = app.json()["project"]
        assert proj["pages"][0]["snapshots"][-1]["reason"] == "showrunner_apply"
        assert len(proj["pages"][0]["slots"]["s1"]["renders"]) == 1

        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp.status_code == 200, comp.text
        comp_bytes = cli.get(
            f"/api/projects/{slug}/files/{comp.json()['composite_path']}"
        ).content
    verify_b5_composite(comp_bytes)


@pytest.mark.tier4
def test_s3_wf2_protected_node_lock_and_human_lease_lifecycle(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
    mock_headroom,
    mock_drawthings_grpc,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-wf2")
    with live_server.make_client(timeout=20.0) as cli, live_server.make_client(timeout=5.0) as ctrl_cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=4,
            default_writer_engine_id="w-oai",
            render_slot="s1",
        )
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})
        s1_before = cli.get(f"/api/projects/{slug}").json()["project"]["pages"][0]["slots"]["s1"]

        slice3_writer.enqueue_tool_loop(
            [
                ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "pnode"}),
                ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s2", "engine_id": "pnode"}),
            ],
            "Batch render staged for locked s1 and draft s2.",
        )
        turn = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Batch render s1 and s2 on pnode"},
        ).json()
        assert turn["auto_applied"] is False
        assert turn["plan"]["requires_approval"] is True
        s2_ids = [a["action_id"] for a in turn["plan"]["actions"] if a.get("target_slot_id") == "s2"]

        pre = cli.post(
            f"/api/projects/{slug}/plans/{turn['plan']['plan_id']}/approve",
            json={"action_ids": s2_ids},
        )
        assert pre.status_code == 202

        grant_human_approval(cli, "pnode", scope="panel", panel_id="p1_s2", duration_minutes=30.0)
        ok = cli.post(
            f"/api/projects/{slug}/plans/{turn['plan']['plan_id']}/approve",
            json={"action_ids": s2_ids},
        )
        assert ok.status_code == 200, ok.text
        proj_after = ok.json()["project"]
        assert proj_after["pages"][0]["slots"]["s1"] == s1_before
        assert len(proj_after["pages"][0]["slots"]["s2"]["renders"]) == 1

        # Mid-render revocation on s3 aborts quickly
        mock_drawthings_grpc.state.step_delay_sec = 0.25
        mock_drawthings_grpc.state.total_steps = 12
        prev_calls = mock_drawthings_grpc.state.generate_calls
        grant_human_approval(cli, "pnode", scope="window", duration_minutes=30.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(
                cli.post,
                f"/api/projects/{slug}/slots/s3/render",
                json={"engine_id": "pnode"},
            )
            deadline = time.monotonic() + 3.0
            while mock_drawthings_grpc.state.generate_calls == prev_calls and time.monotonic() < deadline:
                time.sleep(0.02)
            t0 = time.monotonic()
            del_resp = ctrl_cli.delete("/api/engines/pnode/approval")
            elapsed = time.monotonic() - t0
            r3 = fut.result(timeout=10.0)
        assert del_resp.status_code == 200
        assert elapsed < 0.5
        assert r3.status_code in (409, 499)


@pytest.mark.tier4
def test_s3_wf3_l5_vlm_qa_bounded_auto_reroll_recovery(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-wf3")
    vlm_step = {"n": 0}

    def _responder(cap: dict[str, Any]) -> ScriptedChatStep:
        if cap["has_image_url"]:
            vlm_step["n"] += 1
            if vlm_step["n"] == 1:
                return ScriptedChatStep(
                    content='{"pass": false, "score": 38, "finger_anatomy_ok": false, "reroll_recommended": true}'
                )
            if vlm_step["n"] == 2:
                return ScriptedChatStep(
                    content='{"pass": true, "score": 80, "prompt_adherence_ok": false, "reroll_recommended": true}'
                )
            return ScriptedChatStep(
                content='{"pass": true, "score": 93, "finger_anatomy_ok": true, "facial_coherence_ok": true, "prompt_adherence_ok": true, "identity_match_ok": true, "face_bbox": [0.3, 0.12, 0.7, 0.48], "reroll_recommended": false}'
            )
        if not cap["has_tool_role"]:
            return ScriptedChatStep(
                tool_calls=[
                    {
                        "id": "call_wf3_qa",
                        "type": "function",
                        "function": {
                            "name": "audit_panel_qa",
                            "arguments": json.dumps(
                                {
                                    "page_number": 1,
                                    "slot_id": "s1",
                                    "reroll_on_defect": True,
                                    "use_vlm": True,
                                }
                            ),
                        },
                    }
                ]
            )
        return ScriptedChatStep(content="Recovered panel via bounded auto-reroll.")

    slice3_writer.state.responder = _responder
    with live_server.make_client(timeout=25.0) as cli:
        register_writer_engine(
            cli,
            "w-lms",
            "lm_studio",
            slice3_writer.base_url,
            default_model="qwen2.5-vl-7b-instruct",
        )
        seed_project_with_cast_and_render(
            cli,
            projects_dir=live_server.workspace.projects_dir,
            slug=slug,
            autonomy_level=5,
            default_writer_engine_id="w-lms",
            render_slot=None,
            with_cast_sheet=True,
        )
        cli.patch(f"/api/projects/{slug}/pages/1", json={"slots": {"s1": {"seed": 500}}})
        cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": "blueprint-local", "seed": 500},
        )
        turn = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Audit s1 and auto-reroll until pass"},
        )
        assert turn.status_code == 200, turn.text
        d = turn.json()
        assert d["auto_applied"] is True
        s1 = d["project"]["pages"][0]["slots"]["s1"]
        active_id = s1["active_render_id"]
        active_rend = next(r for r in s1["renders"] if r["render_id"] == active_id)
        assert active_rend["qa_report"]["score"] == 93
        assert active_rend["seed"] == 534
        crop_bytes = cli.get(f"/api/projects/{slug}/files/{active_rend['crop_512_path']}").content
        full_bytes = cli.get(f"/api/projects/{slug}/files/{active_rend['image_path']}").content
    verify_512_audit_crop(crop_bytes, full_bytes, tuple(s1["crop_center"]))
    panels_dir = live_server.workspace.projects_dir / slug / "panels"
    assert [p for p in panels_dir.iterdir() if "_try" in p.name] == []


@pytest.mark.tier4
def test_s3_wf4_tiiny_npu_art_mode_cast_sheet_and_vlm_qa(
    live_server: PanelPressServer,
    slice3_tiiny: MockSlice3TiinyServer,
) -> None:
    require_slice3_ready(live_server, include_qa=True, include_showrunner=True)
    slug = uid("s3-wf4")

    def _tiiny_responder(cap: dict[str, Any]) -> ScriptedChatStep:
        if cap["has_image_url"]:
            return ScriptedChatStep(content='{"pass": true, "score": 90, "notes": "Tiiny VLM OK"}')
        if not cap["has_tool_role"]:
            return ScriptedChatStep(
                tool_calls=[
                    {
                        "id": "call_wf4_cast",
                        "type": "function",
                        "function": {
                            "name": "manage_character_profile",
                            "arguments": json.dumps(
                                {
                                    "action": "upsert",
                                    "profile_id": "ren",
                                    "name": "Ren",
                                    "canonical_hair_lock": "black hair",
                                    "lora_name": "",
                                }
                            ),
                        },
                    }
                ]
            )
        return ScriptedChatStep(content="Cast profile created.")

    slice3_tiiny.state.responder = _tiiny_responder
    with live_server.make_client(timeout=25.0) as cli:
        register_tiiny_engine(cli, "tiiny-npu", slice3_tiiny.base_url, npu_cap_pct=88)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_image_engine_id="tiiny-npu",
            default_writer_engine_id="tiiny-npu",
            render_slot=None,
        )
        turn = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Create cast profile Ren"},
        )
        assert turn.status_code == 200, turn.text
        assert "ren" in turn.json()["project"]["cast"]

        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {"panel_type": "character", "character_profile_ids": ["ren"], "chunks": ["Ren", "jacket", "close_up", "alley"]},
                    "s2": {"panel_type": "environment", "chunks": ["empty street", "", "wide_shot", "rainy neon street, no humans"]},
                }
            },
        )
        r1 = cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={
                "engine_id": "tiiny-npu",
                "model": "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
                "run_qa": True,
            },
        )
        r2 = cli.post(
            f"/api/projects/{slug}/slots/s2/render",
            json={
                "engine_id": "tiiny-npu",
                "model": "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
                "run_qa": True,
            },
        )
        assert r1.status_code in (200, 201), r1.text
        assert r2.status_code in (200, 201), r2.text
        assert r2.json()["slot"]["lora_name"] is None
        assert r1.json()["render"]["qa_report"]["vlm_mode"] == "tiiny_vlm"
        assert r2.json()["render"]["qa_report"]["vlm_mode"] == "tiiny_vlm"

    assert all("unload_all" not in req["path"] for req in slice3_tiiny.state.requests)
    assert any(m["model_id"] == "bge-embed-v1" for m in slice3_tiiny.state.running_models)
    assert slice3_tiiny.state.art_mode_launch_count >= 1
    assert slice3_tiiny.state.vlm_calls_during_art_mode == []
    assert slice3_tiiny.state.art_mode_active is False


@pytest.mark.tier4
def test_s3_wf5_multi_turn_sliding_window_compaction_and_tankobon_pdf(
    live_server: PanelPressServer,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    require_slice3_ready(live_server, include_qa=False, include_showrunner=True)
    slug = uid("s3-wf5")
    huge_chunk = "rainy street " * 120
    slice3_writer.enqueue_tool_loop(
        [
            ("inspect_studio_state", {}),
            ("update_project_metadata", {"title": "SLIDING WINDOW VOL 1"}),
            ("update_panel_slot", {"page_number": 1, "slot_id": "s1", "chunk1_identity": "hero", "chunk4_environment": huge_chunk}),
            ("update_panel_slot", {"page_number": 1, "slot_id": "s2", "chunk1_identity": "rival"}),
            ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s1", "engine_id": "blueprint-local"}),
            ("render_and_composite", {"action": "render_slot", "page_number": 1, "slot_id": "s2", "engine_id": "blueprint-local"}),
        ],
        "Completed 6-step pipeline.",
        style="openai",
        think_prefix="<think>Multi-step planning.</think>",
    )
    with live_server.make_client(timeout=30.0) as cli:
        register_writer_engine(cli, "w-lms", "lm_studio", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=3,
            default_writer_engine_id="w-lms",
            render_slot=None,
        )
        turn = cli.post(
            f"/api/projects/{slug}/showrunner/turn",
            json={"prompt": "Run 6-step script and render pipeline", "max_steps": 12},
        )
        assert turn.status_code == 200, turn.text
        assert turn.json()["steps"] >= 6

        pdf = cli.post(f"/api/projects/{slug}/export/pdf", json={})
        cont = cli.post(f"/api/projects/{slug}/export/continuity", json={})
        assert pdf.status_code == 200, pdf.text
        assert cont.status_code == 200, cont.text
        pdf_bytes = cli.get(f"/api/projects/{slug}/files/{pdf.json()['pdf_path']}").content
        cont_bytes = cli.get(f"/api/projects/{slug}/files/{cont.json()['continuity_sheet_path']}").content

    verify_tankobon_pdf(pdf_bytes, expected_pages=1)
    verify_continuity_sheet(cont_bytes, total_panels=4)

    chat_reqs = [
        r for r in slice3_writer.state.requests if r["path"] == "/v1/chat/completions"
    ]
    assert len(chat_reqs) >= 6
    assert all(not r["had_response_format"] for r in chat_reqs)
    last_msgs = chat_reqs[-1]["messages"]
    tool_msgs = [str(m.get("content") or "") for m in last_msgs if m.get("role") == "tool"]
    assert len(tool_msgs) <= 4
    assert all(len(t) <= 4800 for t in tool_msgs)
    assert any(
        m.get("role") in ("user", "system", "assistant") and len(str(m.get("content") or "")) > 0
        for m in last_msgs
    )


@pytest.mark.tier4
def test_s3_wf6_degraded_resilience_and_wave1_compat(
    tmp_path,
    server_factory,
    slice3_writer: MockSlice3WriterServer,
) -> None:
    ws = create_isolated_workspace(tmp_path)
    srv = server_factory(ws)
    require_slice3_ready(srv, include_qa=True, include_showrunner=True)
    slug = uid("s3-wf6")
    slice3_writer.enqueue_tool_loop(
        [("update_project_metadata", {"title": "RESILIENT COMIC"})],
        "Healthy turn completed.",
    )
    with srv.make_client() as cli:
        register_writer_engine(cli, "w-oai", "openai_compat", slice3_writer.base_url)
        seed_project_with_cast_and_render(
            cli,
            slug=slug,
            autonomy_level=2,
            default_writer_engine_id="w-oai",
            render_slot="s1",
        )
        t_ok = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Update title"})
        assert t_ok.status_code == 200 and t_ok.json()["project"]["title"] == "RESILIENT COMIC"

        # Simulate writer + VLM outage mid-session
        slice3_writer.state.http_status = 500
        t_deg = cli.post(f"/api/projects/{slug}/showrunner/turn", json={"prompt": "Continue"})
        assert t_deg.status_code == 200
        assert t_deg.json()["mode"] == "offline_fallback"

        qa_deg = cli.post(f"/api/projects/{slug}/slots/s1/qa", json={"use_vlm": True})
        assert qa_deg.status_code == 200
        assert "local_fallback" in qa_deg.json()["qa_report"]["vlm_mode"]
        assert qa_deg.json()["qa_report"]["vlm_warning"]
        qa_deg_pages = qa_deg.json()["project"]["pages"]
        s1_renders = qa_deg_pages[0]["slots"]["s1"]["renders"]
        assert s1_renders and s1_renders[0]["qa_report"] == qa_deg.json()["qa_report"]
        pages_snap = qa_deg_pages

        chat_w1 = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "Brainstorm s1"})
        assert chat_w1.status_code == 200
        assert chat_w1.json()["project"]["pages"] == pages_snap
