"""Unit & integration tests for Story Director upgrades: Worldbook, Author's Note, Story Options, Persona & Swipes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import panelpress.showrunner as sr
from panelpress.adapters.drawthings_client import compile_drawthings_prompt
from panelpress.app import create_app
from panelpress.mcp_server import PanelPressMCPServer, build_mcp_server_for_app
from panelpress.models import (
    ActionPlan,
    AuthorsNoteConfig,
    CastMember,
    ChatTurn,
    PlannedAction,
    ProjectState,
    WorldbookEntry,
)
from panelpress.showrunner import (
    _build_authors_note_directive,
    _build_story_context_block,
    build_worldbook_scan_text,
    extract_story_options,
    inject_authors_note_at_depth,
    select_triggered_worldbook_entries,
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
        "  - id: fake-writer\n"
        "    name: Fake Writer\n"
        "    role: writer\n"
        "    adapter: openai_compat\n"
        "    endpoint: http://127.0.0.1:9999/v1\n"
        "    default_model: fake-llm-35b\n"
        "    enabled: true\n",
        encoding="utf-8",
    )


class _ScriptedWriter:
    adapter_type = "openai_compat"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def probe(self, engine: Any) -> Any:
        from panelpress.adapters.base import EngineProbeResult

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            models=[engine.default_model or "fake-llm-35b"],
        )

    def chat(
        self,
        engine: Any,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        idx = len(self.calls)
        self.calls.append({"messages": messages, "kwargs": kwargs})
        content = self.responses[min(idx, len(self.responses) - 1)]
        return {
            "content": content,
            "model": engine.default_model or "fake-llm-35b",
            "mode": "openai_compat",
            "tool_calls": [],
            "reasoning": None,
        }


def _make_client(tmp_path: Path) -> tuple[TestClient, Any]:
    cfg_path = tmp_path / "studio.yaml"
    _write_clean_studio_yaml(cfg_path)
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app), app


def test_worldbook_matching_priority_and_budget() -> None:
    proj = ProjectState(
        slug="wb-match",
        title="WB Match",
        worldbook_max_chars=500,
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
        worldbook=[
            WorldbookEntry(
                id="wb_const",
                title="City Rule",
                category="world_rule",
                always_on=True,
                priority=10,
                content="Time is taxed by the Guild.",
            ),
            WorldbookEntry(
                id="wb_watch",
                title="Brass Watch",
                category="prop",
                keywords=["chronometer", "brass watch"],
                priority=90,
                content="Holds three stolen years.",
            ),
            WorldbookEntry(
                id="wb_disabled",
                title="Disabled Rule",
                category="world_rule",
                always_on=True,
                enabled=False,
                priority=100,
                content="Should never fire.",
            ),
            WorldbookEntry(
                id="wb_low",
                title="Long Filler",
                category="faction",
                keywords=["chronometer"],
                priority=5,
                content="X" * 480,
            ),
            WorldbookEntry(
                id="wb_word",
                title="Artisan",
                category="faction",
                keywords=["art"],
                priority=50,
                content="Whole-word only.",
            ),
        ],
    )
    # "heart" must NOT match keyword "art"
    scan_no_hit = build_worldbook_scan_text(proj, prompt="She held her heart steady.")
    matched_no_hit, _ = select_triggered_worldbook_entries(proj, scan_no_hit)
    assert [e.id for e in matched_no_hit] == ["wb_const"]

    # Multi-word phrase + priority + budget cap drops wb_low
    scan_hit = build_worldbook_scan_text(proj, prompt="She examined the brass watch closely.")
    matched_hit, used = select_triggered_worldbook_entries(proj, scan_hit)
    assert [e.id for e in matched_hit] == ["wb_const", "wb_watch"]
    assert used <= 500


def test_authors_note_depth_injection_is_jinja_safe() -> None:
    proj = ProjectState(
        slug="an-depth",
        title="AN Depth",
        writing_pacing="co_write",
        suggest_story_options=True,
        authors_note=AuthorsNoteConfig(
            content="Keep dialogue clipped and tense.",
            enabled=True,
            depth=1,
            plain_text_only=True,
        ),
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
    )
    directive = _build_authors_note_directive(proj, writing_pacing="co_write")
    assert "Keep dialogue clipped and tense." in directive
    assert "plain text only" in directive.lower()
    assert "<options>" in directive

    history = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Turn 2"},
    ]
    injected_d1 = inject_authors_note_at_depth(history, directive, depth=1)
    # Zero mid-conversation system roles
    assert [m["role"] for m in injected_d1] == ["system", "user", "assistant", "user"]
    # Depth 1 walks back from Turn 2 -> Reply 1 (assistant) -> nearest preceding user (Turn 1)
    assert "[Author's Note" in injected_d1[1]["content"]

    injected_d0 = inject_authors_note_at_depth(history, directive, depth=0)
    assert [m["role"] for m in injected_d0] == ["system", "user", "assistant", "user"]
    assert "[Author's Note" in injected_d0[-1]["content"]
    assert injected_d0[-1]["content"].startswith("Turn 2")


def test_extract_story_options_tag_and_fallback() -> None:
    raw = (
        "Elena slips into the rain-lit alley.\n\n"
        "<options>\n"
        "1. Follow the courier into the bell tower\n"
        "2. Inspect the watchmaker's ledger\n"
        "3. Confront the Guild warden directly\n"
        "</options>"
    )
    cleaned, opts = extract_story_options(raw, allow_fallback=False)
    assert "<options>" not in cleaned
    assert cleaned == "Elena slips into the rain-lit alley."
    assert len(opts) == 3
    assert opts[0] == "Follow the courier into the bell tower"

    fb_raw = (
        "The lobby falls quiet.\n\n"
        "Options:\n"
        "1. Slip behind the velvet curtain\n"
        "2. Bluff the receptionist\n"
    )
    fb_clean, fb_opts = extract_story_options(fb_raw, allow_fallback=True)
    assert fb_clean == "The lobby falls quiet."
    assert fb_opts == ["Slip behind the velvet curtain", "Bluff the receptionist"]


def test_persona_in_story_context_but_never_in_image_prompt() -> None:
    member = CastMember(
        id="elena",
        name="Elena Vance",
        canonical_hair_lock="dark chestnut bob",
        default_wardrobe="charcoal trench coat",
        archetype="Cynical horologist detective",
        personality="Secretly owes ten years to the Guild; fiercely loyal.",
        speech_style="Dry clipped sentences, avoids contractions under stress.",
        relationships="Distrusts the Clockmaker after the archive fire.",
    )
    proj = ProjectState(
        slug="persona-iso",
        title="Persona Isolation",
        cast={"elena": member},
        pages=[{"page_number": 1, "template_id": "turning_point_4panel"}],
    )
    story_ctx = _build_story_context_block(proj, active_page=1)
    assert "Cynical horologist detective" in story_ctx
    assert "Dry clipped sentences" in story_ctx
    assert "archive fire" in story_ctx

    pos_out, _ = compile_drawthings_prompt(
        positive="Elena Vance inspecting a gear in the rain",
        negative="",
        panel_type="character",
        model_name="flux_3_klein_q8p.ckpt",
        cast=proj.cast,
        character_profile_ids=["elena"],
        has_references=False,
    )
    assert "cynical horologist" not in pos_out.lower()
    assert "dry clipped" not in pos_out.lower()
    assert "archive fire" not in pos_out.lower()


def test_legacy_project_json_loads_with_defaults() -> None:
    legacy = {
        "schema_version": 1,
        "slug": "legacy-comic",
        "title": "Legacy",
        "pages": [{"page_number": 1, "template_id": "turning_point_4panel"}],
        "cast": {
            "hero": {
                "id": "hero",
                "name": "Hero",
                "canonical_hair_lock": "short black hair",
            }
        },
        "chat_history": [
            {"turn_id": "t1", "role": "user", "content": "Hi"},
            {"turn_id": "t2", "role": "assistant", "content": "Hello"},
        ],
    }
    proj = ProjectState.model_validate(legacy)
    assert proj.worldbook == []
    assert proj.worldbook_max_chars == 3000
    assert proj.authors_note.depth == 1
    assert proj.suggest_story_options is True
    assert proj.cast["hero"].archetype == ""
    assert proj.chat_history[1].swipes == []
    assert proj.chat_history[1].story_options == []


def test_swipe_endpoints_preview_and_applied_plan_409(tmp_path: Path) -> None:
    client, app = _make_client(tmp_path)
    writer = _ScriptedWriter(
        [
            "Take one brainstorm.\n<options>\n1. Option A\n2. Option B\n</options>",
            "Take two bolder brainstorm.\n<options>\n1. Option C\n2. Option D\n</options>",
        ]
    )
    app.state.engine_registry.register_writer_adapter("openai_compat", writer)

    create_resp = client.post(
        "/api/projects",
        json={
            "slug": "swipe-demo",
            "title": "Swipe Demo",
            "default_writer_engine_id": "fake-writer",
        },
    )
    assert create_resp.status_code == 201, create_resp.text

    # Patch worldbook & authors_note
    patch_resp = client.patch(
        "/api/projects/swipe-demo",
        json={
            "worldbook": [
                {
                    "id": "wb_guild",
                    "title": "Guild Law",
                    "category": "world_rule",
                    "keywords": ["guild", "chronometer"],
                    "always_on": False,
                    "enabled": True,
                    "priority": 80,
                    "content": "Every stolen minute incurs double interest.",
                }
            ],
            "authors_note": {
                "content": "No melodrama.",
                "enabled": True,
                "depth": 1,
                "plain_text_only": True,
            },
        },
    )
    assert patch_resp.status_code == 200, patch_resp.text

    # Preview trigger endpoint
    prev_resp = client.post(
        "/api/projects/swipe-demo/worldbook/preview",
        json={"prompt": "The guild seized the chronometer.", "page_number": 1},
    )
    assert prev_resp.status_code == 200, prev_resp.text
    assert prev_resp.json()["matched_ids"] == ["wb_guild"]

    # Send Turn 1
    t1_resp = client.post(
        "/api/projects/swipe-demo/showrunner/turn",
        json={"prompt": "Pitch a guild opening scene."},
    )
    assert t1_resp.status_code == 200, t1_resp.text
    t1_body = t1_resp.json()
    assert t1_body["story_options"] == ["Option A", "Option B"]
    assert t1_body["triggered_worldbook_ids"] == ["wb_guild"]
    thread_id = t1_body["thread_id"]
    turn_id = t1_body["turn"]["turn_id"]

    # Swipe Turn 1 -> creates Take 2/2 with bumped temperature (0.55)
    sw_resp = client.post(
        f"/api/projects/swipe-demo/chat/threads/{thread_id}/turns/{turn_id}/swipe",
        json={"active_page_number": 1},
    )
    assert sw_resp.status_code == 200, sw_resp.text
    sw_turn = sw_resp.json()["turn"]
    assert len(sw_turn["swipes"]) == 2
    assert sw_turn["active_swipe_index"] == 1
    assert sw_turn["content"] == "Take two bolder brainstorm."
    assert sw_turn["story_options"] == ["Option C", "Option D"]
    assert writer.calls[1]["kwargs"]["temperature"] > writer.calls[0]["kwargs"]["temperature"]

    # Switch back to Take 1/2 via PATCH without re-running writer
    calls_before = len(writer.calls)
    sel_resp = client.patch(
        f"/api/projects/swipe-demo/chat/threads/{thread_id}/turns/{turn_id}/swipe",
        json={"swipe_index": 0},
    )
    assert sel_resp.status_code == 200, sel_resp.text
    assert sel_resp.json()["turn"]["content"] == "Take one brainstorm."
    assert sel_resp.json()["turn"]["story_options"] == ["Option A", "Option B"]
    assert len(writer.calls) == calls_before

    # Out-of-range swipe index -> 422
    bad_idx = client.patch(
        f"/api/projects/swipe-demo/chat/threads/{thread_id}/turns/{turn_id}/swipe",
        json={"swipe_index": 9},
    )
    assert bad_idx.status_code == 422

    # Applied mutation plan on latest assistant turn -> 409 Conflict on swipe
    store = app.state.project_store
    applied_plan = ActionPlan(
        plan_id="plan_applied_1",
        summary="Applied edit",
        autonomy_level=4,
        actions=[
            PlannedAction(
                action_id="a1",
                kind="edit_metadata",
                summary="Rename title",
                tool_name="update_project_metadata",
                tool_args={"title": "Renamed"},
            )
        ],
        requires_approval=False,
        status="applied",
    )
    store.append_chat_turns(
        "swipe-demo",
        [
            ChatTurn(role="user", content="Rename comic"),
            ChatTurn(role="assistant", content="Done.", plan_id=applied_plan.plan_id),
        ],
        thread_id=thread_id,
        action_plan=applied_plan,
    )
    proj_after = store.get_project("swipe-demo")
    ast_turn_id = proj_after.chat_threads[0].messages[-1].turn_id
    conflict_resp = client.post(
        f"/api/projects/swipe-demo/chat/threads/{thread_id}/turns/{ast_turn_id}/swipe",
        json={},
    )
    assert conflict_resp.status_code == 409


def test_clone_next_chapter_and_manage_worldbook_tool_and_mcp(tmp_path: Path) -> None:
    client, app = _make_client(tmp_path)
    client.post("/api/projects", json={"slug": "series-ch1", "title": "Series"})
    store = app.state.project_store
    proj = store.get_project("series-ch1")

    # Test manage_worldbook staged execution directly
    res = sr._apply_state_mutation_in_place(
        proj,
        "manage_worldbook",
        {
            "action": "upsert",
            "title": "Fog Rule",
            "category": "tone",
            "keywords": ["fog", "harbor"],
            "always_on": False,
            "priority": 70,
            "content": "Fog muffles sound across the harbor.",
        },
        project_dir=store.project_dir("series-ch1"),
    )
    assert res["ok"] is True
    proj.authors_note = AuthorsNoteConfig(content="Keep scenes moody.", depth=2, plain_text_only=False)
    proj.worldbook_max_chars = 4500
    proj.suggest_story_options = False
    proj.cast["elena"] = CastMember(
        id="elena",
        name="Elena",
        canonical_hair_lock="brown bob",
        archetype="Sleuth",
    )
    store.save_project(proj)

    ch2 = store.clone_next_chapter("series-ch1", {"new_slug": "series-ch2"})
    assert len(ch2.worldbook) == 1
    assert ch2.worldbook[0].title == "Fog Rule"
    assert ch2.worldbook_max_chars == 4500
    assert ch2.authors_note.content == "Keep scenes moody."
    assert ch2.authors_note.depth == 2
    assert ch2.suggest_story_options is False
    assert ch2.cast["elena"].archetype == "Sleuth"

    # Verify MCP tools upsert_worldbook_entry, update_authors_note, and upsert_cast persona fields
    mcp: PanelPressMCPServer = build_mcp_server_for_app(app)

    async def _run_mcp() -> None:
        r_cast = await mcp.call_tool(
            "upsert_cast",
            {
                "slug": "series-ch2",
                "profile_id": "elena",
                "name": "Elena",
                "archetype": "Veteran Sleuth",
                "speech_style": "Crisp and wry",
            },
        )
        assert r_cast["isError"] is False
        r_wb = await mcp.call_tool(
            "upsert_worldbook_entry",
            {
                "slug": "series-ch2",
                "title": "Guild Seal",
                "keywords": ["seal"],
                "content": "Red wax marks Guild authority.",
            },
        )
        assert r_wb["isError"] is False
        r_an = await mcp.call_tool(
            "update_authors_note",
            {
                "slug": "series-ch2",
                "content": "Plain text replies.",
                "plain_text_only": True,
                "depth": 1,
                "suggest_story_options": True,
            },
        )
        assert r_an["isError"] is False

    asyncio.run(_run_mcp())
    final = store.get_project("series-ch2")
    assert final.cast["elena"].archetype == "Veteran Sleuth"
    assert final.cast["elena"].speech_style == "Crisp and wry"
    assert {e.title for e in final.worldbook} == {"Fog Rule", "Guild Seal"}
    assert final.authors_note.plain_text_only is True
    assert final.suggest_story_options is True
