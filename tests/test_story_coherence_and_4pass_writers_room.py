"""Tests for Any-Brain Director Story Coherence Gate, 4-Pass Writers' Room, Cold-Reader Audit, REST & MCP."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from panelpress.app import create_app
from panelpress.models import (
    Balloon,
    CastMember,
    Page,
    PageCausalBeat,
    ProjectState,
    SetupPayoffBeat,
    Slot,
    StorySpine,
)
from panelpress.script_lint import audit_story_coherence
from panelpress.showrunner import _build_story_context_block
from panelpress.writers_room import (
    build_cold_reader_script,
    plan_story_spine_and_beats_with_llm,
    rewrite_project_dialogue_with_llm,
    run_cold_reader_audit,
)


def _make_flawed_multi_page_project() -> ProjectState:
    cast = {
        "lyra": CastMember(
            id="lyra",
            name="Lyra Vance",
            canonical_hair_lock="short silver-white bob",
            sample_lines=["Hands off the brass.", "Four minutes past."],
            never_says=["syndicate"],
        ),
        "hale": CastMember(
            id="hale",
            name="Archon Hale",
            canonical_hair_lock="swept-back silver hair",
            sample_lines=["Four minutes buys a clean ledger."],
        ),
    }

    p1 = Page(
        page_number=1,
        template_id="establishing_5panel",
        scene_header="ACT I -- GRAND OBSERVATORY",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_type="environment",
                location_id="observatory",
                chunks=["Grand brass observatory dome at midnight, no humans", "", "", ""],
                balloons=[Balloon(speaker="Lyra Vance", text="Meridian's locked.")],  # speaker not in no-humans env!
            ),
            "s2": Slot(
                slot_id="s2",
                panel_type="character",
                location_id="observatory",
                character_profile_ids=["lyra"],
                chunks=["Lyra Vance examining broken brass gear", "", "", ""],
                balloons=[Balloon(speaker="Lyra Vance", text="Hands off the brass!")],  # parroted sample_line!
            ),
            "s3": Slot(
                slot_id="s3",
                panel_type="character",
                location_id="observatory",
                character_profile_ids=["hale"],
                chunks=["Archon Hale stepping through bronze doors", "", "", ""],
                balloons=[Balloon(speaker="Archon Hale", text="Four minutes buys a clean ledger.")],  # parroted!
            ),
            "s4": Slot(
                slot_id="s4",
                panel_type="character",
                location_id="observatory",
                character_profile_ids=["lyra"],
                chunks=["Lyra glaring", "", "", ""],
                balloons=[Balloon(speaker="Lyra Vance", text="Key's gone.")],
            ),
            "s5": Slot(
                slot_id="s5",
                panel_type="character",
                location_id="observatory",
                character_profile_ids=["hale"],
                chunks=["Hale turning away", "", "", ""],
                balloons=[Balloon(speaker="Archon Hale", text="Clean pull.")],
            ),
        },
    )
    p2 = Page(
        page_number=2,
        template_id="turning_point_4panel",
        scene_header="ACT II -- THE PENDULUM VAULT",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_type="character",
                location_id="pendulum_vault",  # abrupt jump from observatory with no bridge!
                character_profile_ids=["lyra"],
                chunks=["Lyra crouching inside glowing cyan vault", "", "", ""],
                balloons=[Balloon(speaker="Archon Hale", text="Too slow.")],  # Hale not in Lyra's solo slot!
            ),
            "s2": Slot(
                slot_id="s2",
                panel_type="character",
                location_id="pendulum_vault",
                character_profile_ids=["lyra"],
                chunks=["Lyra bracing the lever", "", "", ""],
                balloons=[Balloon(speaker="Lyra Vance", text="Key's gone.")],  # repeated line!
            ),
            "s3": Slot(
                slot_id="s3",
                panel_type="character",
                location_id="pendulum_vault",
                character_profile_ids=["hale"],
                chunks=["Hale raising brass cane", "", "", ""],
                balloons=[Balloon(speaker="Archon Hale", text="Don't slip.")],
            ),
            "s4": Slot(
                slot_id="s4",
                panel_type="environment",
                location_id="pendulum_vault",
                chunks=["Colossal pendulum shaft cracking", "", "", ""],
            ),
        },
    )
    p3 = Page(
        page_number=3,
        template_id="widescreen_3tier_cinema",
        scene_header="ACT III -- HARBOR BALCONY",
        slots={
            "s1": Slot(
                slot_id="s1",
                panel_type="environment",
                location_id="harbor_balcony",
                chunks=["Harbor dawn light breaking over dome", "", "", ""],
            ),
            "s2": Slot(
                slot_id="s2",
                panel_type="character",
                location_id="harbor_balcony",
                character_profile_ids=["lyra"],
                chunks=["Lyra standing on stone balcony", "", "", ""],
                balloons=[Balloon(speaker="Lyra Vance", text="Let it shear.")],
            ),
            "s3": Slot(
                slot_id="s3",
                panel_type="environment",
                location_id="harbor_balcony",
                chunks=["Floating spire emerging above clouds", "", "", ""],
            ),
        },
    )
    return ProjectState(
        slug="coherence-test",
        title="The Glass Observatory",
        synopsis="SECRET SYNOPSIS TEXT THAT COLD READER MUST NEVER SEE.",
        cast=cast,
        pages=[p1, p2, p3],
    )


def test_deterministic_story_coherence_catches_parrots_telegrams_mismatches_and_jumps() -> None:
    proj = _make_flawed_multi_page_project()
    report = audit_story_coherence(proj)
    assert report["passed"] is False
    assert report["coherence_score"] < 60
    codes = {iss["code"] for iss in report["issues"]}
    assert "sample_line_parroting" in codes
    assert "speaker_not_in_panel" in codes
    assert "cryptic_telegram_dialogue" in codes
    assert "thin_issue_narrative" in codes
    assert "unbridged_scene_jump" in codes
    assert "missing_story_spine" in codes
    assert "repeated_line_across_issue" in codes
    assert report["metrics"]["sample_line_parrots"] >= 2
    assert report["metrics"]["speaker_mismatches"] >= 2
    assert report["metrics"]["unbridged_jumps"] >= 1


def test_cold_reader_script_hides_synopsis_and_spine_and_handles_llm_audit() -> None:
    proj = _make_flawed_multi_page_project()
    proj.story_spine = StorySpine(
        premise="HIDDEN SPINE PREMISE",
        concrete_stakes="HIDDEN STAKES ABOUT HARBOR FLOODING",
    )
    blind = build_cold_reader_script(proj)
    assert "The Glass Observatory" in blind
    assert "SECRET SYNOPSIS TEXT" not in blind
    assert "HIDDEN SPINE PREMISE" not in blind
    assert "HIDDEN STAKES ABOUT HARBOR FLOODING" not in blind

    # Valid LLM Cold-Reader JSON
    def _mock_cr(_sys: str, _usr: str) -> str:
        return json.dumps(
            {
                "cold_reader_summary": "Lyra argues with Hale over a key, then suddenly appears in a vault.",
                "scores": {
                    "clarity_and_stakes": 8,
                    "causal_continuity": 9,
                    "character_motivation": 10,
                    "dialogue_naturalness": 11,
                    "setup_and_payoff": 10,
                },
                "confusions": ["Never explains what Hale wants or how Lyra got to the vault."],
                "panel_defects": [
                    {
                        "page_number": 2,
                        "slot_id": "s1",
                        "category": "continuity",
                        "issue": "Sudden jump to Pendulum Vault.",
                        "concrete_fix": "Add a brief caption or line explaining they dropped down the shaft.",
                    }
                ],
                "verdict": "Too cryptic to follow without a synopsis.",
            }
        )

    res = run_cold_reader_audit(proj, llm_call=_mock_cr)
    assert res["passed"] is False
    assert res["cold_reader"]["llm_score"] == 48
    assert res["combined_score"] < 65
    assert len(res["cold_reader"]["confusions"]) == 1

    # Malformed LLM JSON degrades gracefully instead of crashing
    bad_res = run_cold_reader_audit(proj, llm_call=lambda _s, _u: "not json at all")
    assert "error" in bad_res["cold_reader"]
    assert bad_res["deterministic"]["coherence_score"] == res["deterministic"]["coherence_score"]


def test_full_4pass_writers_room_with_spine_beats_page_by_page_and_cold_reader_loop() -> None:
    proj = _make_flawed_multi_page_project()
    orig_chunks_p1_s2 = list(proj.pages[0].slots["s2"].chunks)
    seen_stages: list[str] = []
    p3_user_prompts: list[str] = []
    cr_calls = 0

    def _mock_small_brain(sys_prompt: str, user_prompt: str) -> str:
        nonlocal cr_calls
        if "PASS 1" in sys_prompt:
            seen_stages.append("pass1")
            return json.dumps(
                {
                    "premise": "A frozen midnight eclipse traps harbor ships in darkness while Hale drains the clocktower vault.",
                    "concrete_stakes": "If the eclipse stays locked past midnight, the harbor tide locks jam and inbound ships wreck on the breakwater.",
                    "human_conflict": "Lyra built the master lock years ago and left Hale an emergency pin out of misplaced trust.",
                    "protagonist_goal": "Steal back the brass escapement key and restart the observatory meridian before ships crash.",
                    "protagonist_flaw": "Blames herself in silence instead of admitting she trusted Hale.",
                    "antagonist_logic": "Four dark minutes let his smuggler barges slip past harbor customs unseen.",
                    "antagonist_plan": "Jam the observatory gear with Lyra's own override pin to hold the harbor dark.",
                    "irreversible_turn": "Hale flees down into the Pendulum Vault with the escapement key.",
                    "climax_mechanism": "Lyra shears her own master pin in the vault so the pendulum falls free and breaks the eclipse.",
                    "ending_resonance": "Dawn breaks over the harbor, revealing a twin spire turning above the clouds.",
                    "setup_payoff_chain": [
                        {
                            "element": "Lyra's override pin",
                            "setup_page": 1,
                            "payoff_page": 2,
                            "how": "Lyra shears the same pin she built to free the pendulum.",
                        }
                    ],
                }
            )
        if "PASS 2" in sys_prompt:
            seen_stages.append("pass2")
            return json.dumps(
                {
                    "pages": [
                        {
                            "page_number": 1,
                            "scene_location": "Grand Observatory",
                            "entering_from": "Opening beat at midnight",
                            "page_goal": "Establish the stalled eclipse, ships in danger, and Hale stealing the key.",
                            "conflict_turn": "Hale admits he used Lyra's override pin to hide his smugglers.",
                            "exiting_to": "Hale retreats toward the lower Pendulum Vault hatch.",
                            "slot_beats": {
                                "s1": {"silent": False, "dramatic_function": "establish", "must_convey": "Midnight eclipse stalled over harbor"},
                                "s4": {"silent": True, "dramatic_function": "silent_reaction"},
                            },
                        },
                        {
                            "page_number": 2,
                            "scene_location": "Pendulum Vault",
                            "entering_from": "Lyra drops down the service shaft after Hale",
                            "page_goal": "Confront Hale in the vault and shear the pin to break the freeze.",
                            "conflict_turn": "Lyra sacrifices her own lock mechanism to save the harbor.",
                            "exiting_to": "The meridian restarts and dawn breaks over the harbor.",
                            "slot_beats": {
                                "s4": {"silent": True, "dramatic_function": "climax"},
                            },
                        },
                        {
                            "page_number": 3,
                            "scene_location": "Harbor Balcony",
                            "entering_from": "Climbing out onto the balcony at dawn",
                            "page_goal": "Confirm harbor ships are safe and reveal the floating twin spire.",
                            "conflict_turn": "A second spire is still turning above the clouds.",
                            "exiting_to": "Sequel hook for Issue #02",
                            "slot_beats": {
                                "s1": {"silent": True, "dramatic_function": "breathe"},
                                "s3": {"silent": True, "dramatic_function": "payoff"},
                            },
                        },
                    ]
                }
            )
        if "FOCUSED SINGLE-PAGE MODE" in sys_prompt:
            seen_stages.append("pass3_page")
            p3_user_prompts.append(user_prompt)
            if '"page_number": 1' in user_prompt:
                return json.dumps(
                    {
                        "page_number": 1,
                        "dynamic_gutter_crossing": True,
                        "slots": {
                            "s1": {
                                "balloons": [],
                                "captions": [{"text": "Midnight over the harbor. The eclipse refuses to pass."}],
                            },
                            "s2": {
                                "balloons": [
                                    {"speaker": "Lyra Vance", "text": "The main gear is jammed solid. Harbor ships are sailing blind."}
                                ],
                                "captions": [],
                            },
                            "s3": {
                                "balloons": [
                                    {"speaker": "Archon Hale", "text": "Your own override pin held it shut while my barges slipped past customs."}
                                ],
                                "captions": [],
                                "breakout_edges": ["top"],
                            },
                            "s4": {"balloons": [], "captions": []},
                            "s5": {
                                "balloons": [
                                    {"speaker": "Archon Hale", "text": "Try catching me down in the Pendulum Vault before the rocks take them."}
                                ],
                                "captions": [],
                            },
                        },
                    }
                )
            if '"page_number": 2' in user_prompt:
                return json.dumps(
                    {
                        "page_number": 2,
                        "dynamic_gutter_crossing": True,
                        "slots": {
                            "s1": {
                                "balloons": [
                                    {"speaker": "Lyra Vance", "text": "I followed you down the vault shaft, Hale. Drop the escapement key now."}
                                ],
                                "captions": [{"text": "Beneath the dome -- the Pendulum Vault."}],
                            },
                            "s2": {
                                "balloons": [
                                    {"speaker": "Lyra Vance", "text": "If you will not unlock it, I will shear my own master pin."}
                                ],
                                "captions": [],
                            },
                            "s3": {
                                "balloons": [
                                    {"speaker": "Archon Hale", "text": "Are you mad? Breaking that housing will bring the whole spire down on us!"}
                                ],
                                "captions": [],
                            },
                            "s4": {"balloons": [], "captions": []},
                        },
                    }
                )
            return json.dumps(
                {
                    "page_number": 3,
                    "dynamic_gutter_crossing": True,
                    "slots": {
                        "s1": {"balloons": [], "captions": []},
                        "s2": {
                            "balloons": [
                                {"speaker": "Lyra Vance", "text": "Out on the balcony, dawn finally reached the harbor. Wait -- look above the clouds."}
                            ],
                            "captions": [],
                        },
                        "s3": {"balloons": [], "captions": []},
                    },
                }
            )
        if "PASS 4" in sys_prompt:
            seen_stages.append("pass4_editor")
            return json.dumps(
                {
                    "pages": [
                        {
                            "page_number": 3,
                            "dynamic_gutter_crossing": True,
                            "slots": {
                                "s1": {"balloons": [], "captions": []},
                                "s2": {
                                    "balloons": [
                                        {"speaker": "Lyra Vance", "text": "Dawn reached the harbor balcony -- wait, look above the clouds."}
                                    ],
                                    "captions": [],
                                },
                                "s3": {"balloons": [], "captions": []},
                            },
                        }
                    ]
                }
            )
        if "COLD-READER BLIND TABLE READ" in sys_prompt:
            cr_calls += 1
            seen_stages.append(f"cold_reader_{cr_calls}")
            return json.dumps(
                {
                    "cold_reader_summary": "Hale used Lyra's override pin to stall the eclipse and sneak smuggler barges past harbor customs; Lyra chased him into the Pendulum Vault and sheared her own pin to save the ships, revealing a floating spire at dawn.",
                    "scores": {
                        "clarity_and_stakes": 19,
                        "causal_continuity": 18,
                        "character_motivation": 18,
                        "dialogue_naturalness": 17,
                        "setup_and_payoff": 18,
                    },
                    "confusions": [],
                    "panel_defects": [],
                    "verdict": "Clear stakes, natural exchanges, and smooth location bridges.",
                }
            )
        raise AssertionError(f"Unexpected prompt stage: {sys_prompt[:120]}")

    res = rewrite_project_dialogue_with_llm(
        proj,
        llm_call=_mock_small_brain,
        max_editor_passes=2,
        pipeline_mode="full_4pass",
        run_cold_reader=True,
    )
    assert res["pipeline_mode"] == "full_4pass"
    assert "pass1" in seen_stages
    assert "pass2" in seen_stages
    assert "pass4_editor" in seen_stages
    assert seen_stages.count("pass3_page") == 3
    # Page 2's Pass 3 prompt received Page 1's spoken carry-over!
    assert "Pendulum Vault" in p3_user_prompts[1]
    assert res["after"]["passed"] is True
    assert res["coherence_after"]["passed"] is True
    assert res["coherence_after"]["coherence_score"] >= 85
    assert res["cold_reader_after"]["passed"] is True
    assert res["cold_reader_after"]["combined_score"] >= 85
    # Durable Story Spine & Causal Beats persisted on project, and artwork chunks preserved!
    assert proj.story_spine is not None
    assert "harbor" in proj.story_spine.concrete_stakes.lower()
    assert len(proj.page_beats) == 3
    assert proj.pages[0].slots["s2"].chunks == orig_chunks_p1_s2

    # Built-in Showrunner context block injects locked Story Spine + Causal Page Beats + DO_NOT_COPY label
    ctx = _build_story_context_block(proj, active_page=1)
    assert "Locked Story Spine:" in ctx
    assert "Causal Page Beats:" in ctx
    assert "tone_examples_DO_NOT_COPY=" in ctx

    # Pass 3 & Pass 4 prompts omit sample_lines to prevent small-brain catchphrase parroting
    from panelpress.writers_room import build_writers_room_prompts, deterministic_line_editor

    p_map = build_writers_room_prompts(proj)
    assert "Four minutes buys a clean ledger." not in p_map["pass3_dialogue"]
    assert "Four minutes buys a clean ledger." not in p_map["pass4_line_editor"]

    # Deterministic line editor strips redundant captions that duplicate slot SFX (e.g. CAP: CRACK!)
    from panelpress.models import Caption, SfxItem

    proj.pages[0].slots["s4"].sfx = [SfxItem(text="CRACK!")]
    proj.pages[0].slots["s4"].captions = [Caption(text="CRACK!")]
    proj.pages[0].slots["s4"].balloons = [Balloon(speaker="Narration", text="Dawn breaks over the harbor.")]
    deterministic_line_editor(proj)
    assert len(proj.pages[0].slots["s4"].captions) == 1
    assert proj.pages[0].slots["s4"].captions[0].text == "Dawn breaks over the harbor."
    assert proj.pages[0].slots["s4"].balloons == []

    # Small-brain single-page JSON normalizer handles bare slot maps and nested {"page": ...}
    from panelpress.writers_room import _coerce_page_payload, apply_dialogue_rewrite_payload

    bare = _coerce_page_payload({"s1": {"balloons": [], "captions": []}}, default_page_number=3)
    assert bare is not None and bare["page_number"] == 3 and "s1" in bare["slots"]
    nested = _coerce_page_payload({"page": {"slots": {"s2": {"balloons": []}}}}, default_page_number=4)
    assert nested is not None and nested["page_number"] == 4 and "s2" in nested["slots"]

    # Cast IDs in balloon.speaker automatically resolve to canonical display names
    apply_dialogue_rewrite_payload(
        proj,
        {
            "page_number": 1,
            "slots": {
                "s2": {
                    "balloons": [{"speaker": "lyra", "text": "The harbor tide locks are still jammed."}],
                    "captions": [],
                }
            },
        },
    )
    assert proj.pages[0].slots["s2"].balloons[0].speaker == "Lyra Vance"


def test_rest_and_mcp_plan_story_spine_and_audit_story_coherence(tmp_path: Path) -> None:
    studio_yaml = tmp_path / "studio.yaml"
    studio_yaml.write_text(
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: local-brain\n"
        "    name: Local Small Brain\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: qwen-small-mock\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=studio_yaml,
        local_config_path=tmp_path / "studio.local.yaml",
    )

    class _MockBrain:
        adapter_type = "lm_studio"

        def chat(self, engine: Any, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            sys_m = messages[0]["content"]
            if "PASS 1" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "premise": "A clockmaker stops a rigged eclipse.",
                            "concrete_stakes": "Ships will crash in the darkened harbor.",
                            "human_conflict": "She built the lock he is abusing.",
                            "protagonist_goal": "Break the freeze before midnight.",
                            "antagonist_plan": "Hold the harbor dark to smuggle contraband.",
                            "climax_mechanism": "Shear the master override pin.",
                        }
                    ),
                }
            if "PASS 2" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "pages": [
                                {
                                    "page_number": 1,
                                    "scene_location": "Observatory",
                                    "entering_from": "Opening",
                                    "page_goal": "Establish stalled eclipse",
                                    "conflict_turn": "Hale reveals pin",
                                    "exiting_to": "Chase to vault",
                                }
                            ]
                        }
                    ),
                }
            return {
                "mode": "lm_studio",
                "model": "qwen-small-mock",
                "content": json.dumps(
                    {
                        "cold_reader_summary": "A clear single-page scene at the observatory.",
                        "scores": {
                            "clarity_and_stakes": 17,
                            "causal_continuity": 17,
                            "character_motivation": 16,
                            "dialogue_naturalness": 17,
                            "setup_and_payoff": 16,
                        },
                        "confusions": [],
                        "panel_defects": [],
                        "verdict": "Clear and grounded.",
                    }
                ),
            }

    app.state.engine_registry.register_writer_adapter("lm_studio", _MockBrain())
    client = TestClient(app)

    assert (
        client.post(
            "/api/projects",
            json={"slug": "story-api", "title": "Story API Test", "page_count": 1, "default_writer_engine_id": "local-brain"},
        ).status_code
        == 201
    )

    # 1. REST POST /writers-room/spine synthesizes and saves StorySpine + PageCausalBeat
    sp_resp = client.post("/api/projects/story-api/writers-room/spine", json={"generate_with_llm": True})
    assert sp_resp.status_code == 200
    sp_data = sp_resp.json()
    assert sp_data["generated_by_llm"] is True
    assert "harbor" in sp_data["story_spine"]["concrete_stakes"].lower()
    assert len(sp_data["page_beats"]) == 1

    # 2. REST GET /writers-room/story-audit returns deterministic coherence + persisted spine
    get_resp = client.get("/api/projects/story-api/writers-room/story-audit")
    assert get_resp.status_code == 200
    get_data = get_resp.json()
    assert get_data["used_llm"] is False
    assert get_data["deterministic"]["metrics"]["has_story_spine"] is True
    assert get_data["story_spine"]["concrete_stakes"] == "Ships will crash in the darkened harbor."

    # 3. REST POST /writers-room/story-audit runs Cold-Reader Blind Table Read & persists
    post_resp = client.post(
        "/api/projects/story-api/writers-room/story-audit",
        json={"use_llm": True, "save": True},
    )
    assert post_resp.status_code == 200
    post_data = post_resp.json()
    assert post_data["used_llm"] is True
    assert post_data["cold_reader"]["llm_score"] == 83
    assert post_data["passed"] is True

    # 4. MCP tools/call for plan_story_spine & audit_story_coherence
    init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
    sid = init.headers.get("Mcp-Session-Id")
    headers = {"Mcp-Session-Id": sid} if sid else {}

    mcp_spine = client.post(
        "/mcp",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "plan_story_spine",
                "arguments": {
                    "slug": "story-api",
                    "generate_with_llm": False,
                    "spine": {
                        "premise": "Explicit spine via MCP",
                        "concrete_stakes": "Harbor ships wreck if eclipse persists.",
                    },
                    "page_beats": [
                        {
                            "page_number": 1,
                            "scene_location": "Dome",
                            "entering_from": "Opening",
                            "page_goal": "Introduce conflict",
                        }
                    ],
                },
            },
        },
    )
    assert mcp_spine.status_code == 200
    mcp_spine_payload = json.loads(mcp_spine.json()["result"]["content"][0]["text"])
    assert mcp_spine_payload["story_spine"]["premise"] == "Explicit spine via MCP"

    mcp_audit = client.post(
        "/mcp",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "audit_story_coherence",
                "arguments": {"slug": "story-api", "use_llm": True},
            },
        },
    )
    assert mcp_audit.status_code == 200
    mcp_audit_payload = json.loads(mcp_audit.json()["result"]["content"][0]["text"])
    assert mcp_audit_payload["used_llm"] is True
    assert mcp_audit_payload["cold_reader"]["llm_score"] == 83

    # 5. Direct helper plan_story_spine_and_beats_with_llm on explicit seed_spine
    proj_direct = _make_flawed_multi_page_project()
    direct_res = plan_story_spine_and_beats_with_llm(
        proj_direct,
        llm_call=lambda _s, _u: json.dumps(
            {
                "pages": [
                    {
                        "page_number": 1,
                        "scene_location": "Observatory",
                        "entering_from": "Start",
                        "page_goal": "Show crisis",
                    }
                ]
            }
        ),
        seed_spine=StorySpine(
            premise="Seeded premise",
            concrete_stakes="Harbor in danger",
            setup_payoff_chain=[SetupPayoffBeat(element="override pin", setup_page=1, payoff_page=2, how="sheared")],
        ),
    )
    assert direct_res["story_spine"]["premise"] == "Seeded premise"
    assert len(direct_res["page_beats"]) == 1
    assert isinstance(proj_direct.page_beats[0], PageCausalBeat)


def test_get_story_audit_combines_persisted_cold_reader_score_consistently(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)
    assert client.post("/api/projects", json={"slug": "cr-sync", "title": "CR Sync", "page_count": 1}).status_code == 201

    # Persist a failing Cold-Reader audit (llm_score=72 < 75) on a project whose deterministic score is 100
    proj = app.state.project_store.get_project("cr-sync")
    proj.latest_story_audit = {
        "cold_reader": {
            "cold_reader_summary": "Motivation is unclear.",
            "llm_score": 72,
            "passed": False,
            "confusions": ["Villain motive unclear."],
        }
    }
    app.state.project_store.save_project(proj)

    resp = client.get("/api/projects/cr-sync/writers-room/story-audit")
    assert resp.status_code == 200
    data = resp.json()
    assert data["deterministic"]["coherence_score"] == 100
    assert data["cold_reader"]["llm_score"] == 72
    # 0.45 * 100 + 0.55 * 72 = 84.6 -> 85, and passed MUST be False since llm_score < 75
    assert data["combined_score"] == 85
    assert data["passed"] is False


def test_writers_room_persists_cold_reader_when_pass3_clean_and_zero_editor_passes() -> None:
    proj = _make_flawed_multi_page_project()
    proj.story_spine = StorySpine(
        premise="Clockmaker breaks rigged eclipse",
        concrete_stakes="Ships wreck in harbor darkness if eclipse persists.",
    )
    proj.page_beats = [
        PageCausalBeat(page_number=1, scene_location="Observatory", entering_from="Start", page_goal="Show jam"),
        PageCausalBeat(page_number=2, scene_location="Vault", entering_from="Shaft", page_goal="Shear pin"),
        PageCausalBeat(page_number=3, scene_location="Balcony", entering_from="Stairs", page_goal="Dawn hook"),
    ]

    def _clean_brain(sys_prompt: str, user_prompt: str) -> str:
        if "COLD-READER BLIND TABLE READ" in sys_prompt:
            return json.dumps(
                {
                    "cold_reader_summary": "Clear story from start to finish.",
                    "scores": {
                        "clarity_and_stakes": 18,
                        "causal_continuity": 18,
                        "character_motivation": 18,
                        "dialogue_naturalness": 18,
                        "setup_and_payoff": 18,
                    },
                    "confusions": [],
                    "panel_defects": [],
                    "verdict": "Passes on first try.",
                }
            )
        if '"page_number": 1' in user_prompt:
            return json.dumps(
                {
                    "page_number": 1,
                    "slots": {
                        "s1": {"balloons": [], "captions": [{"text": "Midnight at the stalled observatory dome."}]},
                        "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Why jam the main gear while ships sail blind?"}], "captions": []},
                        "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Your override pin keeps customs blind until my barges pass."}], "captions": []},
                        "s4": {"balloons": [], "captions": []},
                        "s5": {"balloons": [{"speaker": "Archon Hale", "text": "Follow me down to the vault before the tide locks fail."}], "captions": []},
                    },
                }
            )
        if '"page_number": 2' in user_prompt:
            return json.dumps(
                {
                    "page_number": 2,
                    "slots": {
                        "s1": {"balloons": [{"speaker": "Lyra Vance", "text": "I followed you down the vault shaft, Hale. Drop it."}], "captions": [{"text": "Below the dome -- Pendulum Vault."}]},
                        "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Then I will shear my own master pin right now."}], "captions": []},
                        "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Breaking that housing will collapse the whole tower on us!"}], "captions": []},
                        "s4": {"balloons": [], "captions": []},
                    },
                }
            )
        return json.dumps(
            {
                "page_number": 3,
                "slots": {
                    "s1": {"balloons": [], "captions": []},
                    "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Out on the harbor balcony, dawn reached the ships."}], "captions": []},
                    "s3": {"balloons": [], "captions": []},
                },
            }
        )

    res = rewrite_project_dialogue_with_llm(
        proj,
        llm_call=_clean_brain,
        max_editor_passes=2,
        pipeline_mode="full_4pass",
        run_cold_reader=True,
    )
    assert res["editor_passes_run"] == 0
    assert res["cold_reader_after"] is not None
    assert proj.latest_story_audit is not None
    assert proj.latest_story_audit["cold_reader"]["llm_score"] == 90


def test_small_brain_adversarial_json_wrong_page_number_types_and_silent_wipe_retry() -> None:
    cover = Page(
        page_number=1,
        template_id="front_cover_hero",
        scene_header="COVER",
        slots={
            "s1": Slot(slot_id="s1", panel_type="environment", chunks=["Cover poster", "", "", ""]),
            "s2": Slot(slot_id="s2", panel_type="environment", chunks=["Cover inset", "", "", ""]),
        },
    )
    base = _make_flawed_multi_page_project()
    p2 = base.pages[0].model_copy(deep=True)
    p2.page_number = 2
    p3 = base.pages[1].model_copy(deep=True)
    p3.page_number = 3
    proj = ProjectState(
        slug="small-brain-chaos",
        title="Chaos Test",
        cast=base.cast,
        pages=[cover, p2, p3],
        story_spine=StorySpine(premise="Test", concrete_stakes="Ships wreck if gear stays jammed."),
        page_beats=[
            PageCausalBeat(page_number=2, scene_location="Observatory", entering_from="Open", page_goal="Jam"),
            PageCausalBeat(page_number=3, scene_location="Vault", entering_from="Shaft", page_goal="Resolve"),
        ],
    )
    p2_attempts = 0

    def _messy_small_brain(sys_prompt: str, user_prompt: str) -> str:
        nonlocal p2_attempts
        if '"page_number": 2' in user_prompt:
            p2_attempts += 1
            if p2_attempts == 1:
                # Attempt 1: silent wipe across all slots on a speaking page -> MUST retry!
                return json.dumps({"page_number": 2, "slots": {"s1": {"balloons": [], "captions": []}, "s2": {"balloons": [], "captions": []}}})
            # Attempt 2: wrong page_number (1 = cover!), uppercase S1/S2, string captions, non-float breakout_strength, invalid style
            return json.dumps(
                {
                    "page_number": 1,
                    "slots": {
                        "S1": {"balloons": [], "captions": ["Midnight inside the stalled dome."]},
                        "S2": {
                            "balloons": [{"speaker": "lyra", "style": "yell", "text": "The main gear is jammed and ships are sailing blind."}],
                            "captions": [],
                            "breakout_edges": ["top"],
                            "breakout_strength": "high",
                        },
                        "S3": {"balloons": [{"speaker": "hale", "text": "Your override pin keeps the harbor dark for my barges."}], "captions": []},
                        "S4": {"balloons": [], "captions": []},
                        "S5": {"balloons": [], "captions": []},
                    },
                }
            )
        # Page 3: string "Page 3" page_number and bare slot map
        return json.dumps(
            {
                "page_number": "Page 3",
                "S1": {
                    "balloons": [{"speaker": "Lyra Vance", "text": "I followed you down the vault shaft to break the pin."}],
                    "captions": ["Below the dome -- Pendulum Vault."],
                },
                "S2": {"balloons": [{"speaker": "Lyra Vance", "text": "Shearing the master pin frees the meridian before dawn."}], "captions": []},
                "S3": {"balloons": [{"speaker": "Archon Hale", "text": "That will bring the whole brass spire down around us!"}], "captions": []},
                "S4": {"balloons": [], "captions": []},
            }
        )

    res = rewrite_project_dialogue_with_llm(
        proj,
        llm_call=_messy_small_brain,
        max_editor_passes=0,
        pipeline_mode="full_4pass",
        run_cold_reader=False,
    )
    assert p2_attempts == 2  # silent-wipe retry fired!
    # Cover Page 1 MUST remain untouched (never corrupted by small brain's wrong page_number=1)
    assert proj.pages[0].slots["s1"].balloons == []
    assert proj.pages[0].slots["s1"].captions == []
    # Page 2 got retried content with normalized types & canonical speaker names
    assert proj.pages[1].slots["s1"].captions[0].text == "Midnight inside the stalled dome."
    assert proj.pages[1].slots["s2"].balloons[0].speaker == "Lyra Vance"
    assert proj.pages[1].slots["s2"].balloons[0].style == "speech"
    assert proj.pages[1].slots["s2"].breakout_strength == 0.72
    # Page 3 parsed "Page 3" cleanly
    assert proj.pages[2].slots["s1"].captions[0].text == "Below the dome -- Pendulum Vault."
    assert res["updated_slots"] >= 6


def test_pass4_regression_guard_rolls_back_degraded_small_brain_edit() -> None:
    proj = _make_flawed_multi_page_project()
    proj.story_spine = StorySpine(premise="Test", concrete_stakes="Harbor ships wreck in darkness.")
    proj.page_beats = [
        PageCausalBeat(page_number=1, scene_location="Observatory", entering_from="Open", page_goal="Jam"),
        PageCausalBeat(page_number=2, scene_location="Vault", entering_from="Shaft", page_goal="Resolve"),
        PageCausalBeat(page_number=3, scene_location="Balcony", entering_from="Stairs", page_goal="Hook"),
    ]

    def _pass4_saboteur(sys_prompt: str, user_prompt: str) -> str:
        if "PASS 4" in sys_prompt:
            # Small brain sabotages Pass 4 by wiping every slot to empty
            return json.dumps(
                {
                    "pages": [
                        {"page_number": 1, "slots": {f"s{i}": {"balloons": [], "captions": []} for i in range(1, 6)}},
                        {"page_number": 2, "slots": {f"s{i}": {"balloons": [], "captions": []} for i in range(1, 5)}},
                        {"page_number": 3, "slots": {f"s{i}": {"balloons": [], "captions": []} for i in range(1, 4)}},
                    ]
                }
            )
        # Pass 3 writes a solid draft with one intentional slight overlong line (15 words) to trigger Pass 4
        if '"page_number": 1' in user_prompt:
            return json.dumps(
                {
                    "page_number": 1,
                    "slots": {
                        "s1": {"balloons": [], "captions": [{"text": "Midnight over the stalled dome."}]},
                        "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "The main gear is completely jammed solid and all the inbound harbor ships are sailing totally blind right now."}], "captions": []},
                        "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Your override pin keeps customs blind while my barges pass."}], "captions": []},
                        "s4": {"balloons": [], "captions": []},
                        "s5": {"balloons": [], "captions": []},
                    },
                }
            )
        if '"page_number": 2' in user_prompt:
            return json.dumps(
                {
                    "page_number": 2,
                    "slots": {
                        "s1": {"balloons": [{"speaker": "Lyra Vance", "text": "I followed you down the vault shaft to unlock it."}], "captions": [{"text": "Pendulum Vault below."}]},
                        "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "I will shear my own master pin to free it."}], "captions": []},
                        "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Breaking that housing brings the spire down on us!"}], "captions": []},
                        "s4": {"balloons": [], "captions": []},
                    },
                }
            )
        return json.dumps(
            {
                "page_number": 3,
                "slots": {
                    "s1": {"balloons": [], "captions": []},
                    "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Out on the harbor balcony, dawn reached the ships."}], "captions": []},
                    "s3": {"balloons": [], "captions": []},
                },
            }
        )

    res = rewrite_project_dialogue_with_llm(
        proj,
        llm_call=_pass4_saboteur,
        max_editor_passes=2,
        pipeline_mode="full_4pass",
        run_cold_reader=False,
    )
    assert "pass4_editor_1_rolled_back" in res["passes_executed"]
    # Good Pass 3 dialogue was preserved instead of wiped!
    assert res["after"]["balloon_count"] >= 5
    assert "override pin" in proj.pages[0].slots["s3"].balloons[0].text.lower()


def test_coherence_edge_cases_short_name_boundary_empty_cover_and_wordless_mime() -> None:
    # 1. Short cast name "Ed" must NOT false-match substring "red" in visual chunks
    short_proj = ProjectState(
        slug="short-name",
        title="Short Name Test",
        cast={
            "ed": CastMember(id="ed", name="Ed", canonical_hair_lock="brown crew cut"),
            "lyra": CastMember(id="lyra", name="Lyra Vance", canonical_hair_lock="silver bob"),
        },
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_type="character",
                        character_profile_ids=["lyra"],
                        chunks=["Lyra standing beside a red brick wall at dusk", "", "", ""],
                        balloons=[Balloon(speaker="Ed", text="Watch the red door behind you right now.")],
                    ),
                },
            )
        ],
    )
    short_rep = audit_story_coherence(short_proj)
    assert any(iss["code"] == "speaker_not_in_panel" for iss in short_rep["issues"])

    # 2. Defensive 0-page (model_construct) & cover-only project do not crash
    empty_rep = audit_story_coherence(ProjectState.model_construct(slug="empty", title="Empty", cast={}, pages=[]))
    assert empty_rep["passed"] is True
    assert empty_rep["coherence_score"] == 100

    cover_only = ProjectState(
        slug="cover-only",
        title="Cover Only",
        pages=[
            Page(
                page_number=1,
                template_id="front_cover_hero",
                slots={
                    "s1": Slot(slot_id="s1", chunks=["Hero", "", "", ""]),
                    "s2": Slot(slot_id="s2", chunks=["Inset", "", "", ""]),
                },
            )
        ],
    )
    assert audit_story_coherence(cover_only)["passed"] is True

    # 3. 3-page wordless mime comic with locked spine does NOT trigger cryptic_telegram or thin_issue_narrative
    mime_proj = ProjectState(
        slug="mime-comic",
        title="Silent Journey",
        story_spine=StorySpine(premise="A silent walk home.", concrete_stakes="Reach shelter before storm."),
        pages=[
            Page(page_number=i, template_id="full_bleed_splash_1panel", slots={"s1": Slot(slot_id="s1", chunks=["Rain falls", "", "", ""])})
            for i in (1, 2, 3)
        ],
    )
    mime_rep = audit_story_coherence(mime_proj)
    mime_codes = {iss["code"] for iss in mime_rep["issues"]}
    assert "cryptic_telegram_dialogue" not in mime_codes
    assert "thin_issue_narrative" not in mime_codes
    assert mime_rep["passed"] is True


def test_spine_preserves_explicit_beats_and_rewrite_async_mode_completes(tmp_path: Path) -> None:
    import time

    studio_yaml = tmp_path / "studio.yaml"
    studio_yaml.write_text(
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: local-brain\n"
        "    name: Local Brain\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: qwen-small-mock\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=studio_yaml,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    pass2_calls = 0

    class _AsyncBrain:
        adapter_type = "lm_studio"

        def chat(self, engine: Any, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            nonlocal pass2_calls
            sys_m = messages[0]["content"]
            if "PASS 1" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "premise": "Async spine premise",
                            "concrete_stakes": "Harbor ships wreck without the beacon.",
                        }
                    ),
                }
            if "PASS 2" in sys_m:
                pass2_calls += 1
                return {"mode": "lm_studio", "model": "qwen-small-mock", "content": json.dumps({"pages": []})}
            if "COLD-READER BLIND TABLE READ" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "cold_reader_summary": "Clear single-page test.",
                            "scores": {
                                "clarity_and_stakes": 18,
                                "causal_continuity": 18,
                                "character_motivation": 18,
                                "dialogue_naturalness": 18,
                                "setup_and_payoff": 18,
                            },
                            "confusions": [],
                            "panel_defects": [],
                            "verdict": "Great.",
                        }
                    ),
                }
            return {
                "mode": "lm_studio",
                "model": "qwen-small-mock",
                "content": json.dumps(
                    {
                        "pages": [
                            {
                                "page_number": 1,
                                "dynamic_gutter_crossing": True,
                                "slots": {
                                    "s1": {
                                        "balloons": [{"speaker": "Hero", "text": "Light the harbor beacon before the incoming ships hit the rocks."}],
                                        "captions": [],
                                    }
                                },
                            }
                        ]
                    }
                ),
            }

    app.state.engine_registry.register_writer_adapter("lm_studio", _AsyncBrain())
    client = TestClient(app)
    assert (
        client.post(
            "/api/projects",
            json={"slug": "async-wr", "title": "Async WR", "page_count": 1, "default_writer_engine_id": "local-brain"},
        ).status_code
        == 201
    )

    # 1. Explicit page_beats preserved when spine=None + generate_with_llm=True
    sp_resp = client.post(
        "/api/projects/async-wr/writers-room/spine",
        json={
            "generate_with_llm": True,
            "page_beats": [
                {"page_number": 1, "scene_location": "Custom Tower", "entering_from": "Custom", "page_goal": "Keep me"}
            ],
        },
    )
    assert sp_resp.status_code == 200
    assert pass2_calls == 0
    assert sp_resp.json()["page_beats"][0]["scene_location"] == "Custom Tower"

    # 2. POST /writers-room/rewrite with async_mode=True returns HTTP 202 and completes job
    rw_init = client.post(
        "/api/projects/async-wr/writers-room/rewrite",
        json={"pipeline_mode": "standard", "run_cold_reader": True, "async_mode": True},
    )
    assert rw_init.status_code == 202
    init_data = rw_init.json()
    assert init_data["status"] == "running"
    job_id = init_data["job_id"]
    assert init_data["poll_url"] == f"/api/jobs/{job_id}"

    deadline = time.monotonic() + 5.0
    final_job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        st_resp = client.get(f"/api/jobs/{job_id}")
        assert st_resp.status_code == 200
        final_job = st_resp.json()
        if final_job.get("status") in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.02)
    assert final_job.get("status") == "completed", final_job
    res = final_job["result"]
    assert res["ok"] is True
    assert res["cold_reader_after"]["cold_reader"]["llm_score"] == 90
    # Verify persisted via GET /story-audit
    get_audit = client.get("/api/projects/async-wr/writers-room/story-audit").json()
    assert get_audit["cold_reader"]["llm_score"] == 90
    assert get_audit["passed"] is True


def test_overcrowded_panel_balloons_and_caption_balloon_duplication_gates() -> None:
    from panelpress.models import Caption
    from panelpress.script_lint import audit_dialogue_slop, max_balloons_for_slot

    # Standard 5-panel slot cap is 2; wide splash cap is 3
    assert max_balloons_for_slot("establishing_5panel", "s1") == 2
    assert max_balloons_for_slot("full_bleed_splash_1panel", "s1") == 3

    proj = ProjectState(
        slug="crowded-dup",
        title="Crowded & Duplicate Test",
        pages=[
            Page(
                page_number=1,
                template_id="establishing_5panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[
                            Balloon(speaker="Lin", text="Hold the gate."),
                            Balloon(speaker="Ren", text="Too late."),
                            Balloon(speaker="Lin", text="Pull the chain!"),
                        ],
                    ),
                    "s2": Slot(
                        slot_id="s2",
                        panel_id="p1_s2",
                        captions=[Caption(text="Far above the clouds, the twin spire awakens and begins its count.")],
                        balloons=[Balloon(speaker="Chronos", text="Secondary dial active. Twin spire mechanism now counting.")],
                    ),
                    "s3": Slot(
                        slot_id="s3",
                        panel_id="p1_s3",
                        captions=[Caption(text="The harbor bell rings three times across the flooded pier.")],
                    ),
                    "s4": Slot(
                        slot_id="s4",
                        panel_id="p1_s4",
                        balloons=[Balloon(speaker="Ren", text="Hear that? The harbor bell just rang three times over the flooded pier!")],
                    ),
                    "s5": Slot(slot_id="s5", panel_id="p1_s5"),
                },
            ),
            Page(
                page_number=2,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p2_s1",
                        balloons=[
                            Balloon(speaker="Lin", text="Drop the bolt!"),
                            Balloon(speaker="Ren", text="Catch me!"),
                            Balloon(speaker="Lin", text="Got your wrist!"),
                        ],
                    ),
                },
            ),
        ],
    )
    aud = audit_dialogue_slop(proj)
    assert aud["passed"] is False
    by_code = [iss["code"] for iss in aud["issues"]]
    assert "overcrowded_panel_balloons" in by_code
    # Only p1_s1 should be flagged overcrowded; wide splash p2_s1 with 3 balloons is allowed
    crowded_locs = [iss["location"] for iss in aud["issues"] if iss["code"] == "overcrowded_panel_balloons"]
    assert crowded_locs == ["p1_s1"]
    # Both same-slot duplication (p1_s2) and cross-slot same-page duplication (p1_s3 vs p1_s4) are caught!
    dup_locs = {iss["location"] for iss in aud["issues"] if iss["code"] == "caption_balloon_duplication"}
    assert "p1_s2.captions[0]" in dup_locs
    assert "p1_s3.captions[0]" in dup_locs

    # 4 balloons on a splash panel DOES flag overcrowded_panel_balloons
    proj.pages[1].slots["s1"].balloons.append(Balloon(speaker="Ren", text="Pull up!"))
    aud2 = audit_dialogue_slop(proj)
    crowded_locs2 = {iss["location"] for iss in aud2["issues"] if iss["code"] == "overcrowded_panel_balloons"}
    assert "p2_s1" in crowded_locs2


def test_cold_reader_dual_clarity_naturalness_gate_and_pass4_global_triggers(tmp_path: Path) -> None:
    from panelpress.writers_room import build_writers_room_prompts

    proj = _make_flawed_multi_page_project()
    proj.story_spine = StorySpine(
        premise="A clockmaker stops a rigged eclipse.",
        concrete_stakes="Harbor ships wreck in darkness.",
    )
    proj.page_beats = [
        PageCausalBeat(page_number=1, scene_location="Observatory", entering_from="Open", page_goal="Show jam"),
        PageCausalBeat(page_number=2, scene_location="Vault", entering_from="Shaft", page_goal="Break pin"),
        PageCausalBeat(page_number=3, scene_location="Balcony", entering_from="Stairs", page_goal="Hook"),
    ]

    # Pass 3 & Pass 4 prompts contain concrete Bad (Spine-Dump) vs. Good (Table-Read) few-shot examples
    prompts = build_writers_room_prompts(proj)
    assert "BAD:" in prompts["pass3_dialogue"]
    assert "GOOD:" in prompts["pass3_dialogue"]
    assert "BAD:" in prompts["pass4_line_editor"]
    assert "naturalness_score" in prompts["cold_reader_audit"]
    assert "clarity_score" in prompts["cold_reader_audit"]

    # High clarity (92) + robotic spine-dump naturalness (62) MUST FAIL Cold-Reader gate
    def _robotic_critic(_sys: str, _usr: str) -> str:
        return json.dumps(
            {
                "cold_reader_summary": "Everything is clear, but characters recite plot bullets like a textbook.",
                "clarity_score": 92,
                "naturalness_score": 62,
                "scores": {
                    "clarity_and_stakes": 19,
                    "causal_continuity": 18,
                    "character_motivation": 18,
                    "dialogue_naturalness": 12,
                    "setup_and_payoff": 18,
                },
                "confusions": [],
                "naturalness_issues": ["Characters lecture about tax ledgers without contractions."],
                "panel_defects": [],
                "verdict": "Clear plot, robotic dialogue.",
            }
        )

    cr_res = run_cold_reader_audit(proj, llm_call=_robotic_critic)
    assert cr_res["clarity_score"] == 92
    assert cr_res["naturalness_score"] == 62
    assert cr_res["cold_reader"]["clarity_score"] == 92
    assert cr_res["cold_reader"]["naturalness_score"] == 62
    assert cr_res["cold_reader"]["passed"] is False
    assert cr_res["passed"] is False

    # Verify REST GET /story-audit enforces BOTH clarity_score >= 78 and naturalness_score >= 78
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)
    assert client.post("/api/projects", json={"slug": "dual-cr", "title": "Dual CR", "page_count": 1}).status_code == 201
    saved_p = app.state.project_store.get_project("dual-cr")
    saved_p.latest_story_audit = {
        "cold_reader": {
            "cold_reader_summary": "Clear plot, stiff dialogue.",
            "clarity_score": 92,
            "naturalness_score": 68,
            "llm_score": 80,
            "passed": False,
        }
    }
    app.state.project_store.save_project(saved_p)
    get_r = client.get("/api/projects/dual-cr/writers-room/story-audit").json()
    assert get_r["clarity_score"] == 92
    assert get_r["naturalness_score"] == 68
    assert get_r["passed"] is False

    # Verify voice_homogeneity triggers Pass 4 global edit across pages instead of skipping!
    homog_proj = _make_flawed_multi_page_project()
    homog_proj.story_spine = StorySpine(premise="Test", concrete_stakes="Ships wreck in darkness.")
    homog_proj.page_beats = [
        PageCausalBeat(page_number=1, scene_location="Observatory", entering_from="Open", page_goal="Jam"),
        PageCausalBeat(page_number=2, scene_location="Vault", entering_from="Shaft", page_goal="Break"),
        PageCausalBeat(page_number=3, scene_location="Balcony", entering_from="Stairs", page_goal="Hook"),
    ]
    p4_edited_pages: list[int] = []

    def _fix_homogeneity_brain(sys_prompt: str, user_prompt: str) -> str:
        if "PASS 4" in sys_prompt:
            m = re.search(r"Edit ONLY Page (\d+)", user_prompt)
            if m:
                p4_edited_pages.append(int(m.group(1)))
            if "Page 1" in user_prompt:
                return json.dumps(
                    {
                        "page_number": 1,
                        "slots": {
                            "s1": {"balloons": [], "captions": [{"text": "Midnight above the stalled harbor."}]},
                            "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Gear's jammed solid!"}], "captions": []},
                            "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Your own override pin keeps the harbor dark while my barges slip past customs."}], "captions": []},
                            "s4": {"balloons": [], "captions": []},
                            "s5": {"balloons": [{"speaker": "Archon Hale", "text": "Catch me in the vault before the inbound ships hit the breakwater."}], "captions": []},
                        },
                    }
                )
            if "Page 2" in user_prompt:
                return json.dumps(
                    {
                        "page_number": 2,
                        "slots": {
                            "s1": {"balloons": [{"speaker": "Lyra Vance", "text": "Drop the key, Hale!"}], "captions": [{"text": "Below -- Pendulum Vault."}]},
                            "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "I'll shear it myself!"}], "captions": []},
                            "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Break that housing and you'll bring the entire brass spire crashing down on us!"}], "captions": []},
                            "s4": {"balloons": [], "captions": []},
                        },
                    }
                )
            return json.dumps(
                {
                    "page_number": 3,
                    "slots": {
                        "s1": {"balloons": [], "captions": []},
                        "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Harbor's clear -- wait, what's turning above the clouds?"}], "captions": []},
                        "s3": {"balloons": [], "captions": []},
                    },
                }
            )
        # Pass 3 creates identical 9-word sentences across both speakers (triggers voice_homogeneity)
        if '"page_number": 1' in user_prompt:
            return json.dumps(
                {
                    "page_number": 1,
                    "slots": {
                        "s1": {"balloons": [], "captions": [{"text": "Midnight above the stalled harbor."}]},
                        "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "The brass main gear is jammed above the harbor."}], "captions": []},
                        "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Your override pin keeps customs blind for my barges."}], "captions": []},
                        "s4": {"balloons": [], "captions": []},
                        "s5": {"balloons": [{"speaker": "Archon Hale", "text": "The smugglers will clear the breakwater before your dawn."}], "captions": []},
                    },
                }
            )
        if '"page_number": 2' in user_prompt:
            return json.dumps(
                {
                    "page_number": 2,
                    "slots": {
                        "s1": {"balloons": [{"speaker": "Lyra Vance", "text": "I dropped down the shaft right behind you today."}], "captions": [{"text": "Below -- Pendulum Vault."}]},
                        "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "I will shear my own master pin right now."}], "captions": []},
                        "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Breaking that brass housing brings the whole spire down."}], "captions": []},
                        "s4": {"balloons": [], "captions": []},
                    },
                }
            )
        return json.dumps(
            {
                "page_number": 3,
                "slots": {
                    "s1": {"balloons": [], "captions": []},
                    "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "The harbor ships reached safety across the dawn water."}], "captions": []},
                    "s3": {"balloons": [], "captions": []},
                },
            }
        )

    rw = rewrite_project_dialogue_with_llm(
        homog_proj,
        llm_call=_fix_homogeneity_brain,
        max_editor_passes=1,
        pipeline_mode="full_4pass",
        run_cold_reader=False,
    )
    assert len(p4_edited_pages) >= 2
    assert rw["after"]["passed"] is True
    assert not any(iss["code"] == "voice_homogeneity" for iss in rw["after"]["issues"])


def test_showrunner_director_harness_tools_chapter_runner_and_storyboard_wiring(tmp_path: Path) -> None:
    import time

    from panelpress.models import SlotBeatSpec
    from panelpress.showrunner import SHOWRUNNER_TOOLS, _build_system_prompt, run_showrunner_turn
    from panelpress.storyboard_service import scaffold_storyboard_for_project

    # 1. Verify Showrunner registers the 3 new Director Harness tools & updated system prompt
    tool_names = {t["function"]["name"] for t in SHOWRUNNER_TOOLS}
    assert {"plan_story_spine", "audit_story_coherence", "run_writers_room_polish"}.issubset(tool_names)

    studio_yaml = tmp_path / "studio.yaml"
    studio_yaml.write_text(
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: local-brain\n"
        "    name: Local Brain\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: qwen-small-mock\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=studio_yaml,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    proj = _make_flawed_multi_page_project()
    proj.slug = "director-wired"
    proj.autonomy_level = 4
    proj.default_writer_engine_id = "local-brain"
    orig_chunk = proj.pages[0].slots["s2"].chunks[0]
    app.state.project_store.save_project(proj)

    sys_prompt_text = _build_system_prompt(proj, autonomy=4, active_page=1, active_slot="s1")
    assert "plan_story_spine" in sys_prompt_text
    assert "audit_story_coherence" in sys_prompt_text
    assert "run_writers_room_polish" in sys_prompt_text

    turn_step = 0

    class _DirectorMockBrain:
        adapter_type = "lm_studio"

        def chat(self, engine: Any, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            nonlocal turn_step
            sys_m = str(messages[0].get("content") or "")
            if "COLD-READER BLIND TABLE READ" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "cold_reader_summary": "Clear clocktower stakes and punchy dialogue.",
                            "clarity_score": 88,
                            "naturalness_score": 86,
                            "scores": {
                                "clarity_and_stakes": 18,
                                "causal_continuity": 18,
                                "character_motivation": 17,
                                "dialogue_naturalness": 17,
                                "setup_and_payoff": 18,
                            },
                            "confusions": [],
                            "naturalness_issues": [],
                            "panel_defects": [],
                            "verdict": "Passes both clarity and table-read naturalness.",
                        }
                    ),
                }
            if "PASS 1" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "premise": "A clockmaker breaks a rigged eclipse.",
                            "concrete_stakes": "Harbor ships wreck on the breakwater if the freeze holds.",
                            "antagonist_plan": "Hold the harbor dark so smuggler barges slip past customs.",
                            "climax_mechanism": "Shear the master override pin in the vault.",
                        }
                    ),
                }
            if "PASS 2" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "pages": [
                                {"page_number": 1, "scene_location": "Observatory", "entering_from": "Open", "page_goal": "Jam"},
                                {"page_number": 2, "scene_location": "Vault", "entering_from": "Shaft", "page_goal": "Break pin"},
                                {"page_number": 3, "scene_location": "Balcony", "entering_from": "Stairs", "page_goal": "Dawn"},
                            ]
                        }
                    ),
                }
            if "FOCUSED SINGLE-PAGE MODE" in sys_m or "PASS 3" in sys_m:
                usr_m = str(messages[-1].get("content") or "")
                if '"page_number": 1' in usr_m:
                    return {
                        "mode": "lm_studio",
                        "model": "qwen-small-mock",
                        "content": json.dumps(
                            {
                                "page_number": 1,
                                "slots": {
                                    "s1": {"balloons": [], "captions": [{"text": "Midnight over the stalled harbor."}]},
                                    "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Gear's jammed solid -- ships are blind!"}], "captions": []},
                                    "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Your override pin keeps customs blind while my barges slip past."}], "captions": []},
                                    "s4": {"balloons": [], "captions": []},
                                    "s5": {"balloons": [{"speaker": "Archon Hale", "text": "Follow me down to the vault before the tide turns."}], "captions": []},
                                },
                            }
                        ),
                    }
                if '"page_number": 2' in usr_m:
                    return {
                        "mode": "lm_studio",
                        "model": "qwen-small-mock",
                        "content": json.dumps(
                            {
                                "page_number": 2,
                                "slots": {
                                    "s1": {"balloons": [{"speaker": "Lyra Vance", "text": "Drop the key, Hale!"}], "captions": [{"text": "Below -- Pendulum Vault."}]},
                                    "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Fine -- I'll shear my own pin."}], "captions": []},
                                    "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Break that housing and you'll bring the whole spire down on us!"}], "captions": []},
                                    "s4": {"balloons": [], "captions": []},
                                },
                            }
                        ),
                    }
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "page_number": 3,
                            "slots": {
                                "s1": {"balloons": [], "captions": []},
                                "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Dawn's back on the harbor -- wait, look above the clouds."}], "captions": []},
                                "s3": {"balloons": [], "captions": []},
                            },
                        }
                    ),
                }
            # Showrunner tool loop calls: audit -> plan_story_spine -> run_writers_room_polish -> finish
            turn_step += 1
            if turn_step == 1:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "audit_story_coherence", "arguments": json.dumps({"use_llm": True})},
                        }
                    ],
                }
            if turn_step == 2:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "plan_story_spine",
                                "arguments": json.dumps({"generate_with_llm": True}),
                            },
                        },
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {
                                "name": "run_writers_room_polish",
                                "arguments": json.dumps({"pipeline_mode": "full_4pass", "run_cold_reader": True}),
                            },
                        },
                    ],
                }
            return {
                "mode": "lm_studio",
                "model": "qwen-small-mock",
                "content": "Locked the Story Spine and polished dialogue with the 4-Pass Writers' Room.",
                "tool_calls": [],
            }

    app.state.engine_registry.register_writer_adapter("lm_studio", _DirectorMockBrain())

    # Execute Showrunner turn at L4 (auto-executes plan_story_spine + run_writers_room_polish)
    from panelpress.models import ShowrunnerTurnRequest

    turn_res = run_showrunner_turn(
        slug="director-wired",
        req=ShowrunnerTurnRequest(prompt="Audit and polish this issue's dialogue.", autonomy_level=4),
        config_manager=app.state.config_manager,
        project_store=app.state.project_store,
        sse_bus=app.state.sse_bus,
        engine_registry=app.state.engine_registry,
        render_service=app.state.render_service,
    )
    assert turn_res["ok"] is True
    updated_p = app.state.project_store.get_project("director-wired")
    assert updated_p.story_spine is not None
    assert "breakwater" in updated_p.story_spine.concrete_stakes.lower()
    assert len(updated_p.page_beats) == 3
    assert updated_p.pages[0].slots["s2"].chunks[0] == orig_chunk
    assert updated_p.latest_story_audit is not None
    assert updated_p.latest_story_audit["clarity_score"] == 88
    assert updated_p.latest_story_audit["naturalness_score"] == 86

    # 2. Test ChapterRunner opt-in run_writers_room=True stage
    client = TestClient(app)
    ch_proj = _make_flawed_multi_page_project()
    ch_proj.slug = "chapter-wr"
    ch_proj.default_writer_engine_id = "local-brain"
    app.state.project_store.save_project(ch_proj)

    st_resp = client.post(
        "/api/projects/chapter-wr/chapter/start",
        json={
            "run_writers_room": True,
            "run_qa": False,
            "run_audio": False,
            "export_pdf": False,
        },
    )
    assert st_resp.status_code == 200
    assert st_resp.json()["job"]["run_writers_room"] is True

    deadline = time.monotonic() + 10.0
    ch_job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        pol = client.get("/api/projects/chapter-wr/chapter/status").json()
        ch_job = pol["job"]
        if ch_job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert ch_job["status"] == "completed", ch_job
    after_ch = app.state.project_store.get_project("chapter-wr")
    assert after_ch.story_spine is not None
    assert len(after_ch.page_beats) == 3
    assert after_ch.latest_story_audit is not None

    # 3. Test storyboard_service honors story_spine, page_beats (silent beats, breakouts), and balloon caps
    assert client.post("/api/projects", json={"slug": "sb-wired", "title": "SB Wired", "page_count": 1}).status_code == 201
    sb_res = scaffold_storyboard_for_project(
        project_store=app.state.project_store,
        slug="sb-wired",
        story_spine={"premise": "Vault heist", "concrete_stakes": "Harbor floods by dawn."},
        page_beats=[
            PageCausalBeat(
                page_number=1,
                scene_location="Grand Observatory",
                entering_from="Opening",
                page_goal="Establish freeze",
                slot_beats={
                    "s1": SlotBeatSpec(page_number=1, slot_id="s1", cross_gutter_lettering=True, breakout_edges=["top"]),
                    "s2": SlotBeatSpec(page_number=1, slot_id="s2", silent=True, dramatic_function="silent_reaction"),
                },
            )
        ],
        scenes=[
            {
                "title": "Scene 1",
                "template_id": "turning_point_4panel",
                "beats": [
                    {
                        "description": "Lyra confronts Hale",
                        "balloons": [
                            {"speaker": "Lyra", "text": "Drop the key."},
                            {"speaker": "Hale", "text": "Make me."},
                            {"speaker": "Lyra", "text": "Third balloon should be capped!"},
                        ],
                    },
                    {
                        "description": "Silent close-up on shaking hands",
                        "dialogue": "This should be stripped because s2 is marked silent in page_beats!",
                    },
                    {"description": "Wide dome view", "sfx": "CRACK!"},
                    {"description": "Close-up on brass pin"},
                ],
            }
        ],
    )
    assert sb_res["ok"] is True
    assert sb_res["honored_story_spine"] is True
    assert sb_res["honored_page_beats"] == 1
    assert any("capped 3 balloons to 2" in w for w in sb_res["storyboard_warnings"])
    sb_proj = app.state.project_store.get_project("sb-wired")
    assert sb_proj.story_spine is not None
    assert sb_proj.pages[0].scene_header == "Grand Observatory"
    assert len(sb_proj.pages[0].slots["s1"].balloons) == 2
    assert sb_proj.pages[0].slots["s1"].breakout_edges == ["top"]
    assert sb_proj.pages[0].slots["s1"].balloons[0].cross_gutter is True
    assert sb_proj.pages[0].dynamic_gutter_crossing is True
    # s2 honored silent=True from page_beats!
    assert sb_proj.pages[0].slots["s2"].balloons == []
    assert sb_proj.pages[0].slots["s2"].captions == []


def test_caption_duplication_possessive_stem_and_long_caption_plus_cold_reader_pass_alignment() -> None:
    from panelpress.models import Caption
    from panelpress.script_lint import audit_dialogue_slop

    # 1. Possessive 's ("spire's") must match base noun ("spire"), AND >18-word duplicate captions
    #    must flag BOTH redundant_narrator_caption AND caption_balloon_duplication (never swallowed by elif).
    proj = ProjectState(
        slug="possessive-long-dup",
        title="Possessive & Long Dup",
        pages=[
            Page(
                page_number=1,
                template_id="establishing_5panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        captions=[Caption(text="The spire's twin dial counts.")],
                        balloons=[Balloon(speaker="Lin", text="Twin spire dial is counting!")],
                    ),
                    "s2": Slot(
                        slot_id="s2",
                        panel_id="p1_s2",
                        captions=[
                            Caption(
                                text=(
                                    "Across the flooded harbor pier, the cracked bronze bell rings three loud chimes "
                                    "while the dark iron harbor gate locks tight tonight."
                                )
                            )
                        ],
                        balloons=[
                            Balloon(
                                speaker="Ren",
                                text="Flooded harbor pier -- the cracked bronze bell rings three loud chimes while the iron gate locks!",
                            )
                        ],
                    ),
                    "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                    "s5": Slot(slot_id="s5", panel_id="p1_s5"),
                },
            )
        ],
    )
    aud = audit_dialogue_slop(proj)
    codes_by_loc = {(iss["location"], iss["code"]) for iss in aud["issues"]}
    assert ("p1_s1.captions[0]", "caption_balloon_duplication") in codes_by_loc
    assert ("p1_s2.captions[0]", "redundant_narrator_caption") in codes_by_loc
    assert ("p1_s2.captions[0]", "caption_balloon_duplication") in codes_by_loc

    # 2. Cold-Reader scoring clarity=85 & naturalness=83 with minor editorial polish notes MUST have
    #    cold_reader["passed"] == True (aligned with top-level passed=True) so Pass 4 does not churn!
    clean_proj = ProjectState(
        slug="aligned-cr",
        title="Aligned CR",
        story_spine=StorySpine(premise="Test", concrete_stakes="Harbor floods if bell fails."),
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Lin", text="Grab the bell rope before the tide hits the pier!")],
                    ),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                    "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )

    def _passing_with_notes(_sys: str, _usr: str) -> str:
        return json.dumps(
            {
                "cold_reader_summary": "Clear stakes and natural voice.",
                "clarity_score": 85,
                "naturalness_score": 83,
                "scores": {
                    "clarity_and_stakes": 17,
                    "causal_continuity": 17,
                    "character_motivation": 17,
                    "dialogue_naturalness": 17,
                    "setup_and_payoff": 16,
                },
                "confusions": ["Minor note 1", "Minor note 2"],
                "naturalness_issues": ["Mild polish 1", "Mild polish 2"],
                "panel_defects": [],
                "verdict": "Strong issue overall.",
            }
        )

    cr_res = run_cold_reader_audit(clean_proj, llm_call=_passing_with_notes)
    assert cr_res["passed"] is True
    assert cr_res["cold_reader"]["passed"] is True


def test_showrunner_empty_reply_synthesis_deterministic_spine_and_rollback(tmp_path: Path) -> None:
    import pytest

    from panelpress.models import PlannedAction, ShowrunnerTurnRequest
    from panelpress.showrunner import _apply_selected_actions_transactionally, run_showrunner_turn

    studio_yaml = tmp_path / "studio.yaml"
    studio_yaml.write_text(
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: local-brain\n"
        "    name: Local Brain\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: qwen-small-mock\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=studio_yaml,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    proj = _make_flawed_multi_page_project()
    proj.slug = "sr-edge"
    proj.autonomy_level = 4
    proj.default_writer_engine_id = "local-brain"
    orig_s2_text = proj.pages[0].slots["s2"].balloons[0].text
    app.state.project_store.save_project(proj)

    step = 0

    class _EmptyFinalReplyBrain:
        adapter_type = "lm_studio"

        def chat(self, engine: Any, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            nonlocal step
            step += 1
            if step == 1:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "audit_story_coherence",
                                "arguments": json.dumps({"use_llm": False}),
                            },
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "run_writers_room_polish",
                                "arguments": json.dumps(
                                    {
                                        "deterministic_only": True,
                                        "spine": {
                                            "premise": "Deterministic spine persisted.",
                                            "concrete_stakes": "Harbor ships wreck without light.",
                                        },
                                    }
                                ),
                            },
                        },
                    ],
                }
            # Local tool-calling model returns empty final text after tool calls
            return {"mode": "lm_studio", "model": "qwen-small-mock", "content": "", "tool_calls": []}

    app.state.engine_registry.register_writer_adapter("lm_studio", _EmptyFinalReplyBrain())

    res = run_showrunner_turn(
        slug="sr-edge",
        req=ShowrunnerTurnRequest(prompt="Audit and clean dialogue.", autonomy_level=4),
        config_manager=app.state.config_manager,
        project_store=app.state.project_store,
        sse_bus=app.state.sse_bus,
        engine_registry=app.state.engine_registry,
        render_service=app.state.render_service,
    )
    assert res["ok"] is True
    # 1. Empty final text synthesizes concrete summary from tool_trace instead of generic "Turn completed."
    assert res["content"] != "Turn completed."
    assert "audit_story_coherence" in res["content"] or "run_writers_room_polish" in res["content"]
    # 2. Explicit spine passed to run_writers_room_polish(deterministic_only=True) was persisted!
    saved = app.state.project_store.get_project("sr-edge")
    assert saved.story_spine is not None
    assert saved.story_spine.premise == "Deterministic spine persisted."

    # 3. Transactional rollback restores BOTH balloons AND story_spine if a later action fails!
    saved.story_spine = None
    saved.pages[0].slots["s2"].balloons[0].text = orig_s2_text
    app.state.project_store.save_project(saved)

    actions = [
        PlannedAction(
            action_id="a1",
            kind="edit_text_prompt",
            summary="Edit page 1",
            tool_name="update_panel_slot",
            target_page=1,
            target_slot_id="s2",
            tool_args={
                "page_number": 1,
                "slot_id": "s2",
                "balloons": [{"speaker": "Lyra Vance", "text": "Temporary mutated balloon."}],
            },
        ),
        PlannedAction(
            action_id="a2",
            kind="edit_text_prompt",
            summary="Run writers room polish",
            tool_name="run_writers_room_polish",
            tool_args={
                "deterministic_only": True,
                "spine": {"premise": "Should roll back", "concrete_stakes": "Should roll back"},
            },
        ),
        PlannedAction(
            action_id="a3",
            kind="edit_text_prompt",
            summary="Deliberately invalid action",
            tool_name="update_panel_slot",
            target_page=99,
            target_slot_id="s9",
            tool_args={"page_number": 99, "slot_id": "s9", "chunks": ["fail"]},
        ),
    ]
    with pytest.raises((ValueError, KeyError, RuntimeError, LookupError)):
        _apply_selected_actions_transactionally(
            "sr-edge",
            actions,
            override_locked=False,
            config_manager=app.state.config_manager,
            project_store=app.state.project_store,
            sse_bus=app.state.sse_bus,
            engine_registry=app.state.engine_registry,
            render_service=app.state.render_service,
        )
    rolled_back = app.state.project_store.get_project("sr-edge")
    assert rolled_back.story_spine is None
    assert rolled_back.pages[0].slots["s2"].balloons[0].text == orig_s2_text


def test_chapter_runner_pause_and_resume_mid_writers_room_and_rest_storyboard_spine(tmp_path: Path) -> None:
    import threading
    import time

    studio_yaml = tmp_path / "studio.yaml"
    studio_yaml.write_text(
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: local-brain\n"
        "    name: Local Brain\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234\n"
        "    default_model: qwen-small-mock\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=studio_yaml,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    ch_proj = _make_flawed_multi_page_project()
    ch_proj.slug = "pause-wr"
    ch_proj.default_writer_engine_id = "local-brain"
    app.state.project_store.save_project(ch_proj)

    pass1_entered = threading.Event()
    release_pass1 = threading.Event()
    pass1_calls = 0

    class _PausableBrain:
        adapter_type = "lm_studio"

        def chat(self, engine: Any, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            nonlocal pass1_calls
            sys_m = str(messages[0].get("content") or "")
            if "PASS 1" in sys_m:
                pass1_calls += 1
                if pass1_calls == 1:
                    pass1_entered.set()
                    release_pass1.wait(timeout=3.0)
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "premise": "Clockmaker stops eclipse.",
                            "concrete_stakes": "Harbor ships wreck in darkness.",
                        }
                    ),
                }
            if "PASS 2" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "pages": [
                                {"page_number": 1, "scene_location": "Observatory", "entering_from": "Open", "page_goal": "Jam"},
                                {"page_number": 2, "scene_location": "Vault", "entering_from": "Shaft", "page_goal": "Break"},
                                {"page_number": 3, "scene_location": "Balcony", "entering_from": "Stairs", "page_goal": "Dawn"},
                            ]
                        }
                    ),
                }
            if "COLD-READER BLIND TABLE READ" in sys_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "cold_reader_summary": "Clear.",
                            "clarity_score": 88,
                            "naturalness_score": 86,
                            "scores": {
                                "clarity_and_stakes": 18,
                                "causal_continuity": 18,
                                "character_motivation": 17,
                                "dialogue_naturalness": 17,
                                "setup_and_payoff": 18,
                            },
                            "confusions": [],
                            "naturalness_issues": [],
                            "panel_defects": [],
                            "verdict": "Pass.",
                        }
                    ),
                }
            usr_m = str(messages[-1].get("content") or "")
            if '"page_number": 1' in usr_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "page_number": 1,
                            "slots": {
                                "s1": {"balloons": [], "captions": [{"text": "Midnight over the harbor."}]},
                                "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Gear's jammed -- ships are blind!"}], "captions": []},
                                "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Your pin keeps customs blind while my barges slip past."}], "captions": []},
                                "s4": {"balloons": [], "captions": []},
                                "s5": {"balloons": [{"speaker": "Archon Hale", "text": "Follow me down to the vault before dawn."}], "captions": []},
                            },
                        }
                    ),
                }
            if '"page_number": 2' in usr_m:
                return {
                    "mode": "lm_studio",
                    "model": "qwen-small-mock",
                    "content": json.dumps(
                        {
                            "page_number": 2,
                            "slots": {
                                "s1": {"balloons": [{"speaker": "Lyra Vance", "text": "Drop the key, Hale!"}], "captions": [{"text": "Below -- Pendulum Vault."}]},
                                "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Fine -- I'll shear my own pin."}], "captions": []},
                                "s3": {"balloons": [{"speaker": "Archon Hale", "text": "Break that housing and the whole spire drops on us!"}], "captions": []},
                                "s4": {"balloons": [], "captions": []},
                            },
                        }
                    ),
                }
            return {
                "mode": "lm_studio",
                "model": "qwen-small-mock",
                "content": json.dumps(
                    {
                        "page_number": 3,
                        "slots": {
                            "s1": {"balloons": [], "captions": []},
                            "s2": {"balloons": [{"speaker": "Lyra Vance", "text": "Harbor's lit -- wait, look above the clouds."}], "captions": []},
                            "s3": {"balloons": [], "captions": []},
                        },
                    }
                ),
            }

    app.state.engine_registry.register_writer_adapter("lm_studio", _PausableBrain())
    client = TestClient(app)

    assert (
        client.post(
            "/api/projects/pause-wr/chapter/start",
            json={"run_writers_room": True, "run_qa": False, "run_audio": False, "export_pdf": False},
        ).status_code
        == 200
    )
    assert pass1_entered.wait(timeout=3.0)
    # Pause mid-writers_room Pass 1
    assert client.post("/api/projects/pause-wr/chapter/pause").status_code == 200
    release_pass1.set()

    deadline = time.monotonic() + 5.0
    paused_job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        paused_job = client.get("/api/projects/pause-wr/chapter/status").json()["job"]
        if paused_job["status"] == "paused":
            break
        time.sleep(0.03)
    assert paused_job["status"] == "paused", paused_job
    assert paused_job["stage"] == "writers_room"
    # Partial dialogue/spine was NOT committed on pause
    assert app.state.project_store.get_project("pause-wr").story_spine is None

    # Resume runs writers_room cleanly and finishes the chapter
    assert client.post("/api/projects/pause-wr/chapter/resume").status_code == 200
    deadline = time.monotonic() + 10.0
    done_job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        done_job = client.get("/api/projects/pause-wr/chapter/status").json()["job"]
        if done_job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert done_job["status"] == "completed", done_job
    assert app.state.project_store.get_project("pause-wr").story_spine is not None

    # REST POST /storyboard honors story_spine, page_beats, max_balloons_per_slot in dry_run and live mode
    assert client.post("/api/projects", json={"slug": "rest-sb", "title": "REST SB", "page_count": 1}).status_code == 201
    sb_payload = {
        "dry_run": True,
        "story_spine": {"premise": "Bridge rescue", "concrete_stakes": "Piers collapse by dawn."},
        "page_beats": [
            {
                "page_number": 1,
                "scene_location": "River Bridge",
                "slot_beats": {"s2": {"page_number": 1, "slot_id": "s2", "silent": True}},
            }
        ],
        "max_balloons_per_slot": 1,
        "scenes": [
            {
                "title": "Scene 1",
                "template_id": "asymmetric_6panel_grid",
                "beats": [
                    {
                        "description": "Hero speaks",
                        "balloons": [
                            {"speaker": "Hero", "text": "Line one."},
                            {"speaker": "Villain", "text": "Line two capped."},
                        ],
                    },
                    {"description": "Silent beat", "dialogue": "Stripped by silent beat."},
                    {"description": "Beat 3", "dialogue": "Hold fast!"},
                    {"description": "Beat 4", "dialogue": "Move!"},
                    {"description": "Beat 5", "dialogue": "Pull!"},
                    {"description": "Beat 6", "dialogue": "Done!"},
                ],
            }
        ],
    }
    dry_resp = client.post("/api/projects/rest-sb/storyboard", json=sb_payload)
    assert dry_resp.status_code == 200
    dry_data = dry_resp.json()
    assert dry_data["honored_story_spine"] is True
    assert dry_data["honored_page_beats"] == 1
    assert dry_data["silent_slot_count"] == 1
    assert any("capped 2 balloons to 1" in w for w in dry_data["storyboard_warnings"])
    assert any("Low silent-beat breathing room" in w for w in dry_data["storyboard_warnings"])
