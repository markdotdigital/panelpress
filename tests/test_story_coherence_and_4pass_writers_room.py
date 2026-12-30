"""Tests for Any-Brain Director Story Coherence Gate, 4-Pass Writers' Room, Cold-Reader Audit, REST & MCP."""

from __future__ import annotations

import json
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
