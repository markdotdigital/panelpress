"""Clean-room tests for Wave 2 Showrunner cast states & Wave 4 Showrunner fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.base import EngineConfig
from panelpress.adapters.tiiny import TiinyBusyError
from panelpress.app import create_app
from panelpress.models import (
    CastMember,
    CastWardrobeState,
    Page,
    PanelRender,
    PlannedAction,
    ProjectState,
)
from panelpress.showrunner import (
    _apply_state_mutation_in_place,
    _build_system_prompt,
    _ensure_cast_sheets_before_renders,
    _reply_claims_unexecuted_mutation,
)
from panelpress.telemetry import read_recent_studio_events


class _ScriptedWriter:
    adapter_type: ClassVar[str] = "tiiny_ai"

    def __init__(self, steps: list[dict[str, Any]], mode: str = "tiiny_ai") -> None:
        self.steps = list(steps)
        self.mode = mode
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        engine: EngineConfig,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        images: list[Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        idx = len(self.calls)
        self.calls.append(
            {
                "engine_id": engine.id,
                "adapter": engine.adapter,
                "messages": messages,
                "model": model,
                "tools": tools,
                "images": images,
                **kwargs,
            }
        )
        step = self.steps[min(idx, len(self.steps) - 1)]
        if step.get("raise") is not None:
            raise step["raise"]
        return {
            "model": model or engine.default_model or "scripted-writer",
            "content": step.get("content", ""),
            "raw_content": step.get("raw_content", step.get("content", "")),
            "tool_calls": step.get("tool_calls", []),
            "mode": self.mode,
        }


def _make_studio_client(
    tmp_path: Path,
    *,
    extra_engines_yaml: str = "",
) -> TestClient:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: tiiny-writer\n"
        "    name: Tiiny Writer\n"
        "    role: writer\n"
        "    adapter: tiiny_ai\n"
        "    endpoint: http://127.0.0.1:18080\n"
        "    default_model: qwen3-vl-30b\n"
        "    enabled: true\n"
        + extra_engines_yaml,
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def test_wave2_showrunner_cast_states_and_prompt_rule(tmp_path: Path) -> None:
    """Wave 2: upsert_state/delete_state, character_states on slots, state_id forwarding & hoisting."""
    pdir = tmp_path / "proj"
    (pdir / "cast").mkdir(parents=True, exist_ok=True)
    base_png = pdir / "cast" / "nova_base.png"
    Image.new("RGB", (64, 64), (100, 140, 200)).save(base_png)
    tactical_png = pdir / "cast" / "nova_tactical.png"
    Image.new("RGB", (64, 64), (50, 70, 90)).save(tactical_png)

    proj = ProjectState(
        slug="star-courier",
        title="Star Courier",
        default_image_engine_id="local-img",
        pages=[Page(page_number=1, template_id="turning_point_4panel")],
    )

    # 1. Upsert character with sheet_engine_id / sheet_model & wardrobe_states
    res_up = _apply_state_mutation_in_place(
        proj,
        "manage_character_profile",
        {
            "action": "upsert",
            "profile_id": "captain_nova",
            "name": "Captain Nova",
            "canonical_hair_lock": "short silver hair",
            "default_wardrobe": "crimson flight jacket",
            "sheet_engine_id": "local-img",
            "sheet_model": "qwen_image_2.1_q8p.ckpt",
            "sheet_paths": ["cast/nova_base.png"],
        },
        project_dir=pdir,
    )
    assert res_up["ok"] is True
    assert proj.cast["captain_nova"].sheet_engine_id == "local-img"
    assert proj.cast["captain_nova"].sheet_model == "qwen_image_2.1_q8p.ckpt"

    # 2. upsert_state adds look state and preserves existing character fields on subsequent upsert
    res_st = _apply_state_mutation_in_place(
        proj,
        "manage_character_profile",
        {
            "action": "upsert_state",
            "profile_id": "captain_nova",
            "state_id": "gala_suit",
            "label": "Starlight Gala Suit",
            "wardrobe": "tailored midnight velvet tuxedo",
            "accessories": "gold lapel pin",
        },
        project_dir=pdir,
    )
    assert res_st["ok"] is True
    assert res_st["missing_cast_sheet"] is True
    assert "state_id='gala_suit'" in res_st["next_step_hint"]
    assert "gala_suit" in proj.cast["captain_nova"].wardrobe_states
    assert proj.cast["captain_nova"].wardrobe_states["gala_suit"].label == "Starlight Gala Suit"

    # Re-upserting base character preserves wardrobe_states and sheet_engine_id/model
    _apply_state_mutation_in_place(
        proj,
        "manage_character_profile",
        {
            "action": "upsert",
            "profile_id": "captain_nova",
            "accessories": "silver chrono watch",
        },
        project_dir=pdir,
    )
    assert "gala_suit" in proj.cast["captain_nova"].wardrobe_states
    assert proj.cast["captain_nova"].sheet_engine_id == "local-img"

    # 3. write_page_panels and update_panel_slot persist character_states
    _apply_state_mutation_in_place(
        proj,
        "write_page_panels",
        {
            "page_number": 1,
            "panels": {
                "s1": {
                    "panel_type": "character",
                    "character_profile_ids": ["captain_nova"],
                    "character_states": {"captain_nova": "gala_suit"},
                    "chunks": [
                        "Captain Nova",
                        "tailored midnight velvet tuxedo",
                        "adjusting gold lapel pin, confident smirk",
                        "orbital ballroom",
                    ],
                },
                "s2": {
                    "panel_type": "character",
                    "character_profile_ids": ["captain_nova"],
                    "chunks": ["Captain Nova", "crimson flight jacket", "grinning", "hangar"],
                },
                "s3": {
                    "panel_type": "environment",
                    "chunks": ["no humans", "orbital dock", "docking lights", "starfield"],
                },
                "s4": {
                    "panel_type": "character",
                    "character_profile_ids": ["captain_nova"],
                    "chunks": ["Captain Nova", "crimson flight jacket", "saluting", "bridge"],
                },
            },
        },
        project_dir=pdir,
    )
    assert proj.pages[0].slots["s1"].character_states == {"captain_nova": "gala_suit"}

    _apply_state_mutation_in_place(
        proj,
        "update_panel_slot",
        {
            "page_number": 1,
            "slot_id": "s2",
            "character_states": {"captain_nova": "gala_suit", "unused": "   "},
        },
        project_dir=pdir,
    )
    assert proj.pages[0].slots["s2"].character_states == {"captain_nova": "gala_suit"}

    # 4. System prompt explicitly forbids spawning duplicate cast profiles for outfit changes
    prompt_txt = _build_system_prompt(proj, autonomy=4, active_page=1, active_slot="s1")
    assert "NEVER spawn duplicate cast profiles for outfit or look changes" in prompt_txt
    assert "action='upsert_state'" in prompt_txt
    assert "character_states=" in prompt_txt

    # 5. delete_state removes the look state cleanly
    res_del = _apply_state_mutation_in_place(
        proj,
        "manage_character_profile",
        {"action": "delete_state", "profile_id": "captain_nova", "state_id": "gala_suit"},
        project_dir=pdir,
    )
    assert res_del["ok"] is True
    assert "gala_suit" not in proj.cast["captain_nova"].wardrobe_states


def test_wave2_ensure_cast_sheets_hoists_missing_state_sheet_and_forwards_state_id(
    tmp_path: Path,
) -> None:
    """_ensure_cast_sheets_before_renders hoists missing state sheets with state_id, and execute forwards it."""
    client = _make_studio_client(
        tmp_path,
        extra_engines_yaml=(
            "  - id: local-img\n"
            "    name: Local Image\n"
            "    role: image\n"
            "    adapter: draw_things_grpc\n"
            "    endpoint: 127.0.0.1:7859\n"
            "    enabled: true\n"
            "    guard_policy:\n"
            "      require_human_approval: false\n"
        ),
    )
    reg = client.app.state.engine_registry
    store = client.app.state.project_store
    cfg_mgr = client.app.state.config_manager
    ren_svc = client.app.state.render_service

    client.post(
        "/api/projects",
        json={
            "slug": "state-hoist",
            "title": "State Hoist",
            "default_image_engine_id": "local-img",
            "autonomy_level": 4,
        },
    )
    pdir = store.project_dir("state-hoist")
    (pdir / "cast").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (100, 120, 150)).save(pdir / "cast" / "nova_base.png")
    Image.new("RGB", (64, 64), (40, 50, 60)).save(pdir / "cast" / "nova_tactical.png")

    with store.get_lock("state-hoist"):
        proj = store.get_project("state-hoist")
        proj.cast["nova"] = CastMember(
            id="nova",
            name="Nova",
            canonical_hair_lock="silver hair",
            default_wardrobe="blue tunic",
            sheet_paths=["cast/nova_base.png"],
            wardrobe_states={
                "gala": CastWardrobeState(
                    id="gala", label="Gala Gown", wardrobe="emerald gown", sheet_paths=[]
                ),
                "tactical": CastWardrobeState(
                    id="tactical",
                    label="Tactical Armor",
                    wardrobe="matte carbon armor",
                    sheet_paths=["cast/nova_tactical.png"],
                ),
            },
        )
        proj.pages[0].slots["s1"].character_profile_ids = ["nova"]
        proj.pages[0].slots["s1"].character_states = {"nova": "gala"}
        proj.pages[0].slots["s1"].chunks = ["Nova", "emerald gown", "smiling", "ballroom"]
        proj.pages[0].slots["s2"].character_profile_ids = ["nova"]
        proj.pages[0].slots["s2"].character_states = {"nova": "tactical"}
        proj.pages[0].slots["s2"].chunks = ["Nova", "matte carbon armor", "ready", "airlock"]
        store.save_project(proj)

    proj = store.get_project("state-hoist")
    actions = [
        PlannedAction(
            action_id="a_r1",
            kind="render_empty_or_draft",
            target_page=1,
            target_slot_id="s1",
            summary="Render p1_s1",
            tool_name="render_and_composite",
            tool_args={"action": "render_slot", "page_number": 1, "slot_id": "s1"},
        ),
        PlannedAction(
            action_id="a_r2",
            kind="render_empty_or_draft",
            target_page=1,
            target_slot_id="s2",
            summary="Render p1_s2",
            tool_name="render_and_composite",
            tool_args={"action": "render_slot", "page_number": 1, "slot_id": "s2"},
        ),
    ]
    ordered = _ensure_cast_sheets_before_renders(
        actions,
        working_project=proj,
        project_dir=pdir,
        config_manager=cfg_mgr,
        render_service=ren_svc,
    )
    # s1 needs state 'gala' (missing sheet) -> hoisted; s2 uses 'tactical' (exists on disk) -> NOT hoisted!
    hoisted_sheets = [
        a for a in ordered if (a.tool_args or {}).get("action") == "render_cast_sheet"
    ]
    assert len(hoisted_sheets) == 1
    assert hoisted_sheets[0].tool_args["profile_id"] == "nova"
    assert hoisted_sheets[0].tool_args["state_id"] == "gala"
    assert ordered.index(hoisted_sheets[0]) < ordered.index(actions[0])

    # Verify Showrunner execution forwards state_id into render_service.render_cast_sheet
    captured_state_ids: list[str | None] = []

    def _fake_render_cast_sheet(slug: str, profile_id: str, **kwargs: Any) -> dict[str, Any]:
        captured_state_ids.append(kwargs.get("state_id"))
        return {
            "sheet_path": f"cast/{profile_id}_{kwargs.get('state_id') or 'base'}.png",
            "sheet_layout": "portrait",
            "qa_report": {"passed": True, "score": 94, "effective_layout": "portrait"},
        }

    ren_svc.render_cast_sheet = _fake_render_cast_sheet  # type: ignore[method-assign]
    with store.get_lock("state-hoist"):
        pr = store.get_project("state-hoist")
        pr.default_image_engine_id = "blueprint-local"
        store.save_project(pr)
    writer = _ScriptedWriter(
        [
            {
                "tool_calls": [
                    {
                        "id": "cs_gala",
                        "type": "function",
                        "function": {
                            "name": "render_and_composite",
                            "arguments": json.dumps(
                                {
                                    "action": "render_cast_sheet",
                                    "profile_id": "nova",
                                    "state_id": "gala",
                                }
                            ),
                        },
                    }
                ]
            },
            {"content": "Generated the Gala Gown look sheet for Nova."},
        ]
    )
    reg.register_writer_adapter("tiiny_ai", writer)
    res = client.post(
        "/api/projects/state-hoist/showrunner/turn",
        json={"prompt": "Generate Nova's gala look sheet", "autonomy_level": 4},
    )
    assert res.status_code == 200, res.text
    assert res.json()["auto_applied"] is True
    assert captured_state_ids == ["gala"]


def test_wave4_hallucination_gating_ignores_negated_conditional_and_diagnostic(
    tmp_path: Path,
) -> None:
    """Negated/conditional clauses & pure diagnostic Q&A must not trigger hallucination_retry."""
    # Negated claims
    assert _reply_claims_unexecuted_mutation("I haven't updated any panels yet.") is False
    assert _reply_claims_unexecuted_mutation("No changes were applied to Page 1.") is False
    assert _reply_claims_unexecuted_mutation("I didn't reroll or re-render s1.") is False
    assert _reply_claims_unexecuted_mutation("The page has not been re-composited yet.") is False
    assert _reply_claims_unexecuted_mutation("Nothing has been staged yet.") is False

    # Conditional / propositional / future offers
    assert (
        _reply_claims_unexecuted_mutation(
            "If you want, I can update Panel 2 and re-composite the page."
        )
        is False
    )
    assert (
        _reply_claims_unexecuted_mutation("Once applied, all 4 panels will be rendered.")
        is False
    )
    assert (
        _reply_claims_unexecuted_mutation(
            "We could shorten the scene header to 'THE CLOCKWORK CASE'."
        )
        is False
    )
    assert _reply_claims_unexecuted_mutation("Want me to reroll this panel?") is False
    assert _reply_claims_unexecuted_mutation("Shall I re-composite Page 1?") is False

    # Descriptive critique of existing render
    assert (
        _reply_claims_unexecuted_mutation(
            "In the existing render, Nova's jacket looks green instead of crimson and the shadows are too muddy."
        )
        is False
    )

    # Genuine false claim paired with a question MUST still be caught
    assert (
        _reply_claims_unexecuted_mutation(
            "I've rendered Page 1 and composited it. Want me to export the PDF?"
        )
        is True
    )

    # Pure diagnostic user prompt skips hallucination_retry even if prose sounds past-tense
    client = _make_studio_client(tmp_path)
    reg = client.app.state.engine_registry
    writer = _ScriptedWriter(
        [
            {
                "content": (
                    "Panel 2 was rendered with a green jacket because the old prompt didn't specify crimson."
                )
            }
        ]
    )
    reg.register_writer_adapter("tiiny_ai", writer)
    client.post("/api/projects", json={"slug": "diag-qa", "title": "Diag QA", "autonomy_level": 4})
    res = client.post(
        "/api/projects/diag-qa/showrunner/turn",
        json={"prompt": "Why did Panel 2 render with a green jacket?", "active_page_number": 1, "active_slot_id": "s2"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert len(writer.calls) == 1
    assert body["unverified_mutation_warning"] is None
    events = read_recent_studio_events(tmp_path / "projects", slug="diag-qa", limit=5)
    assert events[0]["hallucination_retry"] is False


def test_wave4_autonomy_accurate_apply_plan_copy_and_sanitized_step_limit(
    tmp_path: Path,
) -> None:
    """L4/L5 prompt/tool/fallback copy never falsely says waits for Apply Plan; step-limit is creator-friendly."""
    proj = ProjectState(
        slug="auto-copy",
        title="Auto Copy",
        pages=[Page(page_number=1, template_id="turning_point_4panel")],
    )
    l4_prompt = _build_system_prompt(proj, autonomy=4, active_page=1, active_slot="s1")
    assert "At Autonomy L4, staged draft edits, scripts, and panel renders auto-execute immediately" in l4_prompt
    assert "At Autonomy L1–L4, mutating calls return `staged: true` and wait for human Apply Plan" not in l4_prompt

    l5_prompt = _build_system_prompt(proj, autonomy=5, active_page=1, active_slot="s1")
    assert "At Autonomy L5, staged draft edits, scripts, renders, and automatic visual checks auto-execute immediately" in l5_prompt

    l2_prompt = _build_system_prompt(proj, autonomy=2, active_page=1, active_slot="s1")
    assert "At Autonomy L2, staged changes wait in Proposed Changes for human Apply Plan approval" in l2_prompt

    # Duplicate-stage loop at L4 -> tool result & post-turn copy reflect auto-execution
    client = _make_studio_client(tmp_path)
    reg = client.app.state.engine_registry
    dup_tc = {
        "id": "r1",
        "type": "function",
        "function": {
            "name": "render_and_composite",
            "arguments": json.dumps({"action": "render_slot", "page_number": 1, "slot_id": "s1"}),
        },
    }
    writer = _ScriptedWriter(
        [
            {"tool_calls": [dup_tc]},
            {"tool_calls": [dup_tc]},
            {"tool_calls": [dup_tc]},
        ]
    )
    reg.register_writer_adapter("tiiny_ai", writer)
    client.post(
        "/api/projects",
        json={"slug": "l4-dup", "title": "L4 Dup", "autonomy_level": 4},
    )
    res_dup = client.post(
        "/api/projects/l4-dup/showrunner/turn",
        json={"prompt": "Render s1", "autonomy_level": 4, "max_steps": 6},
    )
    assert res_dup.status_code == 200, res_dup.text
    b_dup = res_dup.json()
    assert b_dup["auto_applied"] is True
    assert "Apply Plan" not in b_dup["content"]
    # Verify tool message sent back to writer at L4 also did not say "waits for human Apply Plan"
    tool_msgs = [m for m in writer.calls[-1]["messages"] if m.get("role") == "tool"]
    assert any("auto-executes staged draft actions" in str(m.get("content", "")) for m in tool_msgs)
    assert not any("waits for human Apply Plan" in str(m.get("content", "")) for m in tool_msgs)

    # Step-limit hit with write_page_panels strips internal guidance & avoids "Reached step limit"
    writer.calls.clear()
    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "wp1",
                    "type": "function",
                    "function": {
                        "name": "write_page_panels",
                        "arguments": json.dumps(
                            {
                                "page_number": 1,
                                "panels": {
                                    "s1": {"chunks": ["Nova", "jacket", "smiling", "hangar"]},
                                    "s2": {"chunks": ["Nova", "jacket", "running", "corridor"]},
                                    "s3": {"chunks": ["no humans", "airlock", "alarm", "bay"]},
                                    "s4": {"chunks": ["Nova", "jacket", "jumping", "dock"]},
                                },
                            }
                        ),
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "id": "up1",
                    "type": "function",
                    "function": {
                        "name": "update_panel_slot",
                        "arguments": json.dumps(
                            {
                                "page_number": 1,
                                "slot_id": "s1",
                                "captions": [{"text": "Docking Bay 9"}],
                            }
                        ),
                    },
                }
            ]
        },
    ]
    res_lim = client.post(
        "/api/projects/l4-dup/showrunner/turn",
        json={"prompt": "Write page 1 and add caption", "autonomy_level": 4, "max_steps": 2},
    )
    assert res_lim.status_code == 200, res_lim.text
    content_lim = res_lim.json()["content"]
    assert "Reached step limit" not in content_lim
    assert "step limit" in content_lim.lower()
    assert "All pages are scripted" not in content_lim
    assert "total_project_slots" not in content_lim
    assert "Send another message to continue" in content_lim


def test_wave4_cowrite_pacing_motif_sweep_and_vision_context_tagging(
    tmp_path: Path,
) -> None:
    """Co-Write pacing <=1 page/turn, Global Motif sweep rule, and COMIC PANEL / NOT ATTACHED Vision Context."""
    client = _make_studio_client(tmp_path)
    reg = client.app.state.engine_registry
    store = client.app.state.project_store

    writer = _ScriptedWriter([{"content": "Let's shape Page 1 together first."}])
    reg.register_writer_adapter("tiiny_ai", writer)
    client.post(
        "/api/projects",
        json={"slug": "cowrite-vis", "title": "CoWrite Vision", "autonomy_level": 4},
    )
    # Default writing_pacing is co_write; active slot s1 has no render yet -> NOT ATTACHED
    r_no_vis = client.post(
        "/api/projects/cowrite-vis/showrunner/turn",
        json={
            "prompt": "Let's brainstorm a detective comic.",
            "active_page_number": 1,
            "active_slot_id": "s1",
        },
    )
    assert r_no_vis.status_code == 200, r_no_vis.text
    assert r_no_vis.json()["vision_attached"] is False
    sys_no_vis = writer.calls[-1]["messages"][0]["content"]
    assert "Writing Pacing Mode: co_write" in sys_no_vis
    assert "NEVER script more than 1 page per turn" in sys_no_vis
    assert "Global Motif, Name & Title Sweep" in sys_no_vis
    assert "Vision Context: NOT ATTACHED (no rendered image on active slot)" in sys_no_vis

    # Now render s1 with a receipt and verify ATTACHED COMIC PANEL tag
    pdir = store.project_dir("cowrite-vis")
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    panel_img = pdir / "panels" / "p1_s1.png"
    Image.new("RGB", (64, 64), (110, 130, 170)).save(panel_img)
    with store.get_lock("cowrite-vis"):
        pr = store.get_project("cowrite-vis")
        sl = pr.pages[0].slots["s1"]
        sl.character_profile_ids = ["nova"]
        sl.active_render_id = "ren_vis_1"
        sl.renders = [
            PanelRender(
                render_id="ren_vis_1",
                image_path="panels/p1_s1.png",
                width=512,
                height=512,
                seed=42,
                engine_id="blueprint-local",
                reference_images_used=["cast/nova_base.png"],
            )
        ]
        store.save_project(pr)

    r_vis = client.post(
        "/api/projects/cowrite-vis/showrunner/turn",
        json={
            "prompt": "Check this panel and switch to full issue mode.",
            "writing_pacing": "full_issue",
            "active_page_number": 1,
            "active_slot_id": "s1",
            "attach_active_slot_image": True,
        },
    )
    assert r_vis.status_code == 200, r_vis.text
    assert r_vis.json()["vision_attached"] is True
    sys_vis = writer.calls[-1]["messages"][0]["content"]
    assert "Writing Pacing Mode: full_issue" in sys_vis
    assert "Vision Context: ATTACHED — COMIC PANEL (Page 1" in sys_vis
    assert "NOT a cast sheet" in sys_vis
    assert "pinned_cast=['nova']" in sys_vis
    assert "last_render_refs=['cast/nova_base.png']" in sys_vis

    # When vision toggle is off, reason reflects toggle off
    r_off = client.post(
        "/api/projects/cowrite-vis/showrunner/turn",
        json={
            "prompt": "Just checking text prompts.",
            "active_page_number": 1,
            "active_slot_id": "s1",
            "attach_active_slot_image": False,
        },
    )
    assert r_off.status_code == 200, r_off.text
    assert r_off.json()["vision_attached"] is False
    sys_off = writer.calls[-1]["messages"][0]["content"]
    assert "Vision Context: NOT ATTACHED (vision toggle off)" in sys_off


def test_wave4_tiiny_art_mode_contention_polling_and_fallback(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Tiiny Art Mode contention polls up to 20s with SSE status, falls back to non-Tiiny writer, or returns clean busy reply."""
    import panelpress.showrunner as sr

    client = _make_studio_client(
        tmp_path,
        extra_engines_yaml=(
            "  - id: backup-lm\n"
            "    name: Backup LM Studio\n"
            "    role: writer\n"
            "    adapter: lm_studio\n"
            "    endpoint: http://127.0.0.1:1234/v1\n"
            "    default_model: qwen-backup\n"
            "    enabled: true\n"
        ),
    )
    reg = client.app.state.engine_registry
    sse_bus = client.app.state.sse_bus

    tiiny_writer = _ScriptedWriter([{"content": "Tiiny resumed cleanly after render!"}], mode="tiiny_ai")
    backup_writer = _ScriptedWriter([{"content": "Backup writer handled the turn cleanly."}], mode="lm_studio")
    reg.register_writer_adapter("tiiny_ai", tiiny_writer)
    reg.register_writer_adapter("lm_studio", backup_writer)

    client.post(
        "/api/projects",
        json={
            "slug": "tiiny-busy",
            "title": "Tiiny Busy",
            "default_writer_engine_id": "tiiny-writer",
        },
    )
    ch = sse_bus.channel("tiiny-busy")

    # 1. Art mode active for 2 polls then clears -> Tiiny succeeds and SSE waiting step emitted
    monkeypatch.setattr(sr, "_TIINY_ART_WAIT_POLL_SEC", 0.01)
    monkeypatch.setattr(sr, "_TIINY_ART_WAIT_TIMEOUT_SEC", 0.1)
    art_checks = {"n": 0}

    def _clears_soon() -> bool:
        art_checks["n"] += 1
        return art_checks["n"] <= 2

    monkeypatch.setattr(sr, "is_tiiny_art_mode_active", _clears_soon)
    r1 = client.post(
        "/api/projects/tiiny-busy/showrunner/turn",
        json={"prompt": "Outline page 1"},
    )
    assert r1.status_code == 200, r1.text
    assert r1.json()["content"] == "Tiiny resumed cleanly after render!"
    assert len(tiiny_writer.calls) == 1
    wait_events = [
        ev.data
        for ev in ch.buffered_events()
        if ev.event == "showrunner.step" and ev.data.get("phase") == "waiting"
    ]
    assert any("Waiting for image generator to finish on local NPU" in str(d.get("label")) for d in wait_events)

    # 2. Art mode stays active past timeout and req.engine_id is unset -> falls back to backup non-Tiiny writer
    #    and never bleeds req.model across step 1 or step 2+ of the fallback writer.
    monkeypatch.setattr(sr, "is_tiiny_art_mode_active", lambda: True)
    backup_writer.calls.clear()
    backup_writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "fb_step1",
                    "type": "function",
                    "function": {
                        "name": "inspect_studio_state",
                        "arguments": "{}",
                    },
                }
            ]
        },
        {"content": "Backup writer handled the 2-step turn cleanly."},
    ]
    r2 = client.post(
        "/api/projects/tiiny-busy/showrunner/turn",
        json={"prompt": "Inspect and write dialogue for s1", "model": "tiiny-only-vlm"},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["content"] == "Backup writer handled the 2-step turn cleanly."
    assert len(backup_writer.calls) == 2
    assert backup_writer.calls[0]["model"] is None
    assert backup_writer.calls[1]["model"] is None

    # 3. Explicit engine_id="tiiny-writer" while Tiiny raises TiinyBusyError -> clean non-500 busy reply
    tiiny_busy = _ScriptedWriter([{"raise": TiinyBusyError("NPU busy")}], mode="tiiny_ai")
    reg.register_writer_adapter("tiiny_ai", tiiny_busy)
    monkeypatch.setattr(sr, "is_tiiny_art_mode_active", lambda: False)
    r3 = client.post(
        "/api/projects/tiiny-busy/showrunner/turn",
        json={"prompt": "Hello?", "engine_id": "tiiny-writer"},
    )
    assert r3.status_code == 200, r3.text
    b3 = r3.json()
    assert b3["mode"] == "offline_fallback"
    assert "local NPU is currently busy generating panel artwork" in b3["content"]

    # 4. Cancelling while waiting on Tiiny Art Mode aborts immediately without sleeping 20s
    import threading
    import time

    monkeypatch.setattr(sr, "_TIINY_ART_WAIT_TIMEOUT_SEC", 20.0)
    monkeypatch.setattr(sr, "_TIINY_ART_WAIT_POLL_SEC", 1.0)
    monkeypatch.setattr(sr, "is_tiiny_art_mode_active", lambda: True)

    def _cancel_soon() -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if sr.cancel_active_turn("tiiny-busy", "turn_tiiny_cancel") > 0:
                return
            time.sleep(0.02)

    t_cancel = threading.Thread(target=_cancel_soon, daemon=True)
    t_cancel.start()
    t_start = time.monotonic()
    r4 = client.post(
        "/api/projects/tiiny-busy/showrunner/turn",
        json={"prompt": "Outline page 2", "turn_id": "turn_tiiny_cancel"},
    )
    elapsed_cancel = time.monotonic() - t_start
    t_cancel.join(timeout=2.0)
    assert r4.status_code == 200, r4.text
    assert r4.json()["cancelled"] is True
    assert elapsed_cancel < 3.0


def test_wave4_composite_and_pdf_export_forward_cast_names_and_clean_summary(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """_composite_single_page and _export_pdf_all forward cast_names and export_pdf uses creator-friendly copy."""
    import panelpress.showrunner as sr

    client = _make_studio_client(tmp_path)
    store = client.app.state.project_store
    sse_bus = client.app.state.sse_bus
    cfg_mgr = client.app.state.config_manager
    reg = client.app.state.engine_registry
    ren_svc = client.app.state.render_service

    client.post("/api/projects", json={"slug": "cast-comp", "title": "Cast Comp"})
    with store.get_lock("cast-comp"):
        pr = store.get_project("cast-comp")
        pr.cast["captain_nova"] = CastMember(
            id="captain_nova",
            name="Captain Nova",
            canonical_hair_lock="short silver hair",
        )
        store.save_project(pr)

    seen_cast_names: list[dict[str, str] | None] = []
    real_render_koma_page = sr.render_koma_page

    def _spy_render_koma_page(*args: Any, **kwargs: Any) -> str:
        seen_cast_names.append(kwargs.get("cast_names"))
        return real_render_koma_page(*args, **kwargs)

    monkeypatch.setattr(sr, "render_koma_page", _spy_render_koma_page)

    sr._composite_single_page("cast-comp", 1, project_store=store, sse_bus=sse_bus)
    assert seen_cast_names[-1] == {"captain_nova": "Captain Nova"}

    act_pdf = PlannedAction(
        action_id="act_pdf_1",
        kind="edit_layout",
        summary="Export Print-Ready PDF",
        tool_name="render_and_composite",
        tool_args={"action": "export_pdf"},
    )
    pdf_res = sr._execute_single_action(
        act_pdf,
        slug="cast-comp",
        override_locked=False,
        config_manager=cfg_mgr,
        project_store=store,
        sse_bus=sse_bus,
        engine_registry=reg,
        render_service=ren_svc,
    )
    assert seen_cast_names[-1] == {"captain_nova": "Captain Nova"}
    assert pdf_res["summary"] == "Exported Print-Ready PDF"


def test_wardrobe_state_prompt_replaces_reference_outfit_instead_of_copying() -> None:
    from panelpress.charsheet_kit import craft_charsheet_prompts

    for layout, angle in (("portrait", "sheet"), ("turnaround", "sheet"), ("portrait", "side"), ("portrait", "back")):
        pos_override, _ = craft_charsheet_prompts(
            name="Kaito Ren",
            canonical_hair_lock="dark tousled hair, amber eyes",
            default_wardrobe="hooded deep-crimson ritual ferryman cloak with silver rune trim",
            accessories="silver toll-bell pendant",
            family="flux_kontext",
            sheet_layout=layout,
            view_angle=angle,
            has_reference=True,
            is_wardrobe_override=True,
        )
        assert "COMPLETELY REPLACING" in pos_override
        assert "Do NOT copy the old outfit from Reference Image 1" in pos_override
        assert "preserving identical face, hair, outfit" not in pos_override
        assert "deep-crimson ritual ferryman cloak" in pos_override

    pos_same, _ = craft_charsheet_prompts(
        name="Kaito Ren",
        canonical_hair_lock="dark tousled hair, amber eyes",
        default_wardrobe="charcoal courier coat",
        family="flux_kontext",
        sheet_layout="portrait",
        has_reference=True,
        is_wardrobe_override=False,
    )
    assert "preserving identical face, hair, outfit, and style" in pos_same
