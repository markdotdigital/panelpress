"""Tests for character-sheets-first bias and auto-prerequisite cast sheet rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.base import (
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
)
from panelpress.app import create_app
from panelpress.models import Balloon, CastMember, EngineConfig
from panelpress.showrunner import _build_system_prompt


class _FakeCaptureImageAdapter:
    adapter_type: ClassVar[str] = "draw_things_grpc"

    def __init__(self) -> None:
        self.requests: list[AdapterRenderRequest] = []

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: Any = None,
    ) -> AdapterRenderResult:
        del emit_event
        self.requests.append(req)
        req.out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (req.width, req.height), (210, 190, 170)).save(req.out_path)
        return AdapterRenderResult(
            render_id=req.render_id,
            engine_id=engine.id,
            image_path=req.out_path,
            seed=req.seed,
            width=req.width,
            height=req.height,
            model=req.model or engine.default_model or "nova_anime_xl_f16.ckpt",
        )


class _FakeDedicatedTiinyAdapter:
    adapter_type: ClassVar[str] = "tiiny_ai"

    def __init__(self) -> None:
        self.requests: list[AdapterRenderRequest] = []

    def resolve_charsheet_model(self, _engine: EngineConfig) -> str:
        return "YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet"

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: Any = None,
    ) -> AdapterRenderResult:
        del emit_event
        self.requests.append(req)
        req.out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (req.width, req.height), (245, 245, 245)).save(req.out_path)
        return AdapterRenderResult(
            render_id=req.render_id,
            engine_id=engine.id,
            image_path=req.out_path,
            seed=req.seed,
            width=req.width,
            height=req.height,
            model=req.model,
        )


class _FakeWriterAdapter:
    adapter_type: ClassVar[str] = "lm_studio"

    def __init__(self, steps: list[dict[str, Any]] | None = None) -> None:
        self.steps = list(steps or [])

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            models=["qwen3-coder"],
        )

    def chat(
        self,
        engine: EngineConfig,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del engine, messages, tools, kwargs
        if not self.steps:
            return {"model": model or "qwen3-coder", "content": "Done.", "mode": "lm_studio", "tool_calls": []}
        nxt = self.steps.pop(0)
        return {
            "model": nxt.get("model", model or "qwen3-coder"),
            "content": nxt.get("content", ""),
            "raw_content": nxt.get("content", ""),
            "tool_calls": nxt.get("tool_calls", []),
            "mode": "lm_studio",
        }


def _make_studio_app(
    tmp_path: Path,
    *,
    extra_yaml: str = "",
) -> TestClient:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: dt-img\n"
        "    name: DT Img\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    default_model: nova_anime_xl_f16.ckpt\n"
        "    enabled: true\n"
        + extra_yaml,
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def test_render_slot_auto_generates_missing_cast_sheets_and_reuses_them(tmp_path: Path) -> None:
    client = _make_studio_app(
        tmp_path,
        extra_yaml=(
            "  - id: piper-tiiny\n"
            "    name: Piper Tiiny\n"
            "    role: both\n"
            "    adapter: tiiny_ai\n"
            "    endpoint: http://127.0.0.1:18843\n"
            "    enabled: true\n"
        ),
    )
    dt_capture = _FakeCaptureImageAdapter()
    tiiny_charsheet = _FakeDedicatedTiinyAdapter()
    client.app.state.engine_registry.register_image_adapter("draw_things_grpc", dt_capture)
    client.app.state.engine_registry.register_image_adapter("tiiny_ai", tiiny_charsheet)

    assert (
        client.post(
            "/api/projects",
            json={
                "slug": "auto-cs",
                "title": "Auto CS",
                "default_image_engine_id": "dt-img",
                "initial_template": "turning_point_4panel",
            },
        ).status_code
        == 201
    )
    assert (
        client.patch(
            "/api/projects/auto-cs",
            json={
                "cast": {
                    "papa_bear": {
                        "id": "papa_bear",
                        "name": "Papa Bear",
                        "canonical_hair_lock": "tall brown grizzly bear",
                        "default_wardrobe": "blue plaid vest",
                    },
                    "goldilocks": {
                        "id": "goldilocks",
                        "name": "Goldilocks",
                        "canonical_hair_lock": "golden curls",
                        "default_wardrobe": "sky-blue dress",
                    },
                }
            },
        ).status_code
        == 200
    )
    assert (
        client.patch(
            "/api/projects/auto-cs/pages/1",
            json={
                "slots": {
                    "s1": {
                        "panel_type": "character",
                        "character_profile_ids": ["papa_bear"],
                        "chunks": ["Papa Bear standing in doorway", "blue plaid vest", "", "cabin"],
                    },
                    "s2": {
                        "panel_type": "character",
                        "chunks": ["Papa Bear smiling warmly", "blue plaid vest", "", "kitchen"],
                    },
                    "s3": {
                        "panel_type": "character",
                        "chunks": ["Kitchen table", "", "", "warm morning"],
                        "balloons": [{"speaker": "Goldilocks", "text": "Breakfast is ready!"}],
                    },
                    "s4": {
                        "panel_type": "environment",
                        "character_profile_ids": ["papa_bear"],
                        "chunks": ["Quiet pine forest", "", "", "sunlit trees, no humans"],
                    },
                }
            },
        ).status_code
        == 200
    )

    # 1. Blueprint renders NEVER auto-generate cast sheets
    bp_res = client.post(
        "/api/projects/auto-cs/slots/s1/render?page_number=1",
        json={"engine_id": "blueprint-local"},
    )
    assert bp_res.status_code == 200, bp_res.text
    assert bp_res.json()["generated_cast_sheets"] == []
    assert len(tiiny_charsheet.requests) == 0

    # 2. Real render on s1 auto-generates Papa Bear's sheet via dedicated charsheet engine FIRST
    r1 = client.post(
        "/api/projects/auto-cs/slots/s1/render?page_number=1",
        json={"engine_id": "dt-img"},
    )
    assert r1.status_code == 200, r1.text
    r1_body = r1.json()
    assert len(r1_body["generated_cast_sheets"]) == 1
    assert r1_body["generated_cast_sheets"][0]["profile_id"] == "papa_bear"
    assert r1_body["generated_cast_sheets"][0]["engine_id"] == "piper-tiiny"
    assert len(tiiny_charsheet.requests) == 1
    assert tiiny_charsheet.requests[0].panel_id == "cast_papa_bear"
    assert len(dt_capture.requests) == 1
    assert len(dt_capture.requests[0].reference_images) == 1
    assert dt_capture.requests[0].reference_images[0].name.startswith("papa_bear_sheet_")

    # Verify SSE telemetry emitted cast_sheet.auto_generating and cast_sheet.generated
    events = [ev.event for ev in client.app.state.sse_bus.channel("auto-cs").buffered_events()]
    assert "cast_sheet.auto_generating" in events
    assert "cast_sheet.generated" in events

    # 3. Second slot mentioning Papa Bear reuses persisted sheet without re-generating
    r2 = client.post(
        "/api/projects/auto-cs/slots/s2/render?page_number=1",
        json={"engine_id": "dt-img"},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["generated_cast_sheets"] == []
    assert len(tiiny_charsheet.requests) == 1
    assert len(dt_capture.requests) == 2
    assert len(dt_capture.requests[1].reference_images) == 1

    # 4. ensure_cast_sheets=False skips auto-generation even if Goldilocks has no sheet
    r3_skip = client.post(
        "/api/projects/auto-cs/slots/s3/render?page_number=1",
        json={"engine_id": "dt-img", "ensure_cast_sheets": False},
    )
    assert r3_skip.status_code == 200, r3_skip.text
    assert r3_skip.json()["generated_cast_sheets"] == []
    assert len(tiiny_charsheet.requests) == 1

    # 5. Environment slot s4 skips auto-generation even when character_profile_ids is set
    r4_env = client.post(
        "/api/projects/auto-cs/slots/s4/render?page_number=1",
        json={"engine_id": "dt-img"},
    )
    assert r4_env.status_code == 200, r4_env.text
    assert r4_env.json()["generated_cast_sheets"] == []

    # 6. Dialogue speaker mention on s3 triggers Goldilocks sheet generation when ensure_cast_sheets=True
    r3_auto = client.post(
        "/api/projects/auto-cs/slots/s3/render?page_number=1",
        json={"engine_id": "dt-img"},
    )
    assert r3_auto.status_code == 200, r3_auto.text
    assert len(r3_auto.json()["generated_cast_sheets"]) == 1
    assert r3_auto.json()["generated_cast_sheets"][0]["profile_id"] == "goldilocks"
    assert len(tiiny_charsheet.requests) == 2


def test_render_slot_fallback_engine_single_cast_and_fail_fast(tmp_path: Path) -> None:
    """Fallback to slot's image engine when no dedicated charsheet engine exists + fail-fast before sheet gen."""
    client = _make_studio_app(tmp_path)
    dt_capture = _FakeCaptureImageAdapter()
    client.app.state.engine_registry.register_image_adapter("draw_things_grpc", dt_capture)

    assert (
        client.post(
            "/api/projects",
            json={
                "slug": "fallback-cs",
                "title": "Fallback CS",
                "default_image_engine_id": "dt-img",
                "initial_template": "turning_point_4panel",
            },
        ).status_code
        == 201
    )
    assert (
        client.patch(
            "/api/projects/fallback-cs",
            json={
                "cast": {
                    "goldi": {
                        "id": "goldi",
                        "name": "Goldilocks",
                        "canonical_hair_lock": "golden curls",
                    }
                }
            },
        ).status_code
        == 200
    )

    # 1. Fail-fast 422 on empty prompt BEFORE generating any cast sheets
    empty_res = client.post(
        "/api/projects/fallback-cs/slots/s1/render?page_number=1",
        json={"engine_id": "dt-img", "require_prompt": True},
    )
    assert empty_res.status_code == 422
    assert len(dt_capture.requests) == 0

    # 2. Fail-fast 409 on locked slot BEFORE generating any cast sheets
    assert (
        client.patch(
            "/api/projects/fallback-cs/pages/1",
            json={
                "slots": {
                    "s1": {"chunks": ["Girl walking through woods", "", "", "forest"]},
                    "s2": {"locked": True, "chunks": ["Locked panel", "", "", "forest"]},
                }
            },
        ).status_code
        == 200
    )
    locked_res = client.post(
        "/api/projects/fallback-cs/slots/s2/render?page_number=1",
        json={"engine_id": "dt-img"},
    )
    assert locked_res.status_code == 409
    assert len(dt_capture.requests) == 0

    # 3. Single-cast fallback on unpinned s1 uses dt-img to render cast sheet first, then s1
    ok_res = client.post(
        "/api/projects/fallback-cs/slots/s1/render?page_number=1",
        json={"engine_id": "dt-img", "require_prompt": True},
    )
    assert ok_res.status_code == 200, ok_res.text
    body = ok_res.json()
    assert len(body["generated_cast_sheets"]) == 1
    assert body["generated_cast_sheets"][0]["engine_id"] == "dt-img"
    assert [r.panel_id for r in dt_capture.requests] == ["cast_goldi", "p1_s1"]
    assert len(dt_capture.requests[1].reference_images) == 1


def test_showrunner_prompt_sheets_indicator_and_deterministic_prerequisite_ordering(
    tmp_path: Path,
) -> None:
    client = _make_studio_app(
        tmp_path,
        extra_yaml=(
            "  - id: writer-lm\n"
            "    name: Writer LM\n"
            "    role: writer\n"
            "    adapter: lm_studio\n"
            "    endpoint: http://127.0.0.1:1234\n"
            "    default_model: qwen3-coder\n"
            "    enabled: true\n"
            "  - id: dt-prot\n"
            "    name: Protected DT\n"
            "    role: image\n"
            "    adapter: draw_things_grpc\n"
            "    endpoint: workstation.local:7859\n"
            "    default_model: nova_anime_xl_f16.ckpt\n"
            "    enabled: true\n"
            "    guard_policy:\n"
            "      require_human_approval: true\n"
        ),
    )
    dt_capture = _FakeCaptureImageAdapter()
    writer = _FakeWriterAdapter()
    client.app.state.engine_registry.register_image_adapter("draw_things_grpc", dt_capture)
    client.app.state.engine_registry.register_writer_adapter("lm_studio", writer)

    assert (
        client.post(
            "/api/projects",
            json={
                "slug": "sr-prereq",
                "title": "SR Prereq",
                "default_image_engine_id": "dt-img",
                "default_writer_engine_id": "writer-lm",
                "autonomy_level": 4,
                "initial_template": "turning_point_4panel",
            },
        ).status_code
        == 201
    )
    store = client.app.state.project_store
    pdir = store.project_dir("sr-prereq")
    existing_sheet = pdir / "cast" / "existing.png"
    existing_sheet.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (255, 255, 255)).save(existing_sheet)

    assert (
        client.patch(
            "/api/projects/sr-prereq",
            json={
                "cast": {
                    "hero": {
                        "id": "hero",
                        "name": "Hero",
                        "canonical_hair_lock": "spiky black hair",
                        "default_wardrobe": "red scarf",
                    },
                    "mentor": {
                        "id": "mentor",
                        "name": "Mentor",
                        "canonical_hair_lock": "silver beard",
                        "sheet_paths": ["cast/existing.png"],
                    },
                }
            },
        ).status_code
        == 200
    )

    # 1. System prompt explicitly flags missing vs existing cast sheets
    proj = store.get_project("sr-prereq")
    proj.pages[0].slots["s1"].character_profile_ids = ["hero"]
    proj.pages[0].slots["s1"].chunks = ["Hero running", "red scarf", "", "alley"]
    proj.pages[0].slots["s1"].balloons = [Balloon(speaker="Hero", text="Run!")]
    assert isinstance(proj.cast["hero"], CastMember)
    sys_prompt = _build_system_prompt(proj, autonomy=4, active_page=1, active_slot="s1")
    assert "hero (Hero): hair=spiky black hair; wardrobe=red scarf; acc=-; sheets=MISSING" in sys_prompt
    assert "mentor (Mentor): hair=silver beard; wardrobe=-; acc=-; sheets=1" in sys_prompt

    # 2. When LLM stages render_slot without render_cast_sheet on non-blueprint engine,
    # Showrunner prepends render_cast_sheet BEFORE render_slot and executes in order at L4.
    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "w1",
                    "type": "function",
                    "function": {
                        "name": "update_panel_slot",
                        "arguments": json.dumps(
                            {
                                "page_number": 1,
                                "slot_id": "s1",
                                "character_profile_ids": ["hero"],
                                "chunk1_identity": "Hero running",
                                "chunk2_wardrobe": "red scarf",
                            }
                        ),
                    },
                },
                {
                    "id": "r1",
                    "type": "function",
                    "function": {
                        "name": "render_and_composite",
                        "arguments": json.dumps(
                            {"action": "render_slot", "page_number": 1, "slot_id": "s1"}
                        ),
                    },
                },
            ]
        },
        {"content": "Rendered s1."},
    ]
    turn1 = client.post(
        "/api/projects/sr-prereq/showrunner/turn",
        json={"prompt": "Render s1 with Hero", "autonomy_level": 4},
    )
    assert turn1.status_code == 200, turn1.text
    b1 = turn1.json()
    assert b1["auto_applied"] is True
    actions1 = b1["plan"]["actions"]
    assert [a["tool_name"] for a in actions1] == [
        "update_panel_slot",
        "render_and_composite",
        "render_and_composite",
    ]
    assert actions1[1]["tool_args"]["action"] == "render_cast_sheet"
    assert actions1[1]["tool_args"]["profile_id"] == "hero"
    assert actions1[1]["diff_preview"]["auto_prerequisite"] is True
    assert actions1[2]["tool_args"]["action"] == "render_slot"
    assert [r.panel_id for r in dt_capture.requests] == ["cast_hero", "p1_s1"]
    assert len(dt_capture.requests[1].reference_images) == 1

    # 3. Blueprint engine does NOT get auto_prerequisite cast sheet injected
    assert (
        client.patch(
            "/api/projects/sr-prereq",
            json={
                "cast": {
                    "villain": {
                        "id": "villain",
                        "name": "Villain",
                        "canonical_hair_lock": "tall top hat",
                    }
                }
            },
        ).status_code
        == 200
    )
    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "bp1",
                    "type": "function",
                    "function": {
                        "name": "render_and_composite",
                        "arguments": json.dumps(
                            {
                                "action": "render_slot",
                                "page_number": 1,
                                "slot_id": "s2",
                                "engine_id": "blueprint-local",
                            }
                        ),
                    },
                }
            ]
        },
        {"content": "Blueprint rendered."},
    ]
    turn_bp = client.post(
        "/api/projects/sr-prereq/showrunner/turn",
        json={"prompt": "Blueprint s2", "autonomy_level": 4},
    )
    assert turn_bp.status_code == 200, turn_bp.text
    actions_bp = turn_bp.json()["plan"]["actions"]
    assert len(actions_bp) == 1
    assert actions_bp[0]["tool_args"]["action"] == "render_slot"

    # 4. If LLM stages render_cast_sheet AFTER render_slot, plan hoists it ahead without duplicating
    # and if targeting Protected Node without lease, plan pauses for approval.
    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "u2",
                    "type": "function",
                    "function": {
                        "name": "update_panel_slot",
                        "arguments": json.dumps(
                            {
                                "page_number": 1,
                                "slot_id": "s2",
                                "character_profile_ids": ["villain"],
                                "chunk1_identity": "Villain laughing",
                            }
                        ),
                    },
                },
                {
                    "id": "r2",
                    "type": "function",
                    "function": {
                        "name": "render_and_composite",
                        "arguments": json.dumps(
                            {
                                "action": "render_slot",
                                "page_number": 1,
                                "slot_id": "s2",
                                "engine_id": "dt-prot",
                            }
                        ),
                    },
                },
                {
                    "id": "cs_late",
                    "type": "function",
                    "function": {
                        "name": "render_and_composite",
                        "arguments": json.dumps(
                            {
                                "action": "render_cast_sheet",
                                "profile_id": "villain",
                                "engine_id": "dt-prot",
                            }
                        ),
                    },
                },
            ]
        },
        {"content": "Staged s2 and Villain sheet."},
    ]
    turn_hoist = client.post(
        "/api/projects/sr-prereq/showrunner/turn",
        json={"prompt": "Render s2 on dt-prot", "autonomy_level": 4},
    )
    assert turn_hoist.status_code == 200, turn_hoist.text
    b_hoist = turn_hoist.json()
    assert b_hoist["auto_applied"] is False
    assert b_hoist["plan"]["requires_approval"] is True
    hoist_actions = b_hoist["plan"]["actions"]
    assert [a["tool_args"]["action"] for a in hoist_actions[1:]] == [
        "render_cast_sheet",
        "render_slot",
    ]
    assert hoist_actions[1]["requires_protected_node"] is True
    assert hoist_actions[2]["requires_protected_node"] is True
