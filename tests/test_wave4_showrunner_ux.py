"""Wave 4 tests: Showrunner SSE live step signposts during multi-step tool turns."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from fastapi.testclient import TestClient

from panelpress.adapters.base import EngineProbeResult
from panelpress.app import create_app
from panelpress.models import EngineConfig


class _StepScriptedWriter:
    adapter_type: ClassVar[str] = "lm_studio"

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps = list(steps)

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            models=["qwen4"],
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
        nxt = self.steps.pop(0) if self.steps else {"content": "Finished."}
        return {
            "model": nxt.get("model", model or "qwen4"),
            "content": nxt.get("content", ""),
            "reasoning": nxt.get("reasoning"),
            "mode": self.adapter_type,
            "tool_calls": nxt.get("tool_calls", []),
        }


def test_showrunner_emits_live_step_signpost_sse_events(tmp_path: Path) -> None:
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
        "  - id: writer-lm\n"
        "    name: Writer LM\n"
        "    role: writer\n"
        "    adapter: lm_studio\n"
        "    endpoint: http://127.0.0.1:1234/v1\n"
        "    default_model: qwen4\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    client = TestClient(app)

    writer = _StepScriptedWriter(
        [
            {
                "reasoning": "Checking current comic layout",
                "tool_calls": [
                    {
                        "id": "call_step_1",
                        "type": "function",
                        "function": {
                            "name": "inspect_studio_state",
                            "arguments": json.dumps({"page_number": 1}),
                        },
                    }
                ],
            },
            {"content": "Ready to write Page 1."},
        ]
    )
    app.state.engine_registry.register_writer_adapter("lm_studio", writer)

    cr = client.post(
        "/api/projects",
        json={
            "slug": "wave4-steps",
            "title": "Wave 4 Steps",
            "default_writer_engine_id": "writer-lm",
        },
    )
    assert cr.status_code == 201, cr.text

    turn_res = client.post(
        "/api/projects/wave4-steps/showrunner/turn",
        json={"prompt": "Inspect the project state.", "turn_id": "turn_wave4_1"},
    )
    assert turn_res.status_code == 200, turn_res.text

    step_events = [
        ev.data
        for ev in app.state.sse_bus.channel("wave4-steps").buffered_events()
        if ev.event == "showrunner.step"
    ]
    assert len(step_events) >= 3
    phases = [str(ev.get("phase")) for ev in step_events]
    labels = [str(ev.get("label")) for ev in step_events]
    assert phases == ["thinking", "tool_call", "thinking"]
    assert any("Thinking · Step 1" in lbl for lbl in labels)
    assert any("Running inspect_studio_state" in lbl for lbl in labels)
    assert all(ev.get("turn_id") == "turn_wave4_1" for ev in step_events)


def test_hyperreal_gta6_prompt_routing_showrunner_balloon_style_and_bw_cover(tmp_path: Path) -> None:
    from PIL import Image

    from panelpress.adapters.drawthings_client import compile_drawthings_prompt
    from panelpress.compositor.koma import render_front_cover_overlay
    from panelpress.showrunner import SHOWRUNNER_TOOLS

    pos_cp, neg_cp = compile_drawthings_prompt(
        positive="Kael sprinting in neon rain",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        has_references=True,
        art_style="hyperrealistic cyberpunk 35mm anamorphic film still, ray-traced reflections",
    )
    assert "hyperrealistic 35mm cinematic film frame" in pos_cp
    assert "anime comic panel illustration" not in pos_cp
    assert "Visual aesthetic: hyperrealistic cyberpunk" in pos_cp
    assert "anime, cel shaded" in neg_cp
    assert "photorealistic, 3d, realistic" not in neg_cp

    pos_gta, neg_gta = compile_drawthings_prompt(
        positive="Lucia leaning by pink sunset convertible",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        has_references=True,
        art_style="GTA 6 Vice City Rockstar key art aesthetic, glossy semi-photorealistic painted realism",
    )
    assert "glossy cinematic key-art comic panel" in pos_gta
    assert "anime comic panel illustration" not in pos_gta
    assert "photorealistic, 3d, realistic" not in neg_gta

    pos_env, _ = compile_drawthings_prompt(
        positive="Rainy neon rooftop skyline",
        panel_type="environment",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        art_style="hyperrealistic cyberpunk 35mm film still",
    )
    assert "Visual aesthetic: hyperrealistic cyberpunk" in pos_env

    write_tool = next(t for t in SHOWRUNNER_TOOLS if t["function"]["name"] == "write_page_panels")
    balloon_props = (
        write_tool["function"]["parameters"]["properties"]["panels"]["additionalProperties"][
            "properties"
        ]["balloons"]["items"]["properties"]
    )
    assert balloon_props["style"]["enum"] == ["speech", "thought", "shout", "whisper"]

    im = Image.new("RGB", (1280, 1816), (20, 20, 20))
    render_front_cover_overlay(
        im,
        {"template_id": "front_cover_hero", "cover_meta": {"cover_title": "TEST NOIR"}},
        "TEST NOIR",
        render_mode="bw_manga",
    )
    im.save(tmp_path / "bw_cover.png")
    assert (tmp_path / "bw_cover.png").is_file()


def test_cast_sheet_model_follows_project_swap_and_non_anime_art_style(tmp_path: Path) -> None:
    from panelpress.models import CastMember

    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: dt-node\n"
        "    name: Draw Things Node\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: 127.0.0.1:7859\n"
        "    default_model: nova_anime_xl_f16.ckpt\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    client = TestClient(app)
    store = app.state.project_store

    class _StubDtAdapter:
        adapter_type: ClassVar[str] = "draw_things_grpc"

        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id,
                adapter=eng.adapter,
                status="online",
                online=True,
                models=["nova_anime_xl_f16.ckpt", "qwen_image_2.1_turbo_q8p.ckpt"],
            )

    app.state.engine_registry.register_image_adapter("draw_things_grpc", _StubDtAdapter())
    probe_r = client.post("/api/engines/dt-node/probe")
    assert probe_r.status_code == 200, probe_r.text

    proj = store.create_project(
        slug="cast-model-routing",
        title="Cast Model Routing",
        default_image_engine_id="dt-node",
    )
    proj.cast["vex"] = CastMember(
        id="vex",
        name="Vex",
        art_style="hyperrealistic cyberpunk 35mm anamorphic film still, not anime",
    )
    store.save_project(proj)

    # Case 1: non-anime art_style automatically upgrades nova_anime_xl -> qwen_image_2.1
    r_auto = client.post("/api/projects/cast-model-routing/cast/vex/sheet/preview", json={})
    assert r_auto.status_code == 200, r_auto.text
    assert r_auto.json()["model"] == "qwen_image_2.1_turbo_q8p.ckpt"

    # Case 2: explicit project slot model set by swap_models wins even without art_style tokens
    proj = store.get_project("cast-model-routing")
    proj.cast["vex"].art_style = "clean studio portrait"
    proj.pages[0].slots["s1"].model = "qwen_image_2.1_turbo_q8p.ckpt"
    store.save_project(proj)
    r_swapped = client.post("/api/projects/cast-model-routing/cast/vex/sheet/preview", json={})
    assert r_swapped.status_code == 200, r_swapped.text
    assert r_swapped.json()["model"] == "qwen_image_2.1_turbo_q8p.ckpt"
