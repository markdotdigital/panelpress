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
