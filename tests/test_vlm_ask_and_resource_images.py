"""``image_block='resource'`` embedded-resource images + the read-only ``ask_vlm_about_image`` tool.

Fully offline: the VLM is a fake writer adapter registered on the app's engine registry.
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from panelpress.adapters.base import EngineProbeResult, WriterEngineAdapter
from panelpress.mcp_server import MCP_TOOLS
from panelpress.models import EngineConfig
from test_mcp_server import _call_tool, _make_studio_client, _parse_text_json

VLM_ENGINES_YAML = (
    "  - id: fake-vlm\n"
    "    name: Fake VLM\n"
    "    role: writer\n"
    "    adapter: openai_compat\n"
    "    enabled: true\n"
    "    endpoint: http://127.0.0.1:1\n"
    "    default_model: fake-vl-9b\n"
    "    extra:\n"
    "      vlm_models: [fake-vl-9b]\n"
)

GOOD_JSON = json.dumps(
    {
        "answer": "Three fingers are visible.",
        "observations": ["left hand partially cropped", "  "],
        "confidence": "high",
        "issues": [
            {"kind": "anatomy", "location_hint": "left hand", "severity": "high"},
            {"kind": "odd", "location_hint": "bg", "severity": "catastrophic"},
            "not-a-dict",
        ],
    }
)


class _FakeVlm(WriterEngineAdapter):
    """Records every chat call (messages + kwargs) and replies with ``reply`` or raises."""

    def __init__(self, reply: str = GOOD_JSON, fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            models=["fake-vl-9b"],
            vlm_models=["fake-vl-9b"],
            loaded_models=["fake-vl-9b"],
        )

    def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if self.fail:
            raise RuntimeError("VLM exploded: secret-internal-detail")
        return {"content": self.reply, "model": "fake-vl-9b"}

    def sent_image_size(self, call_index: int = -1) -> tuple[int, int]:
        user = self.calls[call_index]["messages"][-1]["content"]
        url = next(p["image_url"]["url"] for p in user if p.get("type") == "image_url")
        raw = base64.b64decode(url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as im:
            return im.size

    def sent_question(self, call_index: int = -1) -> str:
        user = self.calls[call_index]["messages"][-1]["content"]
        return next(p["text"] for p in user if p.get("type") == "text")


def _vlm_client(tmp_path: Path, fake: _FakeVlm) -> Any:
    client = _make_studio_client(tmp_path, VLM_ENGINES_YAML)
    client.app.state.engine_registry.register_writer_adapter("openai_compat", fake)  # type: ignore[attr-defined]
    return client


def _write_image(tmp_path: Path, slug: str, rel: str, size: tuple[int, int] = (1000, 1400)) -> Path:
    target = tmp_path / "projects" / slug / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    img = Image.effect_noise(size, 40).convert("RGB")
    img.save(target, format="PNG")
    return target


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _mk_project(client: Any, slug: str = "va") -> None:
    out = _call_tool(client, "create_project", {"slug": slug, "title": slug.upper(), "include_covers": False})
    assert out["isError"] is False, out


def _blocks(result: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [c for c in result["content"] if c["type"] == kind]


def _poll_job(client: Any, job_id: str, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        data = _parse_text_json(_call_tool(client, "get_job_status", {"job_id": job_id}))
        if data["status"] != "running" or time.monotonic() > deadline:
            return data
        time.sleep(0.05)


# ---------------------------------------------------------------------------
# Feature 1: image_block
# ---------------------------------------------------------------------------


def test_default_image_block_is_unchanged(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")

    implicit = _call_tool(client, "inspect_image", {"slug": "va", "rel_path": "pages/p.png"})
    explicit = _call_tool(
        client, "inspect_image", {"slug": "va", "rel_path": "pages/p.png", "image_block": "image"}
    )
    assert [c["type"] for c in implicit["content"]] == ["text", "image"]
    meta = json.loads(implicit["content"][0]["text"])
    assert "image_block" not in meta
    assert implicit == explicit  # byte-identical, incl. meta text and base64 payload


def test_inspect_image_resource_shape(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    _mk_project(client)
    _write_image(tmp_path, "va", "panels/p1_s1_ren_abc.png")
    base = _call_tool(client, "inspect_image", {"slug": "va", "rel_path": "panels/p1_s1_ren_abc.png"})

    res = _call_tool(
        client,
        "inspect_image",
        {"slug": "va", "rel_path": "panels/p1_s1_ren_abc.png", "image_block": "resource"},
    )
    assert res["isError"] is False
    assert [c["type"] for c in res["content"]] == ["text", "resource"]
    meta = json.loads(res["content"][0]["text"])
    assert meta["image_block"] == "resource"
    block = res["content"][1]
    assert set(block) == {"type", "resource"}
    assert block["resource"] == {
        "uri": "panelpress://projects/va/panels/p1_s1_ren_abc.png",
        "mimeType": "image/jpeg",
        "blob": _blocks(base, "image")[0]["data"],  # same encoding/budget path
    }
    assert base64.b64decode(block["resource"]["blob"])[:2] == b"\xff\xd8"


def test_inspect_image_both_and_invalid(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")

    both = _call_tool(client, "inspect_image", {"slug": "va", "rel_path": "pages/p.png", "image_block": "both"})
    assert [c["type"] for c in both["content"]] == ["text", "image", "resource"]
    assert both["content"][1]["data"] == both["content"][2]["resource"]["blob"]
    assert both["content"][1]["mimeType"] == both["content"][2]["resource"]["mimeType"]

    bad = _call_tool(client, "inspect_image", {"slug": "va", "rel_path": "pages/p.png", "image_block": "svg"})
    assert bad["isError"] is True
    assert "image_block" in bad["content"][0]["text"]


def test_inspect_page_panels_resource_and_both(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    _mk_project(client, "cs")
    summary = _parse_text_json(_call_tool(client, "get_project", {"slug": "cs"}))["project"]
    page_no = summary["pages"][0]["page_number"]

    default = _call_tool(client, "inspect_page_panels", {"slug": "cs", "page_number": page_no})
    assert [c["type"] for c in default["content"]] == ["text", "image"]

    res = _call_tool(
        client, "inspect_page_panels", {"slug": "cs", "page_number": page_no, "image_block": "resource"}
    )
    assert res["isError"] is False
    assert [c["type"] for c in res["content"]] == ["text", "resource"]
    resource = res["content"][1]["resource"]
    assert resource["uri"] == f"panelpress://projects/cs/pages/{page_no}/contact-sheet"
    assert resource["mimeType"] == "image/jpeg"
    assert resource["blob"] == default["content"][1]["data"]

    both = _call_tool(
        client, "inspect_page_panels", {"slug": "cs", "page_number": page_no, "image_block": "both"}
    )
    assert [c["type"] for c in both["content"]] == ["text", "image", "resource"]


def test_resource_block_survives_jsonrpc_roundtrip(tmp_path: Path) -> None:
    """The content item is plain JSON on the custom JSON-RPC server (no SDK output validation)."""
    client = _make_studio_client(tmp_path)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")
    resp = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "inspect_image",
                "arguments": {"slug": "va", "rel_path": "pages/p.png", "image_block": "resource"},
            },
        },
        headers={"Accept": "application/json, text/event-stream"},
    )
    assert resp.status_code == 200
    item = resp.json()["result"]["content"][1]
    assert item["type"] == "resource" and item["resource"]["uri"].startswith("panelpress://projects/va/")
    assert "text" not in item["resource"]  # blob-only variant of EmbeddedResource


# ---------------------------------------------------------------------------
# Feature 2: ask_vlm_about_image
# ---------------------------------------------------------------------------


def test_ask_tool_schema_and_annotations() -> None:
    spec = next(t for t in MCP_TOOLS if t["name"] == "ask_vlm_about_image")
    assert spec["annotations"] == {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    }
    props = spec["inputSchema"]["properties"]
    assert set(props) == {"slug", "rel_path", "page_number", "slot_id", "question", "crop_box", "async_mode"}
    assert spec["inputSchema"]["required"] == ["slug", "question"]
    assert props["crop_box"]["minItems"] == props["crop_box"]["maxItems"] == 4
    desc = spec["description"].lower()
    for token in ("configured vision model", "per-call cost", "one focused question", "crop_box", "hands"):
        assert token in desc
    for name in ("inspect_image", "inspect_page_panels"):
        ib = next(t for t in MCP_TOOLS if t["name"] == name)["inputSchema"]["properties"]["image_block"]
        assert ib["enum"] == ["image", "resource", "both"]
        assert "both" in ib["description"] and "doubl" in ib["description"]


def test_ask_sync_returns_structured_answer_and_does_not_mutate_project(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/page_001.png", (1000, 1400))
    pdir = tmp_path / "projects" / "va"
    before = _snapshot(pdir)

    res = _call_tool(
        client,
        "ask_vlm_about_image",
        {"slug": "va", "rel_path": "pages/page_001.png", "question": "How many fingers?"},
    )
    assert res["isError"] is False, res
    data = _parse_text_json(res)
    assert data["ok"] is True
    assert data["answer"] == "Three fingers are visible."
    assert data["observations"] == ["left hand partially cropped"]
    assert data["confidence"] == "high"
    assert data["issues"] == [
        {"kind": "anatomy", "location_hint": "left hand", "severity": "high"},
        {"kind": "odd", "location_hint": "bg", "severity": "medium"},
    ]
    assert data["parse_fallback"] is False
    assert data["vlm_model"] == "fake-vl-9b"
    assert data["original_size"] == [1000, 1400]
    assert data["image_size_sent"] == [1000, 1400]
    assert data["crop_box"] is None
    assert isinstance(data["elapsed_s"], float)
    assert data["rel_path"] == "pages/page_001.png"

    # Same chat plumbing as the page critic: shared kwargs incl. json_mode for openai_compat.
    assert len(fake.calls) == 1
    kwargs = fake.calls[0]["kwargs"]
    assert kwargs["model"] == "fake-vl-9b"
    assert kwargs["json_mode"] is True
    assert kwargs["enable_thinking"] is False
    assert kwargs["priority"] == "interactive"
    assert fake.sent_image_size() == (1000, 1400)
    assert "How many fingers?" in fake.sent_question()

    assert _snapshot(pdir) == before  # read-only: no critic_report / files written


def test_ask_crop_box_is_applied_before_sending(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/big.png", (1000, 1400))

    # Large crop: 0.5 x 0.5 of 1000x1400 = 500x700 sent as-is (within 512..2048 edge band).
    res = _call_tool(
        client,
        "ask_vlm_about_image",
        {"slug": "va", "rel_path": "pages/big.png", "question": "Zoom?", "crop_box": [0.0, 0.0, 0.5, 0.5]},
    )
    data = _parse_text_json(res)
    assert fake.sent_image_size() == (500, 700)
    assert data["image_size_sent"] == [500, 700]
    assert data["crop_box"] == [0.0, 0.0, 0.5, 0.5]
    assert data["crop_pixels"] == [0, 0, 500, 700]
    assert data["original_size"] == [1000, 1400]
    assert "zoomed crop" in fake.sent_question()

    # Tiny crop is upscaled so details are legible: 100x140 -> longest edge 512.
    res2 = _call_tool(
        client,
        "ask_vlm_about_image",
        {"slug": "va", "rel_path": "pages/big.png", "question": "Hands?", "crop_box": [0.1, 0.1, 0.2, 0.2]},
    )
    data2 = _parse_text_json(res2)
    assert fake.sent_image_size() == tuple(data2["image_size_sent"])
    assert data2["crop_pixels"] == [100, 140, 200, 280]
    assert max(data2["image_size_sent"]) == 512


@pytest.mark.parametrize(
    "crop",
    [[0.5, 0.5, 0.2, 0.9], [0.0, 0.0, 1.5, 1.0], [-0.1, 0.0, 0.5, 0.5], [0.1, 0.1, 0.5], [0.0, 0.0, 0.001, 0.001]],
)
def test_ask_invalid_crop_box_rejected_without_vlm_call(tmp_path: Path, crop: list[float]) -> None:
    fake = _FakeVlm()
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")
    res = _call_tool(
        client, "ask_vlm_about_image", {"slug": "va", "rel_path": "pages/p.png", "question": "?", "crop_box": crop}
    )
    assert res["isError"] is True
    assert fake.calls == []


def test_ask_json_parse_fallback_and_fenced_json(tmp_path: Path) -> None:
    fake = _FakeVlm(reply="The door has a visible gap on the right side.")
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")
    args = {"slug": "va", "rel_path": "pages/p.png", "question": "Door gap?"}

    data = _parse_text_json(_call_tool(client, "ask_vlm_about_image", args))
    assert data["answer"] == "The door has a visible gap on the right side."
    assert data["parse_fallback"] is True
    assert data["confidence"] == "low"
    assert data["observations"] == [] and data["issues"] == []

    fake.reply = '<think>hmm</think>```json\n{"answer": "No gap.", "confidence": "medium"}\n```'
    data = _parse_text_json(_call_tool(client, "ask_vlm_about_image", args))
    assert data["answer"] == "No gap." and data["confidence"] == "medium"
    assert data["parse_fallback"] is False and data["issues"] == []

    # JSON without an usable answer string -> keep the raw text rather than losing the reply.
    fake.reply = '{"verdict": "fine"}'
    data = _parse_text_json(_call_tool(client, "ask_vlm_about_image", args))
    assert data["parse_fallback"] is True and "verdict" in data["answer"]


def test_ask_vlm_failure_is_502_without_leaking_exception_text(tmp_path: Path) -> None:
    fake = _FakeVlm(fail=True)
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")
    res = _call_tool(
        client, "ask_vlm_about_image", {"slug": "va", "rel_path": "pages/p.png", "question": "?"}
    )
    assert res["isError"] is True
    payload = _parse_text_json(res)
    assert payload["status_code"] == 502
    assert payload["detail"]["error"] == "vlm_call_failed"
    assert "secret-internal-detail" not in json.dumps(payload)


def test_ask_without_vlm_engine_returns_actionable_409(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)  # blueprint image engine only
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")
    res = _call_tool(
        client, "ask_vlm_about_image", {"slug": "va", "rel_path": "pages/p.png", "question": "?"}
    )
    assert res["isError"] is True
    payload = _parse_text_json(res)
    assert payload["status_code"] == 409
    detail = payload["detail"]
    assert detail["error"] == "no_vlm_engine_available"
    assert "studio.local.yaml" in detail["hint"] and "vlm_models" in detail["hint"]
    assert detail["status_mode"].startswith("local_fallback")

    rest = client.post(
        "/api/projects/va/vlm/ask", json={"rel_path": "pages/p.png", "question": "?"}
    )
    assert rest.status_code == 409


def test_ask_path_traversal_and_symlink_escape_rejected(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    secret = tmp_path / "outside.png"
    Image.new("RGB", (64, 64), (1, 2, 3)).save(secret)
    link = tmp_path / "projects" / "va" / "pages" / "escape.png"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(secret)

    for bad in ("../outside.png", "pages/../../outside.png", "/etc/passwd", "pages\\..\\x.png", "./"):
        res = _call_tool(client, "ask_vlm_about_image", {"slug": "va", "rel_path": bad, "question": "?"})
        assert res["isError"] is True, bad

    # REST layer (bypassing the MCP pre-validation) is safe on its own.
    for bad in ("../outside.png", "pages/../../outside.png", "/etc/passwd"):
        r = client.post("/api/projects/va/vlm/ask", json={"rel_path": bad, "question": "?"})
        assert r.status_code in {400, 403}, (bad, r.status_code)
    r = client.post("/api/projects/va/vlm/ask", json={"rel_path": "pages/escape.png", "question": "?"})
    assert r.status_code == 403  # symlink pointing out of the project root

    missing = client.post("/api/projects/va/vlm/ask", json={"rel_path": "pages/none.png", "question": "?"})
    assert missing.status_code == 404
    assert fake.calls == []


def test_ask_argument_validation(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")

    cases: list[dict[str, Any]] = [
        {"slug": "va", "question": "?"},  # no target
        {"slug": "va", "rel_path": "pages/p.png", "page_number": 1, "slot_id": "s1", "question": "?"},
        {"slug": "va", "rel_path": "pages/p.png", "question": ""},
        {"slug": "va", "rel_path": "pages/p.png", "question": "x" * 1001},
        {"slug": "va", "page_number": 1, "question": "?"},  # slot_id missing
    ]
    for args in cases:
        assert _call_tool(client, "ask_vlm_about_image", args)["isError"] is True, args

    # REST enforces the same limits.
    assert client.post("/api/projects/va/vlm/ask", json={"rel_path": "pages/p.png", "question": "x" * 1001}).status_code == 422
    assert client.post("/api/projects/nope-proj/vlm/ask", json={"rel_path": "pages/p.png", "question": "?"}).status_code == 404
    assert fake.calls == []


def test_ask_by_page_number_and_slot_uses_active_take(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _vlm_client(tmp_path, fake)
    _mk_project(client, "cs")
    summary = _parse_text_json(_call_tool(client, "get_project", {"slug": "cs"}))["project"]
    page = summary["pages"][0]
    slot_id = next(iter(page["slots"]))
    page_no = page["page_number"]

    def render(seed: int) -> dict[str, Any]:
        out = _call_tool(
            client, "render_slot", {"slug": "cs", "slot_id": slot_id, "page_number": page_no, "seed": seed}
        )
        assert out["isError"] is False, out
        return _parse_text_json(out)["render"]

    first, second = render(11), render(22)
    assert first["render_id"] != second["render_id"]
    switched = _call_tool(
        client,
        "switch_take",
        {"slug": "cs", "slot_id": slot_id, "page_number": page_no, "render_id": first["render_id"]},
    )
    assert switched["isError"] is False

    data = _parse_text_json(
        _call_tool(
            client,
            "ask_vlm_about_image",
            {"slug": "cs", "page_number": page_no, "slot_id": slot_id, "question": "Describe."},
        )
    )
    assert data["rel_path"] == first["image_path"]  # the switched-to active take, not the newest
    assert data["take_id"] == first["render_id"]
    assert data["slot_id"] == slot_id and data["page_number"] == page_no

    # Unknown slot / unrendered slot -> 404-style errors.
    other_slots = [s for s in page["slots"] if s != slot_id]
    if other_slots:
        res = _call_tool(
            client,
            "ask_vlm_about_image",
            {"slug": "cs", "page_number": page_no, "slot_id": other_slots[0], "question": "?"},
        )
        assert res["isError"] is True and _parse_text_json(res)["status_code"] == 404
    res = _call_tool(
        client, "ask_vlm_about_image", {"slug": "cs", "page_number": page_no, "slot_id": "zzz", "question": "?"}
    )
    assert res["isError"] is True and _parse_text_json(res)["status_code"] == 404


def test_ask_async_job_flow_and_job_kind(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")
    pdir = tmp_path / "projects" / "va"
    before = _snapshot(pdir)

    queued = _call_tool(
        client,
        "ask_vlm_about_image",
        {"slug": "va", "rel_path": "pages/p.png", "question": "Async?", "async_mode": True},
    )
    assert queued["isError"] is False
    q = _parse_text_json(queued)
    assert q["status"] == "running" and q["engine_id"] == "vlm_ask"
    assert q["job_id"].startswith("vajob_") and q["poll_url"] == f"/api/jobs/{q['job_id']}"

    done = _poll_job(client, q["job_id"])
    assert done["kind"] == "vlm_ask"
    assert done["status"] == "completed", done
    result = done["result"]
    assert result["answer"] == "Three fingers are visible."
    assert result["vlm_model"] == "fake-vl-9b"
    assert len(fake.calls) == 1
    assert _snapshot(pdir) == before


def test_ask_async_job_reports_failure_when_all_engines_fail(tmp_path: Path) -> None:
    fake = _FakeVlm(fail=True)
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png")
    q = _parse_text_json(
        _call_tool(
            client,
            "ask_vlm_about_image",
            {"slug": "va", "rel_path": "pages/p.png", "question": "?", "async_mode": True},
        )
    )
    done = _poll_job(client, q["job_id"])
    assert done["status"] == "failed"
    assert "secret-internal-detail" not in json.dumps(done)


def test_discovery_and_instructions_mention_new_options(tmp_path: Path) -> None:
    from panelpress.mcp_server import SERVER_INSTRUCTIONS

    client = _make_studio_client(tmp_path)
    llms = client.get("/llms.txt").text
    for text in (SERVER_INSTRUCTIONS, llms):
        assert "image_block='resource'" in text
        assert "ask_vlm_about_image" in text
    assert client.get("/mcp").json()["tools_count"] == len(MCP_TOOLS)


# ---------------------------------------------------------------------------
# Cost guard: per-project sliding-window rate limit on /vlm/ask
# ---------------------------------------------------------------------------


def _limited_client(tmp_path: Path, fake: _FakeVlm, limit: int | None = 2) -> Any:
    if limit is not None:
        (tmp_path / "studio.local.yaml").write_text(
            f"server:\n  vlm_ask_hourly_limit: {limit}\n", encoding="utf-8"
        )
    client = _vlm_client(tmp_path, fake)
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png", (640, 640))
    return client


def _ask(client: Any, slug: str = "va", **extra: Any) -> Any:
    body = {"rel_path": "pages/p.png", "question": "?", **extra}
    return client.post(f"/api/projects/{slug}/vlm/ask", json=body)


def test_ask_rate_limit_default_is_30_per_hour(tmp_path: Path) -> None:
    from panelpress.api.vlm_ask import VLM_ASK_WINDOW_S

    client = _limited_client(tmp_path, _FakeVlm(), limit=None)
    assert client.app.state.config_manager.config.server.vlm_ask_hourly_limit == 30  # type: ignore[attr-defined]
    assert VLM_ASK_WINDOW_S == 3600


def test_ask_rate_limit_429_body_header_and_per_project(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _limited_client(tmp_path, fake, limit=2)
    _mk_project(client, "vb")
    _write_image(tmp_path, "vb", "pages/p.png", (640, 640))

    assert _ask(client).status_code == 200
    assert _ask(client).status_code == 200
    r = _ask(client)
    assert r.status_code == 429, r.text
    body = r.json()
    assert body["error"] == "vlm_ask_rate_limited"
    assert body["limit"] == 2 and body["window_s"] == 3600
    assert 1 <= body["retry_after_s"] <= 3600
    assert r.headers["retry-after"] == str(body["retry_after_s"])
    assert len(fake.calls) == 2  # the refused call never reached the model

    # Another project has its own budget.
    assert _ask(client, "vb").status_code == 200
    assert len(fake.calls) == 3


def test_ask_rate_limit_counts_async_and_mcp_calls(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _limited_client(tmp_path, fake, limit=2)
    args = {"slug": "va", "rel_path": "pages/p.png", "question": "?"}
    q = _parse_text_json(_call_tool(client, "ask_vlm_about_image", {**args, "async_mode": True}))
    assert q["status"] == "running"
    assert _call_tool(client, "ask_vlm_about_image", args)["isError"] is False
    res = _call_tool(client, "ask_vlm_about_image", args)
    assert res["isError"] is True
    assert _parse_text_json(res)["detail"]["error"] == "vlm_ask_rate_limited"
    assert _parse_text_json(res)["detail"]["retry_after_s"] >= 1
    # Async submissions are refused the same way (before a job is created).
    r = _ask(client, async_mode=True)
    assert r.status_code == 429 and "job_id" not in r.json()


def test_ask_rate_limit_ignores_validation_and_no_engine_errors(tmp_path: Path) -> None:
    fake = _FakeVlm()
    client = _limited_client(tmp_path, fake, limit=1)
    for _ in range(5):
        assert _ask(client, question="x" * 1001).status_code == 422
        assert _ask(client, rel_path="pages/none.png").status_code == 404
        assert _ask(client, rel_path="../x.png").status_code in (400, 404, 422)
        assert _ask(client, crop_box=[0.9, 0.9, 0.1, 0.1]).status_code in (400, 422)
        assert _ask(client, "no-such-proj").status_code == 404
    assert fake.calls == []
    assert _ask(client).status_code == 200  # the single budgeted call is still available
    assert _ask(client).status_code == 429


def test_ask_rate_limit_not_consumed_when_no_vision_engine(tmp_path: Path) -> None:
    (tmp_path / "studio.local.yaml").write_text(
        "server:\n  vlm_ask_hourly_limit: 1\n", encoding="utf-8"
    )
    client = _make_studio_client(tmp_path)  # blueprint only: no vision engine
    _mk_project(client)
    _write_image(tmp_path, "va", "pages/p.png", (640, 640))
    for _ in range(3):
        assert _ask(client).status_code == 409


def test_ask_rate_limit_counts_failed_model_calls(tmp_path: Path) -> None:
    client = _limited_client(tmp_path, _FakeVlm(fail=True), limit=1)
    assert _ask(client).status_code == 502  # billable attempt
    assert _ask(client).status_code == 429


def test_ask_rate_limit_env_override_and_zero_is_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PANELPRESS_VLM_ASK_HOURLY_LIMIT", "1")
    client = _limited_client(tmp_path, _FakeVlm(), limit=50)  # env beats the file
    assert _ask(client).status_code == 200
    assert _ask(client).status_code == 429

    monkeypatch.setenv("PANELPRESS_VLM_ASK_HOURLY_LIMIT", "0")
    sub = tmp_path / "unl"
    sub.mkdir()
    client2 = _limited_client(sub, _FakeVlm(), limit=1)
    for _ in range(40):
        assert _ask(client2).status_code == 200

    monkeypatch.setenv("PANELPRESS_VLM_ASK_HOURLY_LIMIT", "banana")  # malformed -> ignored
    sub2 = tmp_path / "bad"
    sub2.mkdir()
    client3 = _limited_client(sub2, _FakeVlm(), limit=1)
    assert _ask(client3).status_code == 200
    assert _ask(client3).status_code == 429


def test_rate_limiter_sliding_window_and_thread_safety() -> None:
    import threading

    from panelpress.api.vlm_ask import VlmAskRateLimiter

    lim = VlmAskRateLimiter(window_s=60)
    assert lim.try_acquire("a", 2, now=0.0) == (True, 0)
    assert lim.try_acquire("a", 2, now=10.0) == (True, 0)
    allowed, retry = lim.try_acquire("a", 2, now=20.0)
    assert allowed is False and retry == 40  # oldest hit (t=0) leaves the window at t=60
    # Refused calls are not recorded, so the window frees exactly when the oldest hit expires.
    assert lim.try_acquire("a", 2, now=59.9)[0] is False
    assert lim.try_acquire("a", 2, now=60.0) == (True, 0)  # t=0 expired, t=10 + t=60 hold
    assert lim.try_acquire("a", 2, now=60.5)[0] is False
    assert lim.try_acquire("b", 2, now=60.5)[0] is True  # per-key
    assert lim.try_acquire("a", 0, now=61.0) == (True, 0)  # 0 = unlimited

    hammer = VlmAskRateLimiter(window_s=3600)
    results: list[bool] = []

    def _worker() -> None:
        for _ in range(20):
            results.append(hammer.try_acquire("k", 30, now=1.0)[0])

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 160 and sum(results) == 30  # exactly the limit got through


def test_ask_rate_limit_documented(tmp_path: Path) -> None:
    desc = next(t for t in MCP_TOOLS if t["name"] == "ask_vlm_about_image")["description"]
    for token in ("vlm_ask_rate_limited", "30 calls", "PANELPRESS_VLM_ASK_HOURLY_LIMIT", "retry_after_s"):
        assert token in desc
    client = _make_studio_client(tmp_path)
    assert "vlm_ask_rate_limited" in client.get("/llms.txt").text
    ops = client.get("/openapi.json").json()["paths"]["/api/projects/{slug}/vlm/ask"]["post"]
    assert "429" in ops["responses"]

