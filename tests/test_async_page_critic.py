"""Tests for async_mode on the page critic (REST + MCP) via the shared JobManager."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.api import pages_export
from panelpress.app import create_app
from panelpress.jobs import get_job_manager
from panelpress.mcp_server import PanelPressMCPServer
from panelpress.models import Balloon, PanelRender

SLUG = "async-critic"


def _make_client(tmp_path: Path) -> TestClient:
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
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def _make_panel_png(path: Path) -> Path:
    im = Image.new("RGB", (896, 832), (30, 50, 80))
    draw = ImageDraw.Draw(im)
    draw.ellipse([260, 140, 636, 520], fill=(230, 195, 170), outline=(20, 20, 20), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()
    return path


def _make_composited_project(client: TestClient, slug: str = SLUG) -> None:
    resp = client.post("/api/projects", json={"slug": slug, "title": "Async Critic"})
    assert resp.status_code == 201
    store = client.app.state.project_store
    _make_panel_png(store.project_dir(slug) / "panels" / "p1_s1.png")
    proj = store.get_project(slug)
    slot = proj.pages[0].slots["s1"]
    slot.renders = [
        PanelRender(
            render_id="r1",
            image_path="panels/p1_s1.png",
            width=896,
            height=832,
            seed=1,
            engine_id="blueprint-local",
        )
    ]
    slot.active_render_id = "r1"
    slot.balloons = [Balloon(speaker="Hero", text="Async and ready.")]
    store.save_project(proj)
    comp = client.post(f"/api/projects/{slug}/pages/1/composite", json={})
    assert comp.status_code == 200, comp.text
    # Composite persists its own critic_report; clear it so persistence by the job is observable.
    proj = store.get_project(slug)
    proj.pages[0].critic_report = None
    store.save_project(proj)


def _poll_until_terminal(client: TestClient, job_id: str, *, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] != "running":
            return data
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout}s")


def _mcp_call(client: TestClient, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
    )
    assert resp.status_code == 200
    return resp.json()["result"]


def test_async_critic_returns_running_job_and_completes(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    _make_composited_project(client)

    resp = client.post(
        f"/api/projects/{SLUG}/pages/1/critic", json={"use_vlm": False, "async_mode": True}
    )
    assert resp.status_code == 202, resp.text
    queued = resp.json()
    assert queued["ok"] is True
    assert queued["status"] == "running"
    assert queued["job_id"].startswith("pcjob_")
    assert queued["engine_id"] == "page_critic"
    assert queued["poll_url"] == f"/api/jobs/{queued['job_id']}"
    assert queued["slug"] == SLUG
    assert queued["page_number"] == 1

    final = _poll_until_terminal(client, queued["job_id"])
    assert final["status"] == "completed", final
    assert final["kind"] == "page_critic"
    assert final["slug"] == SLUG
    assert final["page_number"] == 1

    result = final["result"]
    assert result["ok"] is True
    assert result["page_number"] == 1
    assert result["critic_report"]["mode"] == "deterministic_local"
    assert result["page"]["critic_report"] == result["critic_report"]

    persisted = client.app.state.project_store.get_project(SLUG).pages[0].critic_report
    assert persisted is not None
    assert persisted.model_dump(mode="json") == result["critic_report"]

    # Same shape as the synchronous response.
    sync = client.post(f"/api/projects/{SLUG}/pages/1/critic", json={"use_vlm": False})
    assert sync.status_code == 200
    assert set(sync.json()) == set(result)
    assert set(sync.json()["critic_report"]) == set(result["critic_report"])
    assert set(sync.json()["page"]) == set(result["page"])


def test_async_critic_publishes_sse_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_client(tmp_path)
    _make_composited_project(client)
    published: list[tuple[str, str, dict[str, Any]]] = []
    bus = client.app.state.sse_bus
    original = bus.publish

    def _spy(slug: str, event: str, payload: dict[str, Any], *a: Any, **kw: Any) -> Any:
        published.append((slug, event, payload))
        return original(slug, event, payload, *a, **kw)

    monkeypatch.setattr(bus, "publish", _spy)
    queued = client.post(
        f"/api/projects/{SLUG}/pages/1/critic", json={"use_vlm": False, "async_mode": True}
    ).json()
    assert _poll_until_terminal(client, queued["job_id"])["status"] == "completed"
    events = [p for p in published if p[1] == "page.critic_completed"]
    assert len(events) == 1
    assert events[0][0] == SLUG
    assert events[0][2]["page_number"] == 1


def test_async_critic_validation_errors_are_synchronous(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    _make_composited_project(client)
    body = {"use_vlm": False, "async_mode": True}

    assert client.post("/api/projects/nope-missing/pages/1/critic", json=body).status_code == 404
    assert client.post(f"/api/projects/{SLUG}/pages/99/critic", json=body).status_code == 404

    # Page exists but has no composite yet.
    store = client.app.state.project_store
    comp_files = list((store.project_dir(SLUG) / "pages").glob("*.png"))
    assert comp_files, "expected composite from setup"
    for f in comp_files:
        f.unlink()
    resp = client.post(f"/api/projects/{SLUG}/pages/1/critic", json=body)
    assert resp.status_code == 404

    # Nothing was queued by any of the failed requests.
    assert not get_job_manager(client.app).has_running_for_slug(SLUG)
    assert not any(
        j.get("kind") == "page_critic" for j in get_job_manager(client.app)._jobs.values()
    )


def test_async_critic_cancel_before_save_does_not_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path)
    _make_composited_project(client)

    real_audit = pages_export.audit_composited_page
    started = threading.Event()
    release = threading.Event()

    def _slow_audit(*args: Any, **kwargs: Any) -> Any:
        started.set()
        assert release.wait(timeout=10), "test never released the slow audit"
        return real_audit(*args, **kwargs)

    monkeypatch.setattr(pages_export, "audit_composited_page", _slow_audit)

    queued = client.post(
        f"/api/projects/{SLUG}/pages/1/critic", json={"use_vlm": False, "async_mode": True}
    ).json()
    assert started.wait(timeout=5)
    assert client.get(f"/api/jobs/{queued['job_id']}").json()["status"] == "running"

    cancel = client.delete(f"/api/jobs/{queued['job_id']}")
    assert cancel.status_code == 200, cancel.text
    assert cancel.json()["cancelled"] is True
    release.set()

    # Give the worker time to reach (and skip) the save step.
    store = client.app.state.project_store
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not any(
            t.name == f"panelpress-critic-{queued['job_id']}" for t in threading.enumerate()
        ):
            break
        time.sleep(0.02)
    final = client.get(f"/api/jobs/{queued['job_id']}").json()
    assert final["status"] == "cancelled"
    assert final["result"] is None
    assert store.get_project(SLUG).pages[0].critic_report is None


def test_sync_critic_unchanged_without_async_mode(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    _make_composited_project(client)

    for body in (None, {"use_vlm": False}, {"use_vlm": False, "async_mode": False}):
        resp = client.post(f"/api/projects/{SLUG}/pages/1/critic", json=body)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "job_id" not in data
        assert data["ok"] is True
        assert data["page_number"] == 1
        assert data["critic_report"]["mode"] == "deterministic_local"
        assert data["page"]["critic_report"] == data["critic_report"]
        persisted = client.app.state.project_store.get_project(SLUG).pages[0].critic_report
        assert persisted is not None
        assert persisted.model_dump(mode="json") == data["critic_report"]


def test_openapi_documents_critic_202_response(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    schema = client.get("/openapi.json").json()
    post = schema["paths"]["/api/projects/{slug}/pages/{n}/critic"]["post"]
    assert "200" in post["responses"]
    assert "202" in post["responses"]
    ref = post["responses"]["202"]["content"]["application/json"]["schema"]["$ref"]
    assert ref.endswith("/AsyncJobQueuedResponse")


def test_mcp_run_page_critic_schema_and_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path)
    _make_composited_project(client)

    tools = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()[
        "result"
    ]["tools"]
    by_name = {t["name"]: t for t in tools}
    critic = by_name["run_page_critic"]
    assert critic["inputSchema"]["properties"]["async_mode"]["type"] == "boolean"
    assert "async_mode=true" in critic["description"]
    assert "get_job_status" in critic["description"]
    assert "run_page_critic" in by_name["get_job_status"]["description"]
    assert "run_page_critic" in by_name["cancel_job"]["description"]

    sent: list[dict[str, Any]] = []
    original = PanelPressMCPServer._request_json

    async def _spy(self: Any, http_client: Any, method: str, path: str, **kwargs: Any) -> Any:
        if path.endswith("/critic"):
            sent.append(kwargs.get("json_body"))
        return await original(self, http_client, method, path, **kwargs)

    monkeypatch.setattr(PanelPressMCPServer, "_request_json", _spy)

    # async_mode=true is forwarded and yields a job envelope.
    result = _mcp_call(
        client,
        "run_page_critic",
        {"slug": SLUG, "page_number": 1, "use_vlm": False, "async_mode": True},
    )
    assert result["isError"] is False
    queued = json.loads(result["content"][0]["text"])
    assert queued["status"] == "running"
    assert queued["job_id"].startswith("pcjob_")
    assert sent[-1] == {"use_vlm": False, "async_mode": True}

    # The job is pollable through the MCP get_job_status tool.
    deadline = time.monotonic() + 10
    status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        poll = _mcp_call(client, "get_job_status", {"job_id": queued["job_id"]})
        status = json.loads(poll["content"][0]["text"])
        if status["status"] != "running":
            break
        time.sleep(0.02)
    assert status["status"] == "completed"
    assert status["result"]["critic_report"]["mode"] == "deterministic_local"

    # Omitting async_mode stays synchronous.
    result = _mcp_call(client, "run_page_critic", {"slug": SLUG, "page_number": 1, "use_vlm": False})
    assert result["isError"] is False
    assert sent[-1] == {"use_vlm": False, "async_mode": False}
    body = json.loads(result["content"][0]["text"])
    assert "job_id" not in body
    assert body["critic_report"]["mode"] == "deterministic_local"


def test_mcp_critic_payloads_are_compact(tmp_path: Path) -> None:
    """MCP critic results must not embed the full page (slots/renders/snapshots)."""
    client = _make_client(tmp_path)
    _make_composited_project(client)

    # REST keeps the full page for the web UI.
    rest = client.post(f"/api/projects/{SLUG}/pages/1/critic", json={"use_vlm": False}).json()
    assert "slots" in rest["page"]

    allowed_page_keys = {"page_number", "template_id", "composite_path"}

    sync = json.loads(
        _mcp_call(client, "run_page_critic", {"slug": SLUG, "page_number": 1, "use_vlm": False})[
            "content"
        ][0]["text"]
    )
    assert set(sync["page"]) == allowed_page_keys
    assert sync["page"]["page_number"] == 1
    assert "project" not in sync
    assert sync["critic_report"]["mode"] == "deterministic_local"

    queued = json.loads(
        _mcp_call(
            client,
            "run_page_critic",
            {"slug": SLUG, "page_number": 1, "use_vlm": False, "async_mode": True},
        )["content"][0]["text"]
    )
    deadline = time.monotonic() + 10
    status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status = json.loads(
            _mcp_call(client, "get_job_status", {"job_id": queued["job_id"]})["content"][0]["text"]
        )
        if status["status"] != "running":
            break
        time.sleep(0.02)
    assert status["status"] == "completed"
    assert set(status["result"]["page"]) == allowed_page_keys
    assert "critic_report" in status["result"]
    assert len(json.dumps(status)) < len(json.dumps(rest))
