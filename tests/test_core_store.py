"""Comprehensive M1 tests for PanelPress core config, project store, SSE, and clean-room hygiene."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from panelpress.app import create_app
from panelpress.config import ConfigManager, ConfigWriteError, deep_merge_config
from panelpress.models import (
    Balloon,
    EngineConfig,
    EngineCreateRequest,
    EnginePatchRequest,
    PanelRender,
    VlmQaReport,
)
from panelpress.project_store import (
    AmbiguousSlotError,
    ProjectStore,
    SlotNotFoundError,
    atomic_write_json,
    resolve_safe_repo_path,
    validate_slug,
)
from panelpress.sse import SSEBus
from panelpress.templates_meta import KOMA_TEMPLATES, TEMPLATE_ALIASES, resolve_template_id

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def _make_client(
    tmp_path: Path,
    *,
    base_yaml: Path | None = None,
    local_yaml: Path | None = None,
    projects_dir: Path | None = None,
) -> tuple[TestClient, Path, Path, Path]:
    cfg_path = base_yaml or (tmp_path / "studio.yaml")
    if not cfg_path.exists():
        cfg_path.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    loc_path = local_yaml or (tmp_path / "studio.local.yaml")
    proj_dir = projects_dir or (tmp_path / "projects")
    app = create_app(
        config_path=cfg_path,
        local_config_path=loc_path,
        projects_dir=proj_dir,
    )
    return TestClient(app), cfg_path, loc_path, proj_dir


# ---------------------------------------------------------------------------
# 1. Clean-Room Hygiene & Font Licensing/Permissions
# ---------------------------------------------------------------------------


def test_clean_room_hygiene_and_fonts() -> None:
    forbidden_patterns = [
        re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
        re.compile(r"\.tail[0-9a-f]{4,}\.ts\.net\b", re.IGNORECASE),
        re.compile(r"/Users/[A-Za-z0-9._-]+/"),
        re.compile("/mnt/" + "user/"),
        re.compile(r"obs\.[a-z0-9.-]+\.digital", re.IGNORECASE),
        re.compile(r"storyboards/"),
    ]

    scan_targets = [
        REPO_ROOT / "studio.yaml",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "Dockerfile",
        REPO_ROOT / "docker-compose.yml",
        REPO_ROOT / "README.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "SECURITY.md",
        REPO_ROOT / "CLAUDE.md",
        REPO_ROOT / "AGENTS.md",
    ]
    for p in (REPO_ROOT / "src").rglob("*"):
        if p.is_file() and p.suffix in {".py", ".html", ".css", ".js", ".ts", ".yaml", ".yml"}:
            scan_targets.append(p)
    for p in (REPO_ROOT / "frontend" / "src").rglob("*"):
        if p.is_file() and p.suffix in {".ts", ".tsx", ".css"}:
            scan_targets.append(p)
    for p in (REPO_ROOT / "docs").rglob("*.md"):
        if p.is_file():
            scan_targets.append(p)
    for p in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
        if p.is_file():
            scan_targets.append(p)

    for target in scan_targets:
        text = target.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert not pat.search(text), f"Forbidden pattern {pat.pattern!r} found in {target}"

    expected_fonts = {
        "Bangers-Regular.ttf",
        "ComicNeue-Bold.ttf",
        "ComicNeue-Regular.ttf",
        "LuckiestGuy-Regular.ttf",
    }
    expected_licenses = {"OFL.txt", "APACHE-2.0.txt", "NOTICE"}

    for font_dir in (REPO_ROOT / "fonts", REPO_ROOT / "src" / "panelpress" / "fonts"):
        assert font_dir.is_dir()
        names = {p.name for p in font_dir.iterdir() if p.is_file()}
        assert "BadaBoom.ttf" not in names
        assert expected_fonts.issubset(names)
        assert expected_licenses.issubset(names)
        for fname in expected_fonts:
            fpath = font_dir / fname
            mode = fpath.stat().st_mode & 0o777
            assert mode == 0o644, f"Expected 0644 on {fpath}, got {oct(mode)}"

    ofl_text = (REPO_ROOT / "fonts" / "OFL.txt").read_text(encoding="utf-8")
    assert "SIL OPEN FONT LICENSE Version 1.1" in ofl_text
    assert "Bangers" in ofl_text
    assert "Comic Neue" in ofl_text

    notice_text = (REPO_ROOT / "fonts" / "NOTICE").read_text(encoding="utf-8")
    assert "Brian J. Bonislawsky" in notice_text
    assert "Apache License, Version 2.0" in notice_text


# ---------------------------------------------------------------------------
# 2. Config Deep-Merge & Environment Variable Overrides
# ---------------------------------------------------------------------------


def test_config_deep_merge_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_yaml = tmp_path / "studio.yaml"
    base_yaml.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")

    local_yaml = tmp_path / "studio.local.yaml"
    local_yaml.write_text(
        """
server:
  port: 9091
engines:
  - id: blueprint-local
    enabled: false
  - id: local-writer
    name: Local Writer
    role: writer
    adapter: lm_studio
    endpoint: "http://127.0.0.1:1234"
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.setenv("PANELPRESS_PORT", "9199")
    monkeypatch.setenv("PANELPRESS_PROJECTS_DIR", str(tmp_path / "env_projects"))

    mgr = ConfigManager(config_path=base_yaml, local_config_path=local_yaml)
    cfg = mgr.load()

    assert cfg.server.host == "0.0.0.0"
    assert cfg.server.port == 9199
    assert cfg.server.projects_dir == str(tmp_path / "env_projects")

    bp = next(e for e in cfg.engines if e.id == "blueprint-local")
    assert bp.adapter == "blueprint"
    assert bp.role == "image"
    assert bp.enabled is False

    writer = next(e for e in cfg.engines if e.id == "local-writer")
    assert writer.adapter == "lm_studio"
    assert writer.endpoint == "http://127.0.0.1:1234"

    merged_raw = deep_merge_config(
        {"server": {"host": "0.0.0.0", "port": 8090}, "engines": [{"id": "a", "x": {"k": 1, "m": 2}}]},
        {"server": {"port": 8888}, "engines": [{"id": "a", "x": {"k": 9}}]},
    )
    assert merged_raw["server"] == {"host": "0.0.0.0", "port": 8888}
    assert merged_raw["engines"][0]["x"] == {"k": 9, "m": 2}


# ---------------------------------------------------------------------------
# 3. Config Engine CRUD Writes studio.local.yaml Only
# ---------------------------------------------------------------------------


def test_config_engine_crud_writes_local_only(tmp_path: Path) -> None:
    client, base_yaml, local_yaml, _ = _make_client(tmp_path)
    base_sha_before = hashlib.sha256(base_yaml.read_bytes()).hexdigest()

    # Health check baseline
    health = client.get("/api/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["ok"] is True
    assert hdata["schema_version"] == 1
    assert hdata["dot_status"] == "online"
    assert len(hdata["koma_templates"]) == len(KOMA_TEMPLATES) == 16
    assert len(hdata["template_aliases"]) == len(TEMPLATE_ALIASES) == 39

    # POST new engine (auto-slugified id)
    resp = client.post(
        "/api/engines",
        json={
            "name": "Local Ollama Writer",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
            "default_model": "qwen2.5:14b",
        },
    )
    assert resp.status_code == 201
    created_id = resp.json()["engine"]["id"]
    assert created_id == "local-ollama-writer"

    # Duplicate POST -> 409
    dup = client.post(
        "/api/engines",
        json={
            "id": created_id,
            "name": "Duplicate",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    assert dup.status_code == 409

    # PATCH engine
    patch_resp = client.patch(
        f"/api/engines/{created_id}",
        json={"default_model": "qwen2.5:32b", "enabled": False},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["engine"]["default_model"] == "qwen2.5:32b"
    assert patch_resp.json()["engine"]["enabled"] is False

    # Re-load via fresh ConfigManager to verify local persistence
    fresh_mgr = ConfigManager(config_path=base_yaml, local_config_path=local_yaml)
    reloaded = fresh_mgr.load()
    assert any(e.id == created_id and not e.enabled for e in reloaded.engines)

    # Deleting built-in blueprint-local via API is blocked with 409
    del_bp = client.delete("/api/engines/blueprint-local")
    assert del_bp.status_code == 409

    # Deleting base engine directly via ConfigManager records removed_engine_ids
    mgr_after_del = fresh_mgr.delete_engine("blueprint-local")
    assert all(e.id != "blueprint-local" for e in mgr_after_del.engines)
    assert "blueprint-local" in local_yaml.read_text(encoding="utf-8")

    # Deleting created engine via API succeeds
    del_resp = client.delete(f"/api/engines/{created_id}")
    assert del_resp.status_code == 200

    # Verify studio.yaml bytes were NEVER modified
    base_sha_after = hashlib.sha256(base_yaml.read_bytes()).hexdigest()
    assert base_sha_before == base_sha_after

    # Read-only local config raises ConfigWriteError cleanly
    os.chmod(local_yaml, 0o444)
    try:
        with pytest.raises(ConfigWriteError):
            fresh_mgr.upsert_engine(
                EngineConfig(
                    id="ro-test",
                    name="RO Test",
                    role="writer",
                    adapter="ollama",
                    endpoint="http://127.0.0.1:11434",
                )
            )
    finally:
        os.chmod(local_yaml, 0o644)


# ---------------------------------------------------------------------------
# 4. Atomic Concurrent Project Writes
# ---------------------------------------------------------------------------


def test_atomic_concurrent_project_writes(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project(slug="concurrent-test", title="Concurrent Test")
    pjson = store.project_dir("concurrent-test") / "project.json"

    write_errors: list[Exception] = []
    read_errors: list[Exception] = []
    stop_event = threading.Event()

    def writer(worker_id: int) -> None:
        try:
            for i in range(40):
                with store.get_lock("concurrent-test"):
                    cur = store.get_project("concurrent-test")
                    cur.subtitle = f"worker-{worker_id}-iter-{i}"
                    store.save_project(cur)
        except Exception as exc:
            write_errors.append(exc)

    def raw_atomic_writer() -> None:
        try:
            for i in range(40):
                atomic_write_json(
                    tmp_path / "atomic_probe.json",
                    {"counter": i, "payload": "x" * 256},
                )
        except Exception as exc:
            write_errors.append(exc)

    def reader() -> None:
        try:
            while not stop_event.is_set():
                if pjson.exists():
                    raw = pjson.read_text(encoding="utf-8")
                    parsed = json.loads(raw)
                    assert parsed["schema_version"] == 1
                probe = tmp_path / "atomic_probe.json"
                if probe.exists():
                    parsed_probe = json.loads(probe.read_text(encoding="utf-8"))
                    assert "counter" in parsed_probe
        except Exception as exc:
            read_errors.append(exc)

    t_read = threading.Thread(target=reader, daemon=True)
    t_w1 = threading.Thread(target=writer, args=(1,))
    t_w2 = threading.Thread(target=writer, args=(2,))
    t_raw = threading.Thread(target=raw_atomic_writer)

    t_read.start()
    t_w1.start()
    t_w2.start()
    t_raw.start()
    t_w1.join(timeout=15)
    t_w2.join(timeout=15)
    t_raw.join(timeout=15)
    stop_event.set()
    t_read.join(timeout=5)

    assert not write_errors
    assert not read_errors


# ---------------------------------------------------------------------------
# 5. Path Traversal & Slug Rejection
# ---------------------------------------------------------------------------


def test_path_traversal_and_slug_rejection(tmp_path: Path) -> None:
    root = tmp_path / "safe_root"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")

    assert resolve_safe_repo_path("../secret.txt", root) is None
    assert resolve_safe_repo_path("/etc/hosts", root) is None
    assert resolve_safe_repo_path("", root) is None

    symlink_escape = root / "escape_link.txt"
    symlink_escape.symlink_to(outside)
    assert resolve_safe_repo_path("escape_link.txt", root) is None

    inside = root / "panels" / "ok.png"
    inside.parent.mkdir()
    inside.write_bytes(b"PNG")
    assert resolve_safe_repo_path("panels/ok.png", root) == inside.resolve()

    for bad_slug in ["", ".", "..", "../evil", "a/b", "a\\b", "bad slug!", ".hidden"]:
        with pytest.raises(ValueError):
            validate_slug(bad_slug)

    client, _, _, _ = _make_client(tmp_path)
    created = client.post("/api/projects", json={"slug": "safe-proj", "title": "Safe"})
    assert created.status_code == 201

    bad_create = client.post("/api/projects", json={"slug": "../evil", "title": "Evil"})
    assert bad_create.status_code in {400, 422}

    bad_get = client.get("/api/projects/bad..slug")
    assert bad_get.status_code in {400, 404}

    # Encoded traversal through /files/ route must return 403 or 404
    esc = client.get("/api/projects/safe-proj/files/..%2Fstudio.yaml")
    assert esc.status_code in {403, 404}
    esc_nested = client.get("/api/projects/safe-proj/files/panels/../../studio.yaml")
    assert esc_nested.status_code in {403, 404}


# ---------------------------------------------------------------------------
# 6. Page CRUD & Delete Guards
# ---------------------------------------------------------------------------


def test_page_crud_and_delete_guards(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(tmp_path)
    store: ProjectStore = client.app.state.project_store

    res = client.post("/api/projects", json={"slug": "page-crud", "title": "Page CRUD"})
    assert res.status_code == 201

    # Cannot delete last remaining page (HTTP 400 + store ValueError)
    del_last = client.delete("/api/projects/page-crud/pages/1")
    assert del_last.status_code == 400
    with pytest.raises(ValueError, match="last remaining page"):
        store.delete_page("page-crud", 1)

    # Add page 2 & clone page 2 -> page 3
    p2_res = client.post(
        "/api/projects/page-crud/pages/2",
        json={"template_id": "dialogue", "scene_header": "ACT I"},
    )
    assert p2_res.status_code == 201
    assert p2_res.json()["page"]["template_id"] == "dialogue_duel_5panel"

    # Seed page 2 slot s1 with art + balloon before cloning
    with store.get_lock("page-crud"):
        proj = store.get_project("page-crud")
        p2_s1 = proj.pages[1].slots["s1"]
        p2_s1.chunks = ["Hero", "Coat", "Desk", "Office"]
        p2_s1.balloons = [Balloon(speaker="Hero", text="Stay sharp.")]
        p2_s1.renders = [
            PanelRender(
                render_id="r_clone_src",
                image_path="panels/r_clone_src.png",
                width=1152,
                height=512,
                seed=42,
                engine_id="blueprint-local",
            )
        ]
        p2_s1.active_render_id = "r_clone_src"
        p2_s1.locked = True
        p2_s1.approval_state = "approved"
        store.save_project(proj)

    clone_res = client.post(
        "/api/projects/page-crud/pages/3",
        json={"clone_from_page": 2, "scene_header": "CLONED ACT"},
    )
    assert clone_res.status_code == 201
    cloned_page = clone_res.json()["page"]
    assert cloned_page["composite_path"] is None
    assert cloned_page["slots"]["s1"]["renders"] == []
    assert cloned_page["slots"]["s1"]["active_render_id"] is None
    assert cloned_page["slots"]["s1"]["locked"] is False
    assert cloned_page["slots"]["s1"]["chunks"] == ["Hero", "Coat", "Desk", "Office"]
    assert len(cloned_page["slots"]["s1"]["balloons"]) == 1

    # Reorder pages via permutation
    reorder = client.patch(
        "/api/projects/page-crud/pages/1",
        json={"new_order": [3, 1, 2]},
    )
    assert reorder.status_code == 200
    headers = [p["scene_header"] for p in reorder.json()["project"]["pages"]]
    assert headers == ["CLONED ACT", "PAGE 1", "ACT I"]

    # Delete rejects invalid explicit page_numbers without clamping
    for invalid_n in (0, -1, 99, None):
        with pytest.raises(ValueError):
            store.delete_page("page-crud", invalid_n)
    assert client.delete("/api/projects/page-crud/pages/0").status_code == 400
    assert client.delete("/api/projects/page-crud/pages/-1").status_code == 400
    assert client.delete("/api/projects/page-crud/pages/99").status_code == 400

    # Delete page 2 of 3 succeeds and renumbers remaining pages 1..2
    del_mid = client.delete("/api/projects/page-crud/pages/2")
    assert del_mid.status_code == 200
    remaining = del_mid.json()["project"]["pages"]
    assert [p["page_number"] for p in remaining] == [1, 2]


# ---------------------------------------------------------------------------
# 7. Non-Destructive Template Switch & panel_id Preservation
# ---------------------------------------------------------------------------


def test_non_destructive_template_switch_and_panel_id_preservation(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project(
        slug="tpl-switch",
        title="Template Switch",
        initial_template="escalation_hero_insets",
        page_count=2,
    )

    with store.get_lock("tpl-switch"):
        cur = store.get_project("tpl-switch")
        p1 = cur.pages[0]
        p1.composite_path = "pages/page_01.png"
        for sid in ("s1", "s2", "s3", "s4"):
            slot = p1.slots[sid]
            slot.chunks = [f"Char {sid}", "Jacket", "Glance", "Hallway"]
            slot.renders = [
                PanelRender(
                    render_id=f"ren_{sid}",
                    image_path=f"panels/{sid}.png",
                    width=768,
                    height=896,
                    seed=100,
                    engine_id="blueprint-local",
                    qa_report=VlmQaReport(width=768, height=896),
                )
            ]
            slot.active_render_id = f"ren_{sid}"
            slot.balloons = [
                Balloon(
                    speaker="Alice",
                    text=f"Line {sid}",
                    coords=(0.1, 0.1, 0.5, 0.3),
                    lock_coords=True,
                )
            ]
            slot.locked = True
            slot.approval_state = "approved"

        # Also put art on Page 2 s1 so we test panel_id preservation on delete_page(1)
        p2_s1 = cur.pages[1].slots["s1"]
        p2_s1.renders = [
            PanelRender(
                render_id="ren_p2_s1",
                image_path="panels/p2_s1.png",
                width=1024,
                height=640,
                seed=202,
                engine_id="blueprint-local",
            )
        ]
        p2_s1.active_render_id = "ren_p2_s1"
        store.save_project(cur)

    # Switch Page 1 -> turning_point_4panel, then -> establishing_5panel
    p1_after_tp, _ = store.switch_page_template("tpl-switch", 1, "turning_point_4panel")
    assert p1_after_tp.composite_path is None
    assert len(p1_after_tp.snapshots) == 1
    assert p1_after_tp.snapshots[0].template_id == "escalation_hero_insets"

    p1_after_est, _ = store.switch_page_template("tpl-switch", 1, "establishing_5panel")
    assert len(p1_after_est.snapshots) == 2
    assert set(p1_after_est.slots.keys()) == {"s1", "s2", "s3", "s4", "s5"}
    for sid in ("s1", "s2", "s3", "s4"):
        s = p1_after_est.slots[sid]
        assert s.panel_id == f"p1_{sid}"
        assert s.active_render_id == f"ren_{sid}"
        assert s.locked is True
        assert s.approval_state == "approved"
        assert s.balloons[0].coords == (0.1, 0.1, 0.5, 0.3)
        assert s.balloons[0].lock_coords is True

    assert p1_after_est.slots["s5"].panel_id == "p1_s5"
    assert p1_after_est.slots["s5"].renders == []

    # Deleting Page 1 renumbers Page 2 -> Page 1 while preserving p2_s1 panel_id on art slot!
    after_del = store.delete_page("tpl-switch", 1)
    assert len(after_del.pages) == 1
    assert after_del.pages[0].page_number == 1
    assert after_del.pages[0].slots["s1"].panel_id == "p2_s1"
    # Empty slot s2 on Page 2 gets renumbered to p1_s2
    assert after_del.pages[0].slots["s2"].panel_id == "p1_s2"


# ---------------------------------------------------------------------------
# 8. resolve_slot Multi-Page Contract & Lock Endpoint
# ---------------------------------------------------------------------------


def test_resolve_slot_multipage_contract(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(tmp_path)
    store: ProjectStore = client.app.state.project_store

    # Single-page project
    client.post(
        "/api/projects",
        json={"slug": "slot-res", "title": "Slot Resolution", "page_count": 1},
    )
    page, slot = store.resolve_slot("slot-res", "s1")
    assert page.page_number == 1
    assert slot.panel_id == "p1_s1"

    # Add page 2 -> s1 is now ambiguous unless page_number or panel_id is specified
    client.post("/api/projects/slot-res/pages/2", json={"template_id": "escalation_hero_insets"})

    page2, slot2 = store.resolve_slot("slot-res", "p2_s2")
    assert page2.page_number == 2
    assert slot2.slot_id == "s2"

    with pytest.raises(AmbiguousSlotError):
        store.resolve_slot("slot-res", "s1")

    p2_s1_page, p2_s1 = store.resolve_slot("slot-res", "s1", page_number=2)
    assert p2_s1_page.page_number == 2
    assert p2_s1.panel_id == "p2_s1"

    with pytest.raises(SlotNotFoundError):
        store.resolve_slot("slot-res", "nonexistent_slot")

    # Lock endpoint: ambiguous without page_number -> 400
    ambig_resp = client.post("/api/projects/slot-res/slots/s1/lock")
    assert ambig_resp.status_code == 400

    # Lock via unique panel_id -> toggles locked & approval_state
    lock_by_panel = client.post("/api/projects/slot-res/slots/p2_s1/lock")
    assert lock_by_panel.status_code == 200
    assert lock_by_panel.json()["page_number"] == 2
    assert lock_by_panel.json()["slot"]["locked"] is True
    assert lock_by_panel.json()["slot"]["approval_state"] == "approved"

    # Unlock via slot_id + ?page_number=2
    unlock_by_query = client.post("/api/projects/slot-res/slots/s1/lock?page_number=2")
    assert unlock_by_query.status_code == 200
    assert unlock_by_query.json()["slot"]["locked"] is False
    assert unlock_by_query.json()["slot"]["approval_state"] == "draft"


# ---------------------------------------------------------------------------
# 9. SSE Bus Monotonic IDs, Ring Buffer Eviction & Last-Event-ID Replay
# ---------------------------------------------------------------------------


def test_sse_bus_monotonic_ids_and_last_event_id_replay(tmp_path: Path) -> None:
    # Part A: Ring buffer eviction + cross-thread publish + Last-Event-ID replay
    small_bus = SSEBus(maxlen=3)
    for idx in range(5):
        small_bus.publish("demo", "render.signpost", {"seq": idx + 1})
    buffered = small_bus.channel("demo").buffered_events()
    assert [ev.id for ev in buffered] == [3, 4, 5]

    async def exercise_async_subscribe() -> list[int]:
        replay, q, unsub = small_bus.subscribe("demo", last_event_id=3)
        received_ids = [ev.id for ev in replay]

        def bg_publish() -> None:
            small_bus.publish("demo", "render.preview", {"preview_b64_jpeg": "abc"})
            small_bus.publish("demo", "render.completed", {"render": {"render_id": "r1"}})

        t = threading.Thread(target=bg_publish)
        t.start()
        t.join(timeout=5)

        ev1 = await asyncio.wait_for(q.get(), timeout=2.0)
        ev2 = await asyncio.wait_for(q.get(), timeout=2.0)
        received_ids.extend([ev1.id, ev2.id])
        unsub()
        return received_ids

    all_ids = asyncio.run(exercise_async_subscribe())
    assert all_ids == [4, 5, 6, 7]

    # Part B: FastAPI SSE endpoint /api/projects/{slug}/stream + Last-Event-ID replay
    client, _, _, _ = _make_client(tmp_path)
    client.post("/api/projects", json={"slug": "sse-proj", "title": "SSE Project"})
    bus: SSEBus = client.app.state.sse_bus

    e1 = bus.publish("sse-proj", "render.signpost", {"job_id": "j1", "slot_id": "s1", "step": 1, "total_steps": 4, "stage": "init"})
    e2 = bus.publish("sse-proj", "render.preview", {"job_id": "j1", "slot_id": "s1", "preview_b64_jpeg": "jpeg1"})
    e3 = bus.publish("sse-proj", "render.completed", {"job_id": "j1", "slot_id": "s1", "render": {"render_id": "r1"}})
    e4 = bus.publish("sse-proj", "engine.approval_required", {"engine_id": "ws", "scope": "window", "job_id": "j1", "panel_id": "p1_s1", "reason": "needs lease"})
    e5 = bus.publish("sse-proj", "engine.status", {"engine_id": "blueprint-local", "status": "online", "summary": "ok"})
    assert [e1.id, e2.id, e3.id, e4.id, e5.id] == [1, 2, 3, 4, 5]

    frames: list[tuple[int, str, dict]] = []
    with client.stream(
        "GET",
        "/api/projects/sse-proj/stream",
        headers={"Last-Event-ID": "2"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"

        cur_id: int | None = None
        cur_event: str | None = None
        for line in resp.iter_lines():
            if line.startswith("id: "):
                cur_id = int(line[4:])
            elif line.startswith("event: "):
                cur_event = line[7:]
            elif line.startswith("data: "):
                cur_data = json.loads(line[6:])
                assert cur_id is not None and cur_event is not None
                frames.append((cur_id, cur_event, cur_data))
                cur_id = None
                cur_event = None
                if len(frames) == 3:
                    break

    assert [f[0] for f in frames] == [3, 4, 5]
    assert [f[1] for f in frames] == [
        "render.completed",
        "engine.approval_required",
        "engine.status",
    ]


# ---------------------------------------------------------------------------
# 10. Wave 1 Director Chat Offline Workbench & Static SPA
# ---------------------------------------------------------------------------


def test_director_chat_wave1_fallback_and_spa_index(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(tmp_path)
    client.post("/api/projects", json={"slug": "chat-proj", "title": "Chat Comic"})

    chat_res = client.post(
        "/api/projects/chat-proj/director/chat",
        json={"prompt": "Outline page 1 pacing", "autonomy_level": 3, "active_page_number": 1},
    )
    assert chat_res.status_code == 200
    cdata = chat_res.json()
    assert cdata["ok"] is True
    assert cdata["mode"] == "offline_fallback"
    assert cdata["plan_preview"]["autonomy_level"] == 3
    assert len(cdata["project"]["chat_history"]) == 2

    spa = client.get("/")
    assert spa.status_code == 200
    assert "PANELPRESS" in spa.text


# ---------------------------------------------------------------------------
# 11. Iteration 2 Regression Tests (Challenger Bugs 1-5 & Reviewer Hardening)
# ---------------------------------------------------------------------------


def test_patch_page_atomic_rollback_and_validation_422(tmp_path: Path) -> None:
    client, _, _, proj_dir = _make_client(tmp_path)
    create_res = client.post(
        "/api/projects",
        json={
            "slug": "atomic-patch",
            "title": "Atomic Patch",
            "initial_template": "escalation_hero_insets",
            "page_count": 2,
        },
    )
    assert create_res.status_code == 201
    pjson = proj_dir / "atomic-patch" / "project.json"
    bytes_before = pjson.read_bytes()

    # Compound PATCH with template_id + invalid slot crop_center -> 422 (not 400) & zero disk mutation
    bad_slot_res = client.patch(
        "/api/projects/atomic-patch/pages/1",
        json={
            "template_id": "establishing_5panel",
            "slots": {"s1": {"crop_center": [9.0, 0.5]}},
        },
    )
    assert bad_slot_res.status_code == 422
    assert isinstance(bad_slot_res.json()["detail"], list)
    assert pjson.read_bytes() == bytes_before

    # Invalid Slot.chunks -> 422 (ValidationError not shadowed by ValueError)
    bad_chunks_res = client.patch(
        "/api/projects/atomic-patch/pages/1",
        json={"slots": {"s1": {"chunks": ["only_one"]}}},
    )
    assert bad_chunks_res.status_code == 422
    assert isinstance(bad_chunks_res.json()["detail"], list)
    assert pjson.read_bytes() == bytes_before

    # Compound PATCH with scene_header + invalid new_order -> 400 & zero disk mutation
    bad_order_res = client.patch(
        "/api/projects/atomic-patch/pages/1",
        json={"scene_header": "LEAKED_BEFORE_ERROR", "new_order": [1, 1]},
    )
    assert bad_order_res.status_code == 400
    assert pjson.read_bytes() == bytes_before


def test_patch_page_with_reorder_returns_moved_page(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(tmp_path)
    client.post(
        "/api/projects",
        json={"slug": "reorder-ret", "title": "Reorder Return", "page_count": 2},
    )
    client.patch("/api/projects/reorder-ret/pages/1", json={"scene_header": "ORIG_P1"})
    client.patch("/api/projects/reorder-ret/pages/2", json={"scene_header": "ORIG_P2"})

    res = client.patch(
        "/api/projects/reorder-ret/pages/1",
        json={"scene_header": "RENAMED_P1", "new_order": [2, 1]},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["page"]["page_number"] == 2
    assert data["page"]["scene_header"] == "RENAMED_P1"
    assert [p["scene_header"] for p in data["project"]["pages"]] == ["ORIG_P2", "RENAMED_P1"]


def test_patch_project_clears_nullable_engine_fields_and_guards_non_nullable(
    tmp_path: Path,
) -> None:
    client, _, _, _ = _make_client(tmp_path)
    create_res = client.post(
        "/api/projects",
        json={
            "slug": "clear-engines",
            "title": "Clear Engines",
            "default_image_engine_id": "blueprint-local",
            "default_writer_engine_id": "writer-1",
        },
    )
    assert create_res.status_code == 201
    assert create_res.json()["project"]["default_writer_engine_id"] == "writer-1"

    cleared = client.patch(
        "/api/projects/clear-engines",
        json={"default_writer_engine_id": None, "default_image_engine_id": None},
    )
    assert cleared.status_code == 200
    assert cleared.json()["project"]["default_writer_engine_id"] is None
    assert cleared.json()["project"]["default_image_engine_id"] is None

    # Non-nullable field explicitly set to null must be rejected
    bad_null = client.patch(
        "/api/projects/clear-engines",
        json={"title": None},
    )
    assert bad_null.status_code in {400, 422}


def test_whitespace_engine_name_rejected_and_stripped(tmp_path: Path) -> None:
    client, _, _, _ = _make_client(tmp_path)
    bad_post = client.post(
        "/api/engines",
        json={
            "name": "   ",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    assert bad_post.status_code == 422

    with pytest.raises(ValidationError):
        EngineConfig(
            id="ws-test",
            name=" \t\n ",
            role="writer",
            adapter="ollama",
            endpoint="http://127.0.0.1:11434",
        )
    with pytest.raises(ValidationError):
        EngineCreateRequest(
            name="   ",
            role="writer",
            adapter="ollama",
            endpoint="http://127.0.0.1:11434",
        )
    with pytest.raises(ValidationError):
        EnginePatchRequest(name="   ")

    ok_post = client.post(
        "/api/engines",
        json={
            "name": "  Trimmed Engine  ",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    assert ok_post.status_code == 201
    assert ok_post.json()["engine"]["name"] == "Trimmed Engine"

    bad_patch = client.patch("/api/engines/trimmed-engine", json={"name": "   "})
    assert bad_patch.status_code == 422


def test_resolve_template_id_rejects_short_substrings_and_hardening_checks(
    tmp_path: Path,
) -> None:
    for bad in ("s", "5", "a", "1234", "unknown_xyz"):
        with pytest.raises(ValueError):
            resolve_template_id(bad)

    assert resolve_template_id("cover") == "front_cover_hero"
    assert resolve_template_id("establishing_5panel") == "establishing_5panel"

    # Reviewer Finding 1: GET /api/health?probe=true should not double-probe engines
    client, _, _, _ = _make_client(tmp_path)
    registry = client.app.state.engine_registry
    probe_calls: list[str] = []
    orig_probe = registry.probe

    def counting_probe(eng):
        probe_calls.append(eng.id)
        return orig_probe(eng)

    registry.probe = counting_probe
    health_res = client.get("/api/health?probe=true")
    assert health_res.status_code == 200
    assert probe_calls == ["blueprint-local"]

    # Reviewer Finding 3: _renumber_pages Pass 1 reserves non-standard panel_id on empty slot
    store: ProjectStore = client.app.state.project_store
    store.create_project(slug="panel-id-res", title="Panel ID Reserve", page_count=3)
    with store.get_lock("panel-id-res"):
        proj = store.get_project("panel-id-res")
        # Page 3 empty unlocked slot holds legacy custom panel_id "p2_s1"
        proj.pages[2].slots["s1"].panel_id = "p2_s1"
        store.save_project(proj)
    after_del = store.delete_page("panel-id-res", 1)
    page1_pid = after_del.pages[0].slots["s1"].panel_id
    page2_pid = after_del.pages[1].slots["s1"].panel_id
    assert page2_pid == "p2_s1"
    assert page1_pid != page2_pid

    # Reviewer Finding 5: director_chat appends body.prompt when body.messages is also provided
    captured_messages: list[list[dict[str, str]]] = []

    class _FakeWriterAdapter:
        adapter_type = "ollama"

        def probe(self, engine):
            raise NotImplementedError

        def chat(self, engine, messages, **kwargs):
            captured_messages.append(messages)
            return {"content": "ok", "model": "fake-model", "mode": "ollama"}

    client.post(
        "/api/engines",
        json={
            "id": "fake-writer",
            "name": "Fake Writer",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    registry.register_writer_adapter("ollama", _FakeWriterAdapter())
    client.post("/api/projects", json={"slug": "chat-msgs", "title": "Chat Msgs"})
    chat_res = client.post(
        "/api/projects/chat-msgs/director/chat",
        json={
            "engine_id": "fake-writer",
            "messages": [
                {"role": "user", "content": "Prior user"},
                {"role": "assistant", "content": "Prior assistant"},
            ],
            "prompt": "New user turn",
        },
    )
    assert chat_res.status_code == 200
    assert captured_messages[-1][-1] == {"role": "user", "content": "New user turn"}


def test_empty_slot_render_rejected_422_on_non_blueprint_engine(tmp_path: Path) -> None:
    """Track 3a: non-blueprint engines fail fast with 422 before hitting gate/GPU on empty slots."""
    client, _, _, _ = _make_client(tmp_path)
    client.post(
        "/api/engines",
        json={
            "id": "dt-guard",
            "name": "DT Guard",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "127.0.0.1:7859",
            "guard_policy": {"require_human_approval": True},
        },
    )
    client.post("/api/projects", json={"slug": "empty-guard", "title": "Empty Guard"})

    # 1. Explicit require_prompt=True rejects blank s1 with 422
    res = client.post(
        "/api/projects/empty-guard/slots/s1/render?page_number=1",
        json={"engine_id": "dt-guard", "require_prompt": True},
    )
    assert res.status_code == 422
    assert "empty prompt chunks" in res.json()["detail"].lower()

    # Blueprint still permits blank chunks for rapid wireframe mockups
    bp_res = client.post(
        "/api/projects/empty-guard/slots/s1/render?page_number=1",
        json={"engine_id": "blueprint-local"},
    )
    assert bp_res.status_code == 200

    # 2. Populated slot with require_prompt=True passes the empty-slot check and reaches ProtectedNodeGate (409 headroom fail-closed)
    patch_res = client.patch(
        "/api/projects/empty-guard/pages/1",
        json={"slots": {"s1": {"chunks": ["1girl", "red cloak", "", ""]}}},
    )
    assert patch_res.status_code == 200
    populated_res = client.post(
        "/api/projects/empty-guard/slots/s1/render?page_number=1",
        json={"engine_id": "dt-guard", "require_prompt": True},
    )
    assert populated_res.status_code == 409
    assert "empty prompt chunks" not in populated_res.json()["detail"].lower()


def test_create_project_smart_default_image_engine(tmp_path: Path) -> None:
    """Track A: POST /api/projects auto-selects enabled draw_things_grpc engine when omitted."""
    client, _, _, _ = _make_client(tmp_path)

    # 1. With only blueprint-local configured, defaults to blueprint-local
    r_bp = client.post("/api/projects", json={"slug": "only-bp", "title": "Only BP"})
    assert r_bp.status_code == 201
    assert r_bp.json()["project"]["default_image_engine_id"] == "blueprint-local"

    # 2. Add an enabled non-blueprint image engine (e.g. draw_things_grpc)
    client.post(
        "/api/engines",
        json={
            "id": "mac-drawthings",
            "name": "Mac Draw Things",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "workstation.local:7859",
            "enabled": True,
        },
    )

    r_auto = client.post("/api/projects", json={"slug": "auto-dt", "title": "Auto DT"})
    assert r_auto.status_code == 201
    assert r_auto.json()["project"]["default_image_engine_id"] == "mac-drawthings"

    # 3. Explicit default_image_engine_id='blueprint-local' is still respected
    r_explicit = client.post(
        "/api/projects",
        json={
            "slug": "explicit-bp",
            "title": "Explicit BP",
            "default_image_engine_id": "blueprint-local",
        },
    )
    assert r_explicit.status_code == 201
    assert r_explicit.json()["project"]["default_image_engine_id"] == "blueprint-local"


def test_cast_sheet_pin_delete_generate_and_protected_gate(tmp_path: Path) -> None:
    """Track D: cast sheet pin/delete/generate endpoints obey path safety and ProtectedNodeGate."""
    client, _, _, _ = _make_client(tmp_path)
    client.post(
        "/api/engines",
        json={
            "id": "dt-protected",
            "name": "DT Protected",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "workstation.local:7859",
            "enabled": True,
            "guard_policy": {
                "headroom_url": None,
                "require_human_approval": True,
            },
        },
    )
    # Bypass headroom unconfigured failure by testing generate=True on blueprint-local AND protected 202 via permissive headroom URL/eval mock
    client.post(
        "/api/projects",
        json={
            "slug": "cast-sheets",
            "title": "Cast Sheets",
            "default_image_engine_id": "blueprint-local",
        },
    )
    from panelpress.models import CastMember, ProjectPatchRequest

    store: ProjectStore = client.app.state.project_store
    store.patch_project(
        "cast-sheets",
        ProjectPatchRequest(
            cast={
                "papa_bear": CastMember(
                    id="papa_bear",
                    name="Papa Bear",
                    canonical_hair_lock="large brown grizzly bear",
                    default_wardrobe="blue plaid vest",
                )
            }
        ),
    )

    # Render s1 so a valid project panel PNG exists to pin
    r_bp = client.post(
        "/api/projects/cast-sheets/slots/s1/render?page_number=1",
        json={"engine_id": "blueprint-local"},
    )
    assert r_bp.status_code == 200
    img_path = r_bp.json()["render"]["image_path"]

    # 1. Reject traversal
    bad_pin = client.post(
        "/api/projects/cast-sheets/cast/papa_bear/sheet",
        json={"image_path": "../secret.png"},
    )
    assert bad_pin.status_code == 400

    # 2. Pin existing panel PNG
    ok_pin = client.post(
        "/api/projects/cast-sheets/cast/papa_bear/sheet",
        json={"image_path": img_path},
    )
    assert ok_pin.status_code == 200, ok_pin.text
    assert ok_pin.json()["sheet_path"] == img_path
    assert ok_pin.json()["cast_member"]["sheet_paths"] == [img_path]

    # 3. Generate new cast sheet on blueprint-local
    gen_bp = client.post(
        "/api/projects/cast-sheets/cast/papa_bear/sheet",
        json={"generate": True, "engine_id": "blueprint-local"},
    )
    assert gen_bp.status_code == 200, gen_bp.text
    gen_path = gen_bp.json()["sheet_path"]
    assert gen_path.startswith("cast/papa_bear_sheet_")
    assert gen_bp.json()["cast_member"]["sheet_paths"] == [gen_path, img_path]

    # 4. Delete pinned sheet
    del_res = client.delete(
        f"/api/projects/cast-sheets/cast/papa_bear/sheet?image_path={img_path}"
    )
    assert del_res.status_code == 200
    assert del_res.json()["cast_member"]["sheet_paths"] == [gen_path]

    # 5. Protected Node without approval returns 202 approval_needed when headroom is eligible
    from panelpress.models import HeadroomEvaluation

    gate = client.app.state.engine_registry.approval_gate
    orig_eval = gate.evaluate_node_eligibility
    gate.evaluate_node_eligibility = lambda *a, **kw: HeadroomEvaluation(
        eligible=True, online=True, headroom_reachable=True
    )
    try:
        from panelpress.adapters.base import EngineProbeResult

        fake_dt = type(
            "_FakeDt",
            (),
            {
                "adapter_type": "draw_things_grpc",
                "probe": lambda self, eng: EngineProbeResult(
                    engine_id=eng.id, adapter=eng.adapter, status="online", online=True
                ),
            },
        )()
        client.app.state.engine_registry.register_image_adapter("draw_things_grpc", fake_dt)
        gen_202 = client.post(
            "/api/projects/cast-sheets/cast/papa_bear/sheet",
            json={"generate": True, "engine_id": "dt-protected"},
        )
        assert gen_202.status_code == 202, gen_202.text
        assert gen_202.json()["approval_needed"] is True
    finally:
        gate.evaluate_node_eligibility = orig_eval


def test_config_manager_isolates_sibling_local_yaml(tmp_path: Path, monkeypatch) -> None:
    """Passing an explicit config_path in another directory writes studio.local.yaml beside it, never to CWD."""
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(cwd_dir)
    for env_key in ("PANELPRESS_LOCAL_CONFIG", "FARM_DATA_DIR", "TIINY_DATA_DIR"):
        monkeypatch.delenv(env_key, raising=False)

    cfg_dir = tmp_path / "isolated_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    base_yaml = cfg_dir / "studio.yaml"
    base_yaml.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\nengines:\n"
        "  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n",
        encoding="utf-8",
    )

    mgr = ConfigManager(base_yaml)
    mgr.upsert_engine(
        EngineConfig(
            id="isolated-writer",
            name="Isolated Writer",
            role="writer",
            adapter="ollama",
            endpoint="http://127.0.0.1:11434",
            enabled=True,
        )
    )

    sibling_local = cfg_dir / "studio.local.yaml"
    assert sibling_local.is_file()
    assert "isolated-writer" in sibling_local.read_text(encoding="utf-8")
    assert not (cwd_dir / "studio.local.yaml").exists()


def test_delete_project_store_and_rest_conflict_guards(tmp_path: Path) -> None:
    """Slice 3 Track 3A: ProjectStore.delete_project and DELETE /api/projects/{slug} guards."""
    from panelpress.jobs import get_job_manager
    from panelpress.models import ChapterProductionJob
    from panelpress.project_store import ProjectNotFoundError
    from panelpress.showrunner import (
        _ACTIVE_PLAN_CANCELS,
        _ACTIVE_PLAN_CANCELS_LOCK,
        _ACTIVE_TURN_CANCELS,
        _ACTIVE_TURN_CANCELS_LOCK,
        has_active_turn_or_plan,
    )

    client, _cfg_path, _loc_path, proj_dir = _make_client(tmp_path)
    store: ProjectStore = client.app.state.project_store

    # 1. Store-level delete_project: invalid slug -> ValueError, missing -> ProjectNotFoundError
    with pytest.raises(ValueError):
        store.delete_project("../escape")
    with pytest.raises(ProjectNotFoundError):
        store.delete_project("does-not-exist")

    store.create_project(slug="store-del", title="Store Delete")
    assert (proj_dir / "store-del" / "project.json").is_file()
    assert store.delete_project("store-del") == "store-del"
    assert not (proj_dir / "store-del").exists()

    # 2. REST DELETE /api/projects/{slug}: 400 invalid slug, 404 missing
    assert client.delete("/api/projects/bad!slug").status_code == 400
    assert client.delete("/api/projects/missing-proj").status_code == 404

    # 3. Conflict guards return 409 without deleting project
    client.post("/api/projects", json={"slug": "guarded-proj", "title": "Guarded"})
    client.app.state.page_composite_meta = {
        ("guarded-proj", 1): {"slots": {}},
        ("other-proj", 1): {"slots": {}},
    }

    # 3a. Chapter production job running -> 409
    class _FakeChapterMgr:
        def get_status(self, slug: str) -> ChapterProductionJob | None:
            if slug == "guarded-proj":
                return ChapterProductionJob(slug=slug, status="running")
            return None

    client.app.state.chapter_manager = _FakeChapterMgr()
    r_ch = client.delete("/api/projects/guarded-proj")
    assert r_ch.status_code == 409
    assert "chapter" in r_ch.json()["detail"].lower()
    client.app.state.chapter_manager = None

    # 3b. Render job running in JobManager -> 409
    mgr = get_job_manager(client.app)
    release_job = threading.Event()
    entered_job = threading.Event()
    mgr.submit(
        "rjob_block_del",
        meta={"kind": "render_slot", "slug": "guarded-proj", "engine_id": "blueprint-local"},
        fn=lambda _ev: (entered_job.set(), release_job.wait(timeout=3.0), {"ok": True})[2],
    )
    assert entered_job.wait(timeout=2.0)
    r_rj = client.delete("/api/projects/guarded-proj")
    assert r_rj.status_code == 409
    assert "render job" in r_rj.json()["detail"].lower()
    release_job.set()
    # Wait for job to finish cleanly
    for _ in range(50):
        if not mgr.has_running_for_slug("guarded-proj"):
            break
        threading.Event().wait(0.02)

    # 3c. Active Showrunner turn -> 409
    turn_ev = threading.Event()
    with _ACTIVE_TURN_CANCELS_LOCK:
        _ACTIVE_TURN_CANCELS.setdefault("guarded-proj", {})["turn_test_1"] = turn_ev
    try:
        assert has_active_turn_or_plan("guarded-proj") is True
        r_turn = client.delete("/api/projects/guarded-proj")
        assert r_turn.status_code == 409
        assert "showrunner" in r_turn.json()["detail"].lower()
    finally:
        with _ACTIVE_TURN_CANCELS_LOCK:
            _ACTIVE_TURN_CANCELS.pop("guarded-proj", None)

    # 3d. Active Showrunner plan -> 409
    plan_ev = threading.Event()
    with _ACTIVE_PLAN_CANCELS_LOCK:
        _ACTIVE_PLAN_CANCELS[("guarded-proj", "plan_test_1")] = plan_ev
    try:
        assert has_active_turn_or_plan("guarded-proj") is True
        r_plan = client.delete("/api/projects/guarded-proj")
        assert r_plan.status_code == 409
        assert "showrunner" in r_plan.json()["detail"].lower()
    finally:
        with _ACTIVE_PLAN_CANCELS_LOCK:
            _ACTIVE_PLAN_CANCELS.pop(("guarded-proj", "plan_test_1"), None)

    assert has_active_turn_or_plan("guarded-proj") is False

    # 4. Success: deletes project directory & prunes page_composite_meta for deleted slug only
    r_ok = client.delete("/api/projects/guarded-proj")
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json() == {"ok": True, "deleted_slug": "guarded-proj"}
    assert not (proj_dir / "guarded-proj").exists()
    assert ("guarded-proj", 1) not in client.app.state.page_composite_meta
    assert ("other-proj", 1) in client.app.state.page_composite_meta
    assert client.get("/api/projects/guarded-proj").status_code == 404


# ---------------------------------------------------------------------------
# 12. Wave 1/2/4 Schema Backward Compatibility, No-Mutation Read & Store Persistence
# ---------------------------------------------------------------------------


def test_legacy_v1_project_loads_with_defaults_and_read_never_mutates_disk(tmp_path: Path) -> None:
    """Legacy schema_version=1 project.json files load with Wave 1/2/4 defaults and zero disk writes on read."""
    projects_dir = tmp_path / "projects"
    proj_dir = projects_dir / "legacy-v1"
    proj_dir.mkdir(parents=True)
    pjson = proj_dir / "project.json"

    legacy_payload = {
        "schema_version": 1,
        "slug": "legacy-v1",
        "title": "Legacy Starlight",
        "subtitle": "Chapter 1",
        "issue_badge": "ISSUE #01",
        "synopsis": "A clean-room legacy fixture.",
        "autonomy_level": 2,
        "default_image_engine_id": "blueprint-local",
        "default_writer_engine_id": None,
        "cast": {
            "kai": {
                "id": "kai",
                "name": "Kai Mercer",
                "canonical_hair_lock": "short silver hair",
                "default_wardrobe": "navy flight jacket",
                "sheet_paths": ["cast/kai_base.png"],
                "variant_sheets": {},
            }
        },
        "pages": [
            {
                "page_number": 1,
                "template_id": "establishing_5panel",
                "scene_header": "ROOFTOP",
                "slots": {
                    f"s{i}": {
                        "slot_id": f"s{i}",
                        "panel_id": f"p1_s{i}",
                        "panel_type": "character",
                        "chunks": ["Kai Mercer", "navy flight jacket", "medium shot", "rooftop"],
                        "character_profile_ids": ["kai"] if i == 1 else [],
                        "renders": (
                            [
                                {
                                    "render_id": "ren_legacy_1",
                                    "image_path": "panels/p1_s1.png",
                                    "width": 512,
                                    "height": 512,
                                    "seed": 7,
                                    "engine_id": "blueprint-local",
                                }
                            ]
                            if i == 1
                            else []
                        ),
                        "active_render_id": "ren_legacy_1" if i == 1 else None,
                    }
                    for i in range(1, 6)
                },
            }
        ],
    }
    raw_text = json.dumps(legacy_payload, indent=2)
    pjson.write_text(raw_text, encoding="utf-8")
    bytes_before = pjson.read_bytes()
    mtime_before = pjson.stat().st_mtime_ns

    store = ProjectStore(projects_dir)
    listed = store.list_projects()
    assert len(listed) == 1
    assert listed[0]["slug"] == "legacy-v1"

    loaded = store.get_project("legacy-v1")
    assert loaded.schema_version == 1
    assert loaded.writing_pacing == "co_write"
    assert loaded.cast_sheet_engine_id is None
    assert loaded.cast_sheet_model is None

    kai = loaded.cast["kai"]
    assert kai.wardrobe_states == {}
    assert kai.sheet_engine_id is None
    assert kai.sheet_model is None

    s1 = loaded.pages[0].slots["s1"]
    assert s1.character_states == {}
    r1 = s1.renders[0]
    assert r1.resolved_cast_ids == []
    assert r1.reference_images_used == []
    assert r1.compiled_prompt == ""
    assert r1.compiled_negative_prompt == ""
    assert r1.used_reference_labels == []
    assert r1.cast_wardrobe_override_mode == {}

    # Read operations must never write or mutate project.json on disk
    assert pjson.read_bytes() == bytes_before
    assert pjson.stat().st_mtime_ns == mtime_before


def test_store_persists_wardrobe_states_cast_style_lock_render_receipt_and_pacing(
    tmp_path: Path,
) -> None:
    """Wave 1/2/4 fields persist cleanly across create, patch, cast upsert, page patch, and chapter clone."""
    from panelpress.models import CastSheetQaReport, CastWardrobeState, ProjectPatchRequest

    store = ProjectStore(tmp_path / "projects")
    created = store.create_project(
        slug="waves-persist",
        title="Signal Crossing",
        cast_sheet_engine_id="blueprint-local",
        cast_sheet_model="flux-dev-sample",
    )
    assert created.writing_pacing == "co_write"
    assert created.cast_sheet_engine_id == "blueprint-local"
    assert created.cast_sheet_model == "flux-dev-sample"

    # Patch writing_pacing and clear/restore cast_sheet_model
    patched = store.patch_project(
        "waves-persist",
        ProjectPatchRequest(
            writing_pacing="full_issue",
            cast_sheet_model=None,
        ),
    )
    assert patched.writing_pacing == "full_issue"
    assert patched.cast_sheet_engine_id == "blueprint-local"
    assert patched.cast_sheet_model is None

    with pytest.raises(ValueError, match="cannot be null"):
        store.patch_project("waves-persist", {"writing_pacing": None})

    # Seed cast sheet + wardrobe state asset files inside source project dir
    src_dir = store.project_dir("waves-persist")
    (src_dir / "cast" / "mira_base.png").write_bytes(b"PNG_BASE")
    (src_dir / "cast" / "mira_formal.png").write_bytes(b"PNG_FORMAL")

    formal_state = CastWardrobeState(
        id="formal",
        label="Formal Gala",
        wardrobe="tailored emerald suit",
        accessories="silver lapel pin",
        sheet_notes="keep slicked-back hair",
        sheet_paths=["cast/mira_formal.png"],
        latest_sheet_qa=CastSheetQaReport(
            passed=True,
            score=94,
            sheet_path="cast/mira_formal.png",
        ),
    )
    member, _ = store.upsert_cast_member(
        "waves-persist",
        "mira",
        {
            "name": "Mira Vance",
            "default_wardrobe": "canvas courier coat",
            "sheet_engine_id": "blueprint-local",
            "sheet_model": "model-a",
            "wardrobe_states": {"formal": formal_state},
        },
    )
    assert member.sheet_engine_id == "blueprint-local"
    assert member.sheet_model == "model-a"
    assert "formal" in member.wardrobe_states
    assert member.wardrobe_states["formal"].label == "Formal Gala"

    # Partial cast upsert preserves wardrobe_states and allows clearing nullable sheet_model
    member2, _ = store.upsert_cast_member(
        "waves-persist",
        "mira",
        {"accessories": "brass compass", "sheet_model": None},
    )
    assert member2.accessories == "brass compass"
    assert member2.sheet_engine_id == "blueprint-local"
    assert member2.sheet_model is None
    assert "formal" in member2.wardrobe_states

    with pytest.raises(ValueError, match="cannot be null"):
        store.upsert_cast_member("waves-persist", "mira", {"wardrobe_states": None})

    # Persist slot.character_states and PanelRender receipt fields
    _, after_slot = store.patch_page(
        "waves-persist",
        1,
        {
            "slots": {
                "s1": {
                    "character_profile_ids": ["mira"],
                    "character_states": {"mira": "formal"},
                }
            }
        },
    )
    assert after_slot.pages[0].slots["s1"].character_states == {"mira": "formal"}

    with store.get_lock("waves-persist"):
        cur = store.get_project("waves-persist")
        cur.cast["mira"].sheet_paths = ["cast/mira_base.png"]
        cur.pages[0].slots["s1"].renders.append(
            PanelRender(
                render_id="ren_receipt_1",
                image_path="panels/p1_s1.png",
                width=512,
                height=512,
                seed=123,
                engine_id="blueprint-local",
                resolved_cast_ids=["mira"],
                reference_images_used=["cast/mira_formal.png"],
                compiled_prompt="Mira Vance in tailored emerald suit",
                compiled_negative_prompt="bad anatomy",
                used_reference_labels=["Mira Vance (Formal Gala)"],
                cast_wardrobe_override_mode={"mira": "state:formal"},
            )
        )
        cur.pages[0].slots["s1"].active_render_id = "ren_receipt_1"
        store.save_project(cur)

    reloaded = store.get_project("waves-persist")
    reloaded_render = reloaded.pages[0].slots["s1"].renders[0]
    assert reloaded_render.resolved_cast_ids == ["mira"]
    assert reloaded_render.reference_images_used == ["cast/mira_formal.png"]
    assert reloaded_render.compiled_prompt == "Mira Vance in tailored emerald suit"
    assert reloaded_render.compiled_negative_prompt == "bad anatomy"
    assert reloaded_render.used_reference_labels == ["Mira Vance (Formal Gala)"]
    assert reloaded_render.cast_wardrobe_override_mode == {"mira": "state:formal"}

    # Clone next chapter retains pacing, cast sheet lock, and wardrobe_states assets
    cloned = store.clone_next_chapter("waves-persist", {"new_slug": "waves-persist-ch2"})
    assert cloned.writing_pacing == "full_issue"
    assert cloned.cast_sheet_engine_id == "blueprint-local"
    cloned_mira = cloned.cast["mira"]
    assert cloned_mira.sheet_engine_id == "blueprint-local"
    assert "formal" in cloned_mira.wardrobe_states
    cloned_formal = cloned_mira.wardrobe_states["formal"]
    assert cloned_formal.sheet_paths == ["cast/mira_formal.png"]
    assert (store.project_dir("waves-persist-ch2") / "cast" / "mira_formal.png").is_file()
    assert cloned_formal.latest_sheet_qa is not None
    assert cloned_formal.latest_sheet_qa.sheet_path == "cast/mira_formal.png"


def test_cast_wardrobe_state_id_and_map_keys_reject_traversal(tmp_path: Path) -> None:
    """CastWardrobeState.id and CastMember.wardrobe_states keys enforce _ENGINE_ID_RE and key/id match."""
    from panelpress.models import CastMember, CastMemberUpsertRequest, CastWardrobeState

    for bad_id in ("x/../../escape", "../secret", "bad id", "", "   ", ".hidden"):
        with pytest.raises(ValidationError):
            CastWardrobeState(id=bad_id, label="Invalid")

    valid_state = CastWardrobeState(id="formal", label="Formal")
    with pytest.raises(ValidationError):
        CastMember(
            id="mira",
            name="Mira",
            wardrobe_states={"x/../../escape": valid_state},
        )
    with pytest.raises(ValidationError):
        CastMember(
            id="mira",
            name="Mira",
            wardrobe_states={"other_key": valid_state},
        )
    with pytest.raises(ValidationError):
        CastMemberUpsertRequest(
            wardrobe_states={"other_key": valid_state},
        )

    store = ProjectStore(tmp_path / "projects")
    store.create_project(slug="wardrobe-sec", title="Wardrobe Security")
    with pytest.raises(ValidationError):
        store.upsert_cast_member(
            "wardrobe-sec",
            "mira",
            {
                "name": "Mira",
                "wardrobe_states": {"x/../../escape": {"id": "x/../../escape", "label": "Escape"}},
            },
        )






