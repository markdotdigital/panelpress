"""Tier 1 Opaque-Box E2E Tests: Primary Feature Behavior across Areas A1-A11 (58 tests)."""

from __future__ import annotations

import time
from uuid import uuid4

import httpx
from PIL import Image
import pytest
import yaml

from tests.e2e.conftest import PanelPressServer
from tests.e2e.helpers import (
    collect_sse_events,
    make_rgba_alpha_mask_b64,
    make_uniform_alpha_luminance_mask_b64,
    sha256_file,
    verify_512_audit_crop,
    verify_b5_composite,
    verify_continuity_sheet,
    verify_tankobon_pdf,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]


def _uid(prefix: str = "t1") -> str:
    return f"{prefix}-{uuid4().hex[:8]}"


def _create_project(client: httpx.Client, *, slug: str | None = None, **kwargs) -> dict:
    payload = {"slug": slug or _uid("proj"), "title": "Tier 1 Test Comic", **kwargs}
    resp = client.post("/api/projects", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()["project"]


def _grant_human_approval(
    client: httpx.Client,
    engine_id: str,
    *,
    scope: str = "window",
    duration_minutes: float = 60.0,
    panel_id: str | None = None,
    job_id: str | None = None,
    extend: bool | None = None,
) -> dict:
    body: dict = {
        "action": "extend" if extend else "grant",
        "scope": scope,
        "duration_minutes": duration_minutes,
        "human_confirmed": True,
        "from_tool": False,
        "source": "human_ui",
        "granted_by": "human_ui",
    }
    if panel_id is not None:
        body["panel_id"] = panel_id
    if job_id is not None:
        body["job_id"] = job_id
    if extend is not None:
        body["extend"] = extend
    resp = client.post(f"/api/engines/{engine_id}/approval", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


# ---------------------------------------------------------------------------
# A1: Server Lifecycle, CLI, Health & Static SPA (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a1_01_cli_boots_healthy(live_server: PanelPressServer) -> None:
    with live_server.make_client() as cli:
        resp = cli.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True


def test_t1_a1_02_health_payload_templates_and_aliases(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["schema_version"] == 1
    assert data["dot_status"] == "online"
    engine_ids = {e["id"] for e in data["engines"]}
    assert "blueprint-local" in engine_ids
    assert len(data["koma_templates"]) == 10
    assert len(data["template_aliases"]) == 27


def test_t1_a1_03_health_probe_true(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.get("/api/health?probe=true")
    assert resp.status_code == 200
    data = resp.json()
    bp = next(e for e in data["engines"] if e["id"] == "blueprint-local")
    assert bp["online"] is True
    assert bp["status"] == "online"


def test_t1_a1_04_root_serves_static_spa_html(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "PANELPRESS" in resp.text.upper()


def test_t1_a1_05_spa_client_route_fallback(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.get("/projects/demo/canvas")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "PANELPRESS" in resp.text.upper()


# ---------------------------------------------------------------------------
# A2: Config Deep-Merge & Engine Registry CRUD (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a2_01_list_engines_includes_blueprint_and_probe(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.get("/api/engines")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    bp = next(e for e in data["engines"] if e["id"] == "blueprint-local")
    assert bp["adapter"] == "blueprint"
    assert bp["last_probe"]["online"] is True


def test_t1_a2_02_create_ollama_engine_writes_only_local_yaml(live_server: PanelPressServer) -> None:
    base_hash_before = sha256_file(live_server.workspace.config_path)
    with live_server.make_client() as cli:
        resp = cli.post(
            "/api/engines",
            json={
                "name": "Local Ollama Writer",
                "role": "writer",
                "adapter": "ollama",
                "endpoint": "http://127.0.0.1:11434",
                "default_model": "qwen2.5:14b",
            },
        )
    assert resp.status_code == 201, resp.text
    eng = resp.json()["engine"]
    assert eng["id"] == "local-ollama-writer"
    assert sha256_file(live_server.workspace.config_path) == base_hash_before
    local_data = yaml.safe_load(live_server.workspace.local_config_path.read_text(encoding="utf-8"))
    assert any(e["id"] == "local-ollama-writer" for e in local_data["engines"])


def test_t1_a2_03_create_all_wave1_adapter_types(live_server: PanelPressServer) -> None:
    payloads = [
        {
            "id": "dt-node",
            "name": "DT Node",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "127.0.0.1:7859",
            "device_limits": {"downscale_qwen": False, "use_cooldown": False},
            "guard_policy": {"headroom_url": "http://127.0.0.1:7865/status", "require_human_approval": True},
        },
        {
            "id": "tiiny-npu",
            "name": "Tiiny NPU",
            "role": "both",
            "adapter": "tiiny_ai",
            "endpoint": "http://127.0.0.1:8080",
            "npu_cap_pct": 88,
        },
        {
            "id": "lms-writer",
            "name": "LM Studio",
            "role": "writer",
            "adapter": "lm_studio",
            "endpoint": "http://127.0.0.1:1234",
        },
        {
            "id": "oai-writer",
            "name": "OpenAI Compat",
            "role": "writer",
            "adapter": "openai_compat",
            "endpoint": "http://127.0.0.1:8000",
        },
    ]
    with live_server.make_client() as cli:
        for p in payloads:
            resp = cli.post("/api/engines", json=p)
            assert resp.status_code == 201, resp.text
        listed = cli.get("/api/engines").json()["engines"]
    listed_ids = {e["id"] for e in listed}
    for p in payloads:
        assert p["id"] in listed_ids


def test_t1_a2_04_patch_engine_deep_merges_guard_policy(live_server: PanelPressServer) -> None:
    with live_server.make_client() as cli:
        create_resp = cli.post(
            "/api/engines",
            json={
                "id": "guarded-node",
                "name": "Guarded Node",
                "role": "image",
                "adapter": "draw_things_grpc",
                "endpoint": "127.0.0.1:7859",
                "guard_policy": {
                    "headroom_url": "http://127.0.0.1:7865/status",
                    "min_free_gb": 8.0,
                    "require_ac": True,
                },
            },
        )
        assert create_resp.status_code == 201
        patch_resp = cli.patch(
            "/api/engines/guarded-node",
            json={
                "endpoint": "127.0.0.1:7860",
                "default_model": "nova_anime_xl_f16.ckpt",
                "enabled": False,
                "guard_policy": {"min_free_gb": 12.0},
            },
        )
    assert patch_resp.status_code == 200, patch_resp.text
    eng = patch_resp.json()["engine"]
    assert eng["endpoint"] == "127.0.0.1:7860"
    assert eng["default_model"] == "nova_anime_xl_f16.ckpt"
    assert eng["enabled"] is False
    assert eng["guard_policy"]["min_free_gb"] == 12.0
    assert eng["guard_policy"]["require_ac"] is True
    assert eng["guard_policy"]["headroom_url"] == "http://127.0.0.1:7865/status"


def test_t1_a2_05_delete_custom_engine_persists_to_local_yaml(live_server: PanelPressServer) -> None:
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "temp-ollama",
                "name": "Temp Ollama",
                "role": "writer",
                "adapter": "ollama",
                "endpoint": "http://127.0.0.1:11434",
            },
        )
        del_resp = cli.delete("/api/engines/temp-ollama")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted_id"] == "temp-ollama"
        engines = cli.get("/api/engines").json()["engines"]
    assert all(e["id"] != "temp-ollama" for e in engines)
    local_data = yaml.safe_load(live_server.workspace.local_config_path.read_text(encoding="utf-8"))
    assert all(e["id"] != "temp-ollama" for e in local_data.get("engines", []))


# ---------------------------------------------------------------------------
# A3: Project Store CRUD, Metadata & File Serving (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a3_01_create_project_layout_and_json(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.post("/api/projects", json={"title": "Neon Noir Volume 1"})
    assert resp.status_code == 201
    proj = resp.json()["project"]
    assert proj["slug"] == "neon-noir-volume-1"
    assert proj["schema_version"] == 1
    pdir = shared_server.workspace.projects_dir / proj["slug"]
    assert (pdir / "project.json").is_file()
    for sub in ("panels", "crops", "masks", "cast", "pages", "exports"):
        assert (pdir / sub).is_dir()


def test_t1_a3_02_create_project_with_covers(shared_server: PanelPressServer) -> None:
    slug = _uid("covers")
    with shared_server.make_client() as cli:
        proj = _create_project(cli, slug=slug, include_covers=True, page_count=2)
    assert len(proj["pages"]) == 4
    assert proj["pages"][0]["template_id"] == "front_cover_hero"
    assert proj["pages"][0]["cover_meta"] is not None
    assert proj["pages"][-1]["template_id"] == "back_cover_dossier"
    assert proj["pages"][-1]["cover_meta"] is not None


def test_t1_a3_03_list_projects_sorted_newest_first(live_server: PanelPressServer) -> None:
    with live_server.make_client() as cli:
        _create_project(cli, slug="older-proj", title="Older")
        time.sleep(0.02)
        _create_project(cli, slug="newer-proj", title="Newer", autonomy_level=4, page_count=2)
        resp = cli.get("/api/projects")
    assert resp.status_code == 200
    items = resp.json()["projects"]
    slugs = [p["slug"] for p in items]
    assert slugs.index("newer-proj") < slugs.index("older-proj")
    newer = next(p for p in items if p["slug"] == "newer-proj")
    assert newer["page_count"] == 2
    assert newer["autonomy_level"] == 4


def test_t1_a3_04_patch_project_metadata_and_clear_nullable_writer(shared_server: PanelPressServer) -> None:
    slug = _uid("patchproj")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, default_writer_engine_id="my-writer")
        resp = cli.patch(
            f"/api/projects/{slug}",
            json={
                "title": "Updated Title",
                "synopsis": "A midnight mystery",
                "autonomy_level": 5,
                "default_writer_engine_id": None,
                "cast": {
                    "hero": {
                        "id": "hero",
                        "name": "Akira",
                        "canonical_hair_lock": "(long black hair:1.5)",
                        "negative_hair_bans": ["red hair"],
                    }
                },
            },
        )
    assert resp.status_code == 200, resp.text
    proj = resp.json()["project"]
    assert proj["title"] == "Updated Title"
    assert proj["synopsis"] == "A midnight mystery"
    assert proj["autonomy_level"] == 5
    assert proj["default_writer_engine_id"] is None
    assert "hero" in proj["cast"]


def test_t1_a3_05_serve_project_file_with_no_store(shared_server: PanelPressServer) -> None:
    slug = _uid("files")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        sample_file = shared_server.workspace.projects_dir / slug / "panels" / "sample.txt"
        sample_file.write_text("panel-binary-check", encoding="utf-8")
        resp = cli.get(f"/api/projects/{slug}/files/panels/sample.txt")
    assert resp.status_code == 200
    assert resp.text == "panel-binary-check"
    assert resp.headers.get("cache-control") == "no-store"


# ---------------------------------------------------------------------------
# A4: Page Lifecycle, Reordering & Non-Destructive Template Switching (6 tests)
# ---------------------------------------------------------------------------


def test_t1_a4_01_add_page_with_template_alias_and_insert_at(shared_server: PanelPressServer) -> None:
    slug = _uid("addpage")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        resp = cli.post(
            f"/api/projects/{slug}/pages/1",
            json={"template_id": "dialogue", "scene_header": "DUEL", "insert_at": 2},
        )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["page"]["template_id"] == "dialogue_duel_5panel"
    assert data["page"]["page_number"] == 2
    assert len(data["project"]["pages"]) == 3


def test_t1_a4_02_clone_page_resets_renders_and_locks(shared_server: PanelPressServer) -> None:
    slug = _uid("clonepg")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "chunks": ["hero", "coat", "close", "alley"],
                        "locked": True,
                        "approval_state": "approved",
                        "active_render_id": "r1",
                        "renders": [
                            {
                                "render_id": "r1",
                                "image_path": "panels/r1.png",
                                "width": 512,
                                "height": 512,
                                "seed": 1,
                                "engine_id": "blueprint-local",
                            }
                        ],
                        "balloons": [{"id": "b1", "speaker": "Hero", "text": "Wait!"}],
                        "captions": [{"id": "c1", "text": "Meanwhile..."}],
                    }
                }
            },
        )
        resp = cli.post(f"/api/projects/{slug}/pages/2", json={"clone_from_page": 1})
    assert resp.status_code == 201, resp.text
    cloned = resp.json()["page"]
    s1 = cloned["slots"]["s1"]
    assert s1["chunks"] == ["hero", "coat", "close", "alley"]
    assert len(s1["balloons"]) == 1
    assert len(s1["captions"]) == 1
    assert s1["renders"] == []
    assert s1["active_render_id"] is None
    assert s1["locked"] is False
    assert s1["approval_state"] == "draft"
    assert cloned["composite_path"] is None


def test_t1_a4_03_reorder_pages_via_new_order_and_move_to(shared_server: PanelPressServer) -> None:
    slug = _uid("reorder")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=3)
        cli.patch(f"/api/projects/{slug}/pages/1", json={"scene_header": "FIRST"})
        cli.patch(f"/api/projects/{slug}/pages/2", json={"scene_header": "SECOND"})
        cli.patch(f"/api/projects/{slug}/pages/3", json={"scene_header": "THIRD"})
        r1 = cli.patch(f"/api/projects/{slug}/pages/1", json={"new_order": [3, 1, 2]})
        assert r1.status_code == 200
        headers = [p["scene_header"] for p in r1.json()["project"]["pages"]]
        assert headers == ["THIRD", "FIRST", "SECOND"]
        r2 = cli.patch(f"/api/projects/{slug}/pages/1", json={"move_to": 3})
        assert r2.status_code == 200
        assert r2.json()["page"]["page_number"] == 3
        headers2 = [p["scene_header"] for p in r2.json()["project"]["pages"]]
        assert headers2 == ["FIRST", "SECOND", "THIRD"]


def test_t1_a4_04_non_destructive_template_switch_records_snapshot(shared_server: PanelPressServer) -> None:
    slug = _uid("tplsw")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, initial_template="escalation_hero_insets")
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "chunks": ["lead", "armor", "glare", "bridge"],
                        "locked": True,
                        "approval_state": "approved",
                        "balloons": [{"id": "b1", "speaker": "Lead", "text": "Hold!"}],
                    }
                }
            },
        )
        resp = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={"template_id": "establishing_5panel"},
        )
    assert resp.status_code == 200, resp.text
    page = resp.json()["page"]
    assert page["template_id"] == "establishing_5panel"
    assert page["composite_path"] is None
    assert len(page["snapshots"]) == 1
    assert page["snapshots"][0]["template_id"] == "escalation_hero_insets"
    assert page["slots"]["s1"]["chunks"] == ["lead", "armor", "glare", "bridge"]
    assert page["slots"]["s1"]["locked"] is True
    assert len(page["slots"]["s1"]["balloons"]) == 1
    assert "s5" in page["slots"]


def test_t1_a4_05_delete_page_renumbers_and_preserves_panel_id(shared_server: PanelPressServer) -> None:
    slug = _uid("delpg")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        cli.post(f"/api/projects/{slug}/slots/p2_s1/lock", json={"locked": True})
        resp = cli.delete(f"/api/projects/{slug}/pages/1")
    assert resp.status_code == 200
    proj = resp.json()["project"]
    assert len(proj["pages"]) == 1
    assert proj["pages"][0]["page_number"] == 1
    assert proj["pages"][0]["slots"]["s1"]["panel_id"] == "p2_s1"


def test_t1_a4_06_patch_cover_meta_and_scene_header(shared_server: PanelPressServer) -> None:
    slug = _uid("covmeta")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, include_covers=True, page_count=1)
        resp = cli.patch(
            f"/api/projects/{slug}/pages/3",
            json={
                "scene_header": "DOSSIER BACK",
                "cover_meta": {
                    "cover_title": "PANELPRESS CHRONICLE",
                    "dossier_fields": {"ENGINE": "BLUEPRINT", "FORMAT": "B5"},
                    "barcode_code": "978-1-23456-789-0",
                    "hide_inset": True,
                },
            },
        )
    assert resp.status_code == 200, resp.text
    page = resp.json()["page"]
    assert page["scene_header"] == "DOSSIER BACK"
    assert page["cover_meta"]["hide_inset"] is True
    assert {"label": "ENGINE", "value": "BLUEPRINT"} in page["cover_meta"]["dossier_fields"]


# ---------------------------------------------------------------------------
# A5: Slot Addressing, Panel Lock Stamp & Lettering Coordinates (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a5_01_lock_slot_single_page_without_page_number(shared_server: PanelPressServer) -> None:
    slug = _uid("lock1")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=1)
        resp = cli.post(f"/api/projects/{slug}/slots/s1/lock")
    assert resp.status_code == 200
    data = resp.json()
    assert data["page_number"] == 1
    assert data["slot"]["locked"] is True
    assert data["slot"]["approval_state"] == "approved"


def test_t1_a5_02_lock_slot_multipage_via_unique_panel_id(shared_server: PanelPressServer) -> None:
    slug = _uid("lockpid")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        resp = cli.post(f"/api/projects/{slug}/slots/p2_s1/lock")
    assert resp.status_code == 200
    assert resp.json()["page_number"] == 2
    assert resp.json()["slot"]["locked"] is True


def test_t1_a5_03_lock_slot_multipage_via_page_number_and_unlock(shared_server: PanelPressServer) -> None:
    slug = _uid("lockpgnum")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        r1 = cli.post(f"/api/projects/{slug}/slots/s1/lock?page_number=2", json={"locked": True})
        assert r1.status_code == 200
        assert r1.json()["slot"]["approval_state"] == "approved"
        r2 = cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"page_number": 2, "locked": False})
        assert r2.status_code == 200
        assert r2.json()["slot"]["locked"] is False
        assert r2.json()["slot"]["approval_state"] == "draft"


def test_t1_a5_04_lettering_normalized_coords_persist_across_template_switch(
    shared_server: PanelPressServer,
) -> None:
    slug = _uid("lettercoords")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, initial_template="escalation_hero_insets")
        r1 = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [
                            {
                                "id": "b1",
                                "speaker": "Kuro",
                                "text": "Stay back!",
                                "coords": [0.1, 0.15, 0.45, 0.55],
                                "tail_target": [0.5, 0.7],
                                "lock_coords": True,
                            }
                        ],
                        "captions": [
                            {
                                "id": "c1",
                                "text": "03:14 UTC",
                                "coords": [0.05, 0.05, 0.4, 0.2],
                                "lock_coords": True,
                            }
                        ],
                        "sfx": [
                            {
                                "id": "x1",
                                "text": "KRAK",
                                "coords": [0.8, 0.2],
                                "color": "#E5484D",
                                "outline_color": "#10131a",
                            }
                        ],
                    }
                }
            },
        )
        assert r1.status_code == 200
        r2 = cli.patch(f"/api/projects/{slug}/pages/1", json={"template_id": "turning_point_4panel"})
    assert r2.status_code == 200
    s1 = r2.json()["page"]["slots"]["s1"]
    assert s1["balloons"][0]["coords"] == [0.1, 0.15, 0.45, 0.55]
    assert s1["balloons"][0]["tail_target"] == [0.5, 0.7]
    assert s1["balloons"][0]["lock_coords"] is True
    assert s1["captions"][0]["coords"] == [0.05, 0.05, 0.4, 0.2]
    assert s1["sfx"][0]["coords"] == [0.8, 0.2]


def test_t1_a5_05_environment_panel_type_clears_lora(shared_server: PanelPressServer) -> None:
    slug = _uid("envlora")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "panel_type": "environment",
                        "lora_name": "character_style.safetensors",
                        "lora_strength": 0.9,
                    }
                }
            },
        )
    assert resp.status_code == 200, resp.text
    s1 = resp.json()["page"]["slots"]["s1"]
    assert s1["panel_type"] == "environment"
    assert s1["lora_name"] is None
    assert s1["lora_strength"] == 0.0


# ---------------------------------------------------------------------------
# A6: Koma-Wari B5 Compositor & Continuity / Tankobon PDF Export (6 tests)
# ---------------------------------------------------------------------------


def test_t1_a6_01_composite_b5_dimensions_and_sse(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("compb5")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        comp_holder: list[httpx.Response] = []
        events = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: comp_holder.append(
                cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
            ),
        )
        assert comp_holder[0].status_code == 200, comp_holder[0].text
        assert any(e.event == "page.composited" for e in events)
        comp_event = next(e for e in events if e.event == "page.composited")
        assert comp_event.data["page_number"] == 1
        comp_path = comp_holder[0].json()["composite_path"]
        img_resp = cli.get(f"/api/projects/{slug}/files/{comp_path}")
    assert img_resp.status_code == 200
    verify_b5_composite(img_resp.content)


def test_t1_a6_02_composite_all_10_koma_templates(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("all10")
    with shared_server.make_client() as cli:
        health = cli.get("/api/health").json()
        templates = list(health["koma_templates"].keys())
        assert len(templates) == 10
        _create_project(cli, slug=slug)
        for tpl in templates:
            p_resp = cli.patch(f"/api/projects/{slug}/pages/1", json={"template_id": tpl})
            assert p_resp.status_code == 200, p_resp.text
            c_resp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
            assert c_resp.status_code == 200, f"{tpl}: {c_resp.text}"
            comp_path = c_resp.json()["composite_path"]
            img_resp = cli.get(f"/api/projects/{slug}/files/{comp_path}")
            assert img_resp.status_code == 200
            verify_b5_composite(img_resp.content)


def test_t1_a6_03_composite_balloons_captions_sfx_and_sanitization(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("letter")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [
                            {"id": "b1", "speaker": "Ren", "text": "“Hello” — test ♥"},
                            {"id": "b2", "speaker": "narrator", "text": "Silent rain falls"},
                        ],
                        "captions": [{"id": "c1", "text": "Midnight District"}],
                        "sfx": [{"id": "x1", "text": "BOOM!"}],
                    }
                }
            },
        )
        c_resp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert c_resp.status_code == 200, c_resp.text
        img_resp = cli.get(f"/api/projects/{slug}/files/{c_resp.json()['composite_path']}")
    assert img_resp.status_code == 200
    verify_b5_composite(img_resp.content)


def test_t1_a6_04_export_tankobon_pdf_300dpi(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/pdf")
    slug = _uid("pdfexp")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        resp = cli.post(f"/api/projects/{slug}/export/pdf", json={})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["page_count"] == 2
        pdf_resp = cli.get(f"/api/projects/{slug}/files/{data['pdf_path']}")
    assert pdf_resp.status_code == 200
    verify_tankobon_pdf(pdf_resp.content, expected_pages=2)


def test_t1_a6_05_export_continuity_sheet_positional_stability(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/continuity")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("cont")
    with shared_server.make_client() as cli:
        proj = _create_project(cli, slug=slug, page_count=2, initial_template="escalation_hero_insets")
        total_panels = sum(len(p["slots"]) for p in proj["pages"])
        r_resp = cli.post(f"/api/projects/{slug}/slots/p2_s2/render", json={"engine_id": "blueprint-local"})
        assert r_resp.status_code in (200, 201), r_resp.text
        c_resp = cli.post(f"/api/projects/{slug}/export/continuity", json={})
        assert c_resp.status_code == 200, c_resp.text
        data = c_resp.json()
        png_resp = cli.get(f"/api/projects/{slug}/files/{data['continuity_sheet_path']}")
    assert png_resp.status_code == 200
    verify_continuity_sheet(png_resp.content, total_panels=total_panels)


def test_t1_a6_06_cover_meta_and_hide_inset_respected(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("covhide")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, include_covers=True, page_count=1)
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "cover_meta": {
                    "cover_title": "SOLAR ECLIPSE",
                    "hide_inset": True,
                }
            },
        )
        c_front = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert c_front.status_code == 200
        cli.patch(
            f"/api/projects/{slug}/pages/3",
            json={
                "cover_meta": {
                    "dossier_fields": ["NODE: LOCAL", "DPI: 300"],
                    "barcode_code": "1234567890",
                }
            },
        )
        c_back = cli.post(f"/api/projects/{slug}/pages/3/composite", json={})
        assert c_back.status_code == 200
        front_png = cli.get(f"/api/projects/{slug}/files/{c_front.json()['composite_path']}").content
        back_png = cli.get(f"/api/projects/{slug}/files/{c_back.json()['composite_path']}").content
    verify_b5_composite(front_png)
    verify_b5_composite(back_png)


# ---------------------------------------------------------------------------
# A7: Blueprint Engine Rendering & 512x512 Native Audit Crop (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a7_01_blueprint_render_native_64px_aligned_size(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("bprend")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, initial_template="escalation_hero_insets")
        resp = cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": "blueprint-local"},
        )
        assert resp.status_code in (200, 201), resp.text
        render = resp.json()["render"]
        assert render["width"] % 64 == 0 and render["height"] % 64 == 0
        img_resp = cli.get(f"/api/projects/{slug}/files/{render['image_path']}")
    assert img_resp.status_code == 200
    import io

    im = Image.open(io.BytesIO(img_resp.content))
    assert im.size == (render["width"], render["height"])


def test_t1_a7_02_blueprint_render_auto_512_audit_crop(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("bpcrop")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": "blueprint-local"},
        )
        assert resp.status_code in (200, 201), resp.text
        render = resp.json()["render"]
        crop_bytes = cli.get(f"/api/projects/{slug}/files/{render['crop_512_path']}").content
        full_bytes = cli.get(f"/api/projects/{slug}/files/{render['image_path']}").content
    crop_im = verify_512_audit_crop(crop_bytes, full_bytes, crop_center=(0.5, 0.35))
    # Verify non-blank dark test-card content
    assert crop_im.getextrema() != ((0, 0), (0, 0), (0, 0))


def test_t1_a7_03_repeated_renders_append_non_destructively(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("reprend")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        r1 = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"seed": 11}).json()
        r2 = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"seed": 22}).json()
    slot = r2["slot"]
    assert len(slot["renders"]) == 2
    assert slot["active_render_id"] == r2["render"]["render_id"]
    assert r1["render"]["render_id"] != r2["render"]["render_id"]


def test_t1_a7_04_crop_recenter_shifts_512_slice(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/crop")
    slug = _uid("recenter")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        full_bytes = cli.get(f"/api/projects/{slug}/files/{rend['image_path']}").content
        c1 = cli.post(f"/api/projects/{slug}/slots/s1/crop", json={"crop_center": [0.1, 0.9]})
        assert c1.status_code == 200, c1.text
        b1 = cli.get(f"/api/projects/{slug}/files/{c1.json()['crop_512_path']}").content
        c2 = cli.post(f"/api/projects/{slug}/slots/s1/crop", json={"crop_center": [0.9, 0.1]})
        assert c2.status_code == 200, c2.text
        b2 = cli.get(f"/api/projects/{slug}/files/{c2.json()['crop_512_path']}").content
    verify_512_audit_crop(b1, full_bytes, (0.1, 0.9))
    verify_512_audit_crop(b2, full_bytes, (0.9, 0.1))
    assert b1 != b2


def test_t1_a7_05_render_locked_slot_with_override_locked_true(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("ovlock")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})
        resp = cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": "blueprint-local", "override_locked": True},
        )
    assert resp.status_code in (200, 201), resp.text
    assert resp.json()["slot"]["active_render_id"] is not None


# ---------------------------------------------------------------------------
# A8: Directive 5 Touch Inpaint Pipeline (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a8_01_inpaint_rgba_alpha_mask_precedence_over_black_rgb(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inpalpha")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        mask_b64 = make_rgba_alpha_mask_b64(rend["width"], rend["height"], active_pixels=200)
        inp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": mask_b64, "prompt": "fix hands", "strength": 0.45},
        )
        assert inp.status_code in (200, 201), inp.text
        data = inp.json()
        assert data["render"]["is_inpaint"] is True
        assert len(data["slot"]["renders"]) == 2
        crop_bytes = cli.get(f"/api/projects/{slug}/files/{data['render']['crop_512_path']}").content
        full_bytes = cli.get(f"/api/projects/{slug}/files/{data['render']['image_path']}").content
    verify_512_audit_crop(crop_bytes, full_bytes)


def test_t1_a8_02_inpaint_uniform_alpha_falls_back_to_luminance(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inplum")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        mask_b64 = make_uniform_alpha_luminance_mask_b64(rend["width"], rend["height"], active_pixels=200)
        inp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": mask_b64, "strength": 0.42},
        )
    assert inp.status_code in (200, 201), inp.text
    assert inp.json()["render"]["is_inpaint"] is True


def test_t1_a8_03_inpaint_unmasked_full_img2img_preserves_original_png(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inpunmasked")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        orig_bytes = cli.get(f"/api/projects/{slug}/files/{rend['image_path']}").content
        inp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"prompt": "enhance lighting", "strength": 0.35},
        )
        assert inp.status_code in (200, 201), inp.text
        new_rend = inp.json()["render"]
        assert new_rend["image_path"] != rend["image_path"]
        orig_after = cli.get(f"/api/projects/{slug}/files/{rend['image_path']}").content
    assert orig_bytes == orig_after


def test_t1_a8_04_inpaint_auto_align_resizes_non_64px_mask(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inpalign")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.post(f"/api/projects/{slug}/slots/s1/render", json={})
        # 300x300 non-64px mask with big active block so resizing still keeps >= 100 active px
        mask_b64 = make_rgba_alpha_mask_b64(300, 300, active_pixels=5000)
        inp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": mask_b64, "auto_align": True, "strength": 0.42},
        )
    assert inp.status_code in (200, 201), inp.text


def test_t1_a8_05_inpaint_exact_100_active_pixels_boundary_passes(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inp100")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        mask_b64 = make_rgba_alpha_mask_b64(rend["width"], rend["height"], active_pixels=100)
        inp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": mask_b64, "strength": 0.42},
        )
    assert inp.status_code in (200, 201), inp.text


# ---------------------------------------------------------------------------
# A9: Protected Node Approval Gate & Live Engine Probing (6 tests)
# ---------------------------------------------------------------------------


def _register_protected_node(
    client: httpx.Client,
    engine_id: str,
    grpc_endpoint: str,
    headroom_url: str,
) -> None:
    resp = client.post(
        "/api/engines",
        json={
            "id": engine_id,
            "name": "Protected Node",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": grpc_endpoint,
            "default_model": "nova_anime_xl_f16.ckpt",
            "guard_policy": {
                "headroom_url": headroom_url,
                "min_free_gb": 6.0,
                "safety_margin_gb": 6.0,
                "require_ac": True,
                "require_lid_open": True,
                "reject_large_llm_gb": 4.0,
                "require_human_approval": True,
                "max_lease_minutes": 1440,
            },
        },
    )
    assert resp.status_code == 201, resp.text


def test_t1_a9_01_probe_protected_node_with_headroom_and_grpc(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_m3_ready()
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/probe")
    slug = _uid("pnode-probe")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        events = collect_sse_events(
            live_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/pnode/probe"),
        )
        probe_resp = cli.post("/api/engines/pnode/probe")
    assert probe_resp.status_code == 200
    pr = probe_resp.json()["probe"]
    assert pr["online"] is True
    assert pr["headroom"]["headroom_reachable"] is True
    assert pr["headroom"]["eligible"] is True
    assert pr["headroom"]["power_source"] == "ac"
    assert pr["headroom"]["lid_closed"] is False
    assert pr["headroom"]["memory_available_gb"] > 6.0
    assert any(e.event == "engine.status" for e in events)


def test_t1_a9_02_render_unapproved_protected_node_returns_202_and_sse(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    slug = _uid("pnode-202")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        holder: list[httpx.Response] = []
        events = collect_sse_events(
            live_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: holder.append(
                cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
            ),
        )
    assert holder[0].status_code == 202
    assert any(e.event == "engine.approval_required" for e in events)


def test_t1_a9_03_human_panel_approval_single_use_consumed(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    slug = _uid("pnode-panel")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        _grant_human_approval(cli, "pnode", scope="panel", panel_id="p1_s1", duration_minutes=30.0)
        r1 = cli.post(f"/api/projects/{slug}/slots/p1_s1/render", json={"engine_id": "pnode"})
        assert r1.status_code in (200, 201), r1.text
        r2 = cli.post(f"/api/projects/{slug}/slots/p1_s1/render", json={"engine_id": "pnode"})
        assert r2.status_code == 202


def test_t1_a9_04_human_batch_approval_job_id_scoped(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    slug = _uid("pnode-batch")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        _grant_human_approval(cli, "pnode", scope="batch", job_id="job_1", duration_minutes=120.0)
        ok_resp = cli.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": "pnode", "job_id": "job_1"},
        )
        assert ok_resp.status_code in (200, 201), ok_resp.text
        mismatch = cli.post(
            f"/api/projects/{slug}/slots/s2/render",
            json={"engine_id": "pnode", "job_id": "job_2"},
        )
        assert mismatch.status_code == 202


def test_t1_a9_05_human_window_approval_and_extend(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    slug = _uid("pnode-win")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        g1 = _grant_human_approval(cli, "pnode", scope="window", duration_minutes=60.0)
        rem1 = g1["approval"]["seconds_remaining"]
        g2 = _grant_human_approval(cli, "pnode", scope="window", duration_minutes=60.0, extend=True)
        rem2 = g2["approval"]["seconds_remaining"]
        assert rem2 > rem1
        r1 = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
        r2 = cli.post(f"/api/projects/{slug}/slots/s2/render", json={"engine_id": "pnode"})
        assert r1.status_code in (200, 201)
        assert r2.status_code in (200, 201)


def test_t1_a9_06_delete_approval_revokes_and_aborts_stream_within_50ms(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("DELETE", "/api/engines/{engine_id}/approval")
    import concurrent.futures

    slug = _uid("pnode-abort")
    mock_drawthings_grpc.state.step_delay_sec = 0.5
    mock_drawthings_grpc.state.total_steps = 8
    with live_server.make_client(timeout=15.0) as cli, live_server.make_client(timeout=5.0) as ctrl_cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        _grant_human_approval(cli, "pnode", scope="window", duration_minutes=60.0)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(
                cli.post,
                f"/api/projects/{slug}/slots/s1/render",
                json={"engine_id": "pnode"},
            )
            deadline = time.monotonic() + 3.0
            while mock_drawthings_grpc.state.generate_calls == 0 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert mock_drawthings_grpc.state.generate_calls >= 1
            t_del0 = time.monotonic()
            del_resp = ctrl_cli.delete("/api/engines/pnode/approval")
            t_del_ms = (time.monotonic() - t_del0) * 1000.0
            render_resp = fut.result(timeout=10.0)

    assert del_resp.status_code == 200
    app_data = del_resp.json()["approval"]
    assert app_data["approved"] is False
    assert app_data["cancelled_streams"] >= 1
    assert t_del_ms <= 200.0  # HTTP roundtrip around <=50ms stream abort
    assert render_resp.status_code in (409, 499), f"{render_resp.status_code}: {render_resp.text}"
    abort_deadline = time.monotonic() + 0.5
    while mock_drawthings_grpc.state.aborted_calls == 0 and time.monotonic() < abort_deadline:
        time.sleep(0.01)
    assert mock_drawthings_grpc.state.aborted_calls >= 1


# ---------------------------------------------------------------------------
# A10: SSE Event Stream & Last-Event-ID Replay (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a10_01_sse_stream_headers(shared_server: PanelPressServer) -> None:
    slug = _uid("ssehdr")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        with cli.stream("GET", f"/api/projects/{slug}/stream") as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            assert resp.headers.get("cache-control") == "no-cache"
            assert resp.headers.get("x-accel-buffering") == "no"


def test_t1_a10_02_sse_render_delivers_monotonic_ids(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("sserend")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        events = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=2,
            trigger_fn=lambda: cli.post(f"/api/projects/{slug}/slots/s1/render", json={}),
        )
    names = [e.event for e in events]
    assert "render.signpost" in names or "render.completed" in names
    ids = [e.id for e in events if e.id is not None]
    assert ids == sorted(ids) and len(ids) == len(set(ids))


def test_t1_a10_03_sse_composite_delivers_page_composited(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("ssecomp")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        events = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post(f"/api/projects/{slug}/pages/1/composite", json={}),
        )
    comp = next(e for e in events if e.event == "page.composited")
    assert comp.data["page_number"] == 1
    assert "composite_url" in comp.data


def test_t1_a10_04_sse_reconnect_header_last_event_id_replays_strictly_greater(
    shared_server: PanelPressServer,
) -> None:
    slug = _uid("ssereplay-hdr")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        first_batch = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        last_id = first_batch[-1].id
        assert last_id is not None
        # Trigger 2 more events while disconnected
        cli.post("/api/engines/blueprint-local/probe")
        cli.post("/api/engines/blueprint-local/probe")
        replayed = collect_sse_events(
            shared_server.base_url,
            slug,
            last_event_id=last_id,
            expected_count=2,
        )
    replayed_ids = [e.id for e in replayed]
    assert len(replayed_ids) == 2
    assert all(eid is not None and eid > last_id for eid in replayed_ids)
    assert replayed_ids == sorted(replayed_ids)


def test_t1_a10_05_sse_reconnect_query_last_event_id_replays(shared_server: PanelPressServer) -> None:
    slug = _uid("ssereplay-qry")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        first_batch = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        last_id = first_batch[-1].id
        assert last_id is not None
        cli.post("/api/engines/blueprint-local/probe")
        replayed = collect_sse_events(
            shared_server.base_url,
            slug,
            query_last_event_id=last_id,
            expected_count=1,
        )
    assert replayed[0].id is not None and replayed[0].id > last_id


# ---------------------------------------------------------------------------
# A11: Wave 1 Director Chat & External Adapter Integrations (5 tests)
# ---------------------------------------------------------------------------


def test_t1_a11_01_director_chat_offline_fallback_persists_turns(shared_server: PanelPressServer) -> None:
    slug = _uid("chat-off")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.post(
            f"/api/projects/{slug}/director/chat",
            json={"prompt": "Tighten pacing on page 1", "autonomy_level": 3, "active_page_number": 1},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["mode"] == "offline_fallback"
    assert data["plan_preview"]["requires_approval"] is True
    assert data["project"]["autonomy_level"] == 3
    assert len(data["project"]["chat_history"]) == 2
    assert data["project"]["chat_history"][0]["role"] == "user"
    assert data["project"]["chat_history"][1]["role"] == "assistant"


def test_t1_a11_02_director_chat_routes_to_live_writer_non_mutating(
    live_server: PanelPressServer, mock_writer
) -> None:
    live_server.require_m3_ready()
    slug = _uid("chat-live")
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "mock-oai",
                "name": "Mock OAI",
                "role": "writer",
                "adapter": "openai_compat",
                "endpoint": mock_writer.base_url,
                "default_model": "qwen2.5-14b-instruct",
            },
        )
        proj_before = _create_project(cli, slug=slug, default_writer_engine_id="mock-oai")
        resp = cli.post(
            f"/api/projects/{slug}/director/chat",
            json={
                "messages": [{"role": "user", "content": "Review page 1"}],
                "prompt": "Keep slot 1 dramatic",
            },
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["mode"] != "offline_fallback"
    assert mock_writer.state.reply_text in data["content"]
    # Non-mutating check: pages/slots unchanged
    assert data["project"]["pages"] == proj_before["pages"]


def test_t1_a11_03_lm_studio_never_receives_response_format_and_verifies_loaded(
    live_server: PanelPressServer, mock_writer
) -> None:
    live_server.require_m3_ready()
    slug = _uid("lms-chat")
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "mock-lms",
                "name": "Mock LM Studio",
                "role": "writer",
                "adapter": "lm_studio",
                "endpoint": mock_writer.base_url,
                "default_model": "qwen2.5-14b-instruct",
            },
        )
        probe_resp = cli.post("/api/engines/mock-lms/probe")
        assert probe_resp.status_code == 200
        assert probe_resp.json()["probe"]["online"] is True
        _create_project(cli, slug=slug, default_writer_engine_id="mock-lms")
        chat_resp = cli.post(
            f"/api/projects/{slug}/director/chat",
            json={"prompt": "Check continuity"},
        )
    assert chat_resp.status_code == 200
    chat_reqs = [r for r in mock_writer.state.requests if r["path"] == "/v1/chat/completions"]
    assert len(chat_reqs) >= 1
    for req in chat_reqs:
        assert "response_format" not in (req["json"] or {})
    assert any(r["path"] == "/api/v1/models" for r in mock_writer.state.requests)


def test_t1_a11_04_probe_tiiny_ai_reports_npu_headroom(
    live_server: PanelPressServer, mock_tiiny
) -> None:
    live_server.require_m3_ready()
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "mock-tiiny",
                "name": "Mock Tiiny",
                "role": "both",
                "adapter": "tiiny_ai",
                "endpoint": mock_tiiny.base_url,
                "npu_cap_pct": 88,
            },
        )
        probe_resp = cli.post("/api/engines/mock-tiiny/probe")
    assert probe_resp.status_code == 200
    pr = probe_resp.json()["probe"]
    assert pr["online"] is True
    assert pr["npu_used"] == 28
    assert pr["npu_cap"] == 88
    assert pr["npu_headroom"] == 60
    assert any(r["path"] == "/api/v1/models/running" for r in mock_tiiny.state.requests)


def test_t1_a11_05_probe_draw_things_grpc_returns_inventory_and_samplers(
    live_server: PanelPressServer, mock_drawthings_grpc
) -> None:
    live_server.require_m3_ready()
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "mock-dt",
                "name": "Mock DT",
                "role": "image",
                "adapter": "draw_things_grpc",
                "endpoint": mock_drawthings_grpc.endpoint,
            },
        )
        probe_resp = cli.post("/api/engines/mock-dt/probe")
    assert probe_resp.status_code == 200
    pr = probe_resp.json()["probe"]
    assert pr["online"] is True
    assert "nova_anime_xl_f16.ckpt" in pr["models"]
    assert len(pr["samplers"]) > 0
