"""Tier 2 Opaque-Box E2E Tests: Boundary, Error, and Adversarial Cases across Areas A1-A11 (60 tests)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from uuid import uuid4

import httpx
import pytest

from tests.e2e.conftest import (
    PanelPressServer,
    create_isolated_workspace,
)
from tests.e2e.helpers import (
    collect_sse_events,
    make_nonuniform_png_bytes,
    make_rgba_alpha_mask_b64,
    make_uniform_alpha_luminance_mask_b64,
    sha256_file,
    verify_b5_composite,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier2]


def _uid(prefix: str = "t2") -> str:
    return f"{prefix}-{uuid4().hex[:8]}"


def _create_project(client: httpx.Client, *, slug: str | None = None, **kwargs) -> dict:
    payload = {"slug": slug or _uid("proj"), "title": "Tier 2 Test Comic", **kwargs}
    resp = client.post("/api/projects", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()["project"]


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


# ---------------------------------------------------------------------------
# A1: Server Lifecycle, CLI, Health & Static SPA (5 tests)
# ---------------------------------------------------------------------------


def test_t2_a1_01_unknown_api_route_returns_404_not_spa(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.get("/api/nonexistent")
    assert resp.status_code == 404
    assert resp.headers.get("content-type", "").startswith("application/json")
    assert resp.json()["detail"] == "Not Found"


def test_t2_a1_02_static_path_traversal_never_leaks_repo_files(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        for path in ("/%2e%2e/studio.yaml", "/%2e%2e/pyproject.toml", "/..%2fstudio.yaml"):
            resp = cli.get(path)
            assert resp.status_code in (200, 403, 404)
            assert "blueprint-local" not in resp.text
            assert "[project]" not in resp.text


def test_t2_a1_03_disabled_blueprint_makes_health_dot_offline(server_factory) -> None:
    srv = server_factory(
        local_config_data={
            "engines": [{"id": "blueprint-local", "enabled": False}],
        }
    )
    with srv.make_client() as cli:
        resp = cli.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["dot_status"] == "offline"


def test_t2_a1_04_invalid_studio_yaml_causes_cli_nonzero_exit(tmp_path) -> None:
    bad_cfg = tmp_path / "bad_studio.yaml"
    bad_cfg.write_text(":::\n\t[unclosed_yaml", encoding="utf-8")
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "panelpress",
            "--host",
            "127.0.0.1",
            "--port",
            "8999",
            "--config",
            str(bad_cfg),
            "--local-config",
            str(tmp_path / "local.yaml"),
            "--projects-dir",
            str(tmp_path / "projects"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc.returncode != 0


def test_t2_a1_05_sigterm_clean_shutdown_preserves_disk_state(tmp_path) -> None:
    ws = create_isolated_workspace(tmp_path)
    from tests.e2e.conftest import start_panelpress_server

    srv = start_panelpress_server(ws)
    slug = _uid("sigterm")
    try:
        with srv.make_client() as cli:
            _create_project(cli, slug=slug)
            cli.post(
                "/api/engines",
                json={
                    "id": "persisted-oai",
                    "name": "Persisted OAI",
                    "role": "writer",
                    "adapter": "openai_compat",
                    "endpoint": "http://127.0.0.1:1234",
                },
            )
    finally:
        rc, _out, _err = srv.stop()
    assert rc in (0, -15, 143)
    pjson = json.loads((ws.projects_dir / slug / "project.json").read_text(encoding="utf-8"))
    assert pjson["slug"] == slug
    assert "persisted-oai" in ws.local_config_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# A2: Config Deep-Merge & Engine Registry CRUD (5 tests)
# ---------------------------------------------------------------------------


def test_t2_a2_01_create_duplicate_engine_id_returns_409(live_server: PanelPressServer) -> None:
    payload = {
        "id": "dup-eng",
        "name": "Dup Engine",
        "role": "writer",
        "adapter": "ollama",
        "endpoint": "http://127.0.0.1:11434",
    }
    with live_server.make_client() as cli:
        assert cli.post("/api/engines", json=payload).status_code == 201
        dup = cli.post("/api/engines", json=payload)
    assert dup.status_code == 409


def test_t2_a2_02_blank_name_or_invalid_role_adapter_returns_422(shared_server: PanelPressServer) -> None:
    bad_cases = [
        {"name": "   ", "role": "writer", "adapter": "ollama", "endpoint": "http://127.0.0.1:11434"},
        {"name": "Bad DT", "role": "writer", "adapter": "draw_things_grpc", "endpoint": "127.0.0.1:7859"},
        {"name": "Bad LMS", "role": "image", "adapter": "lm_studio", "endpoint": "http://127.0.0.1:1234"},
    ]
    with shared_server.make_client() as cli:
        for body in bad_cases:
            resp = cli.post("/api/engines", json=body)
            assert resp.status_code == 422, f"{body}: {resp.status_code} {resp.text}"


def test_t2_a2_03_missing_endpoint_or_bad_headroom_url_returns_422(shared_server: PanelPressServer) -> None:
    bad_cases = [
        {"name": "No Endpoint", "role": "writer", "adapter": "ollama", "endpoint": ""},
        {"name": "Missing Endpoint", "role": "image", "adapter": "draw_things_grpc"},
        {
            "name": "Bad Headroom",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "127.0.0.1:7859",
            "guard_policy": {"headroom_url": "ftp://invalid-scheme:7865/status"},
        },
    ]
    with shared_server.make_client() as cli:
        for body in bad_cases:
            resp = cli.post("/api/engines", json=body)
            assert resp.status_code == 422, f"{body}: {resp.status_code} {resp.text}"


def test_t2_a2_04_delete_blueprint_local_returns_409(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.delete("/api/engines/blueprint-local")
    assert resp.status_code == 409


def test_t2_a2_05_unknown_engine_404_and_readonly_local_yaml_409(server_factory) -> None:
    srv = server_factory(local_config_data={"engines": []})
    with srv.make_client() as cli:
        assert cli.patch("/api/engines/does-not-exist", json={"enabled": False}).status_code == 404
        assert cli.delete("/api/engines/does-not-exist").status_code == 404

        os.chmod(srv.workspace.local_config_path, 0o444)
        try:
            ro_resp = cli.post(
                "/api/engines",
                json={
                    "id": "blocked-ro",
                    "name": "Blocked RO",
                    "role": "writer",
                    "adapter": "ollama",
                    "endpoint": "http://127.0.0.1:11434",
                },
            )
            assert ro_resp.status_code == 409
            assert cli.get("/api/health").status_code == 200
        finally:
            os.chmod(srv.workspace.local_config_path, 0o644)


# ---------------------------------------------------------------------------
# A3: Project Store CRUD, Metadata & File Serving (6 tests)
# ---------------------------------------------------------------------------


def test_t2_a3_01_duplicate_project_slug_returns_409(shared_server: PanelPressServer) -> None:
    slug = _uid("dupproj")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        dup = cli.post("/api/projects", json={"slug": slug, "title": "Again"})
    assert dup.status_code == 409


def test_t2_a3_02_illegal_project_slugs_rejected(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        for bad in ("../evil", ".hidden", "bad slug!", "a/b"):
            r_post = cli.post("/api/projects", json={"slug": bad, "title": "Bad"})
            assert r_post.status_code in (400, 422), f"POST {bad}: {r_post.status_code}"
        for url_bad in (".hidden", "bad%20slug!", "..%2Fevil"):
            r_get = cli.get(f"/api/projects/{url_bad}")
            assert r_get.status_code in (400, 404), f"GET {url_bad}: {r_get.status_code}"


def test_t2_a3_03_get_missing_project_returns_404(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.get("/api/projects/definitely-missing-project")
    assert resp.status_code == 404


def test_t2_a3_04_patch_non_nullable_null_or_bad_autonomy_rejected(shared_server: PanelPressServer) -> None:
    slug = _uid("badpatch")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        r1 = cli.patch(f"/api/projects/{slug}", json={"title": None})
        r2 = cli.patch(f"/api/projects/{slug}", json={"autonomy_level": 6})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)


def test_t2_a3_05_files_path_traversal_blocked(shared_server: PanelPressServer) -> None:
    slug = _uid("ftrav")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        for rel in ("..%2Fstudio.yaml", "panels/..%2F..%2Fstudio.yaml", "..%2F..%2Fstudio.yaml"):
            resp = cli.get(f"/api/projects/{slug}/files/{rel}")
            assert resp.status_code in (403, 404), f"{rel}: {resp.status_code}"
            assert "blueprint-local" not in resp.text


def test_t2_a3_06_files_symlink_escape_returns_403(shared_server: PanelPressServer) -> None:
    slug = _uid("fsymlink")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        escape_link = shared_server.workspace.projects_dir / slug / "panels" / "escape.yaml"
        os.symlink(shared_server.workspace.config_path, escape_link)
        resp = cli.get(f"/api/projects/{slug}/files/panels/escape.yaml")
    assert resp.status_code == 403


# ---------------------------------------------------------------------------
# A4: Page Lifecycle, Reordering & Template Switching (6 tests)
# ---------------------------------------------------------------------------


def test_t2_a4_01_delete_last_remaining_page_returns_400(shared_server: PanelPressServer) -> None:
    slug = _uid("lastpg")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=1)
        resp = cli.delete(f"/api/projects/{slug}/pages/1")
    assert resp.status_code == 400


def test_t2_a4_02_delete_out_of_range_pages_return_400(shared_server: PanelPressServer) -> None:
    slug = _uid("oorpg")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        for bad_n in (0, -1, 99):
            resp = cli.delete(f"/api/projects/{slug}/pages/{bad_n}")
            assert resp.status_code == 400, f"page {bad_n}: {resp.status_code}"


def test_t2_a4_03_patch_unknown_or_short_template_rejected(shared_server: PanelPressServer) -> None:
    slug = _uid("badtpl")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        for bad_tpl in ("s", "unknown_xyz"):
            resp = cli.patch(f"/api/projects/{slug}/pages/1", json={"template_id": bad_tpl})
            assert resp.status_code in (400, 422), f"{bad_tpl}: {resp.status_code}"


def test_t2_a4_04_atomic_compound_page_patch_422_leaves_disk_byte_identical(
    shared_server: PanelPressServer,
) -> None:
    slug = _uid("atomic1")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, initial_template="escalation_hero_insets")
        pjson_path = shared_server.workspace.projects_dir / slug / "project.json"
        hash_before = sha256_file(pjson_path)

        r1 = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "template_id": "establishing_5panel",
                "slots": {"s1": {"crop_center": [9.0, 0.5]}},
            },
        )
        r2 = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "template_id": "establishing_5panel",
                "slots": {"s1": {"chunks": ["only_one"]}},
            },
        )
        assert r1.status_code == 422
        assert r2.status_code == 422
        assert sha256_file(pjson_path) == hash_before


def test_t2_a4_05_patch_both_new_order_and_move_to_or_bad_perm_400_atomic(
    shared_server: PanelPressServer,
) -> None:
    slug = _uid("atomic2")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        pjson_path = shared_server.workspace.projects_dir / slug / "project.json"
        hash_before = sha256_file(pjson_path)
        r1 = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={"new_order": [2, 1], "move_to": 2},
        )
        r2 = cli.patch(f"/api/projects/{slug}/pages/1", json={"new_order": [1, 1]})
        assert r1.status_code == 400
        assert r2.status_code == 400
        assert sha256_file(pjson_path) == hash_before


def test_t2_a4_06_clone_from_out_of_range_page_returns_400(shared_server: PanelPressServer) -> None:
    slug = _uid("badclone")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=1)
        resp = cli.post(f"/api/projects/{slug}/pages/2", json={"clone_from_page": 99})
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# A5: Slot Addressing, Panel Lock Stamp & Lettering Coords (5 tests)
# ---------------------------------------------------------------------------


def test_t2_a5_01_multipage_lock_ambiguous_slot_without_page_number_400(
    shared_server: PanelPressServer,
) -> None:
    slug = _uid("ambig")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        resp = cli.post(f"/api/projects/{slug}/slots/s1/lock")
    assert resp.status_code == 400


def test_t2_a5_02_lock_unknown_slot_or_page_returns_404(shared_server: PanelPressServer) -> None:
    slug = _uid("unkslot")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=1)
        r1 = cli.post(f"/api/projects/{slug}/slots/p9_s9/lock")
        r2 = cli.post(f"/api/projects/{slug}/slots/s1/lock?page_number=9")
    assert r1.status_code == 404
    assert r2.status_code == 404


def test_t2_a5_03_invalid_balloon_coords_or_tail_target_returns_422(
    shared_server: PanelPressServer,
) -> None:
    slug = _uid("badcoords")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        for bad_balloon in (
            {"id": "b1", "speaker": "A", "text": "Hi", "coords": [0.6, 0.2, 0.4, 0.5]},
            {"id": "b1", "speaker": "A", "text": "Hi", "coords": [-0.1, 0.2, 0.4, 0.5]},
            {"id": "b1", "speaker": "A", "text": "Hi", "coords": [0.1, 0.2, 1.2, 0.5]},
            {"id": "b1", "speaker": "A", "text": "Hi", "tail_target": [1.5, 0.5]},
        ):
            resp = cli.patch(
                f"/api/projects/{slug}/pages/1",
                json={"slots": {"s1": {"balloons": [bad_balloon]}}},
            )
            assert resp.status_code == 422, f"{bad_balloon}: {resp.status_code} {resp.text}"


def test_t2_a5_04_invalid_sfx_hex_color_returns_422(shared_server: PanelPressServer) -> None:
    slug = _uid("badsfx")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        for bad_color in ("red", "#12"):
            resp = cli.patch(
                f"/api/projects/{slug}/pages/1",
                json={"slots": {"s1": {"sfx": [{"id": "x1", "text": "POW", "color": bad_color}]}}},
            )
            assert resp.status_code == 422


def test_t2_a5_05_invalid_shot_scale_or_chunks_len_returns_422(shared_server: PanelPressServer) -> None:
    slug = _uid("badscale")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        r1 = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={"slots": {"s1": {"shot_scale": "ultra_mega_shot"}}},
        )
        r2 = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={"slots": {"s1": {"chunks": ["a", "b"]}}},
        )
    assert r1.status_code == 422
    assert r2.status_code == 422


# ---------------------------------------------------------------------------
# A6: Koma-Wari B5 Compositor & PDF / Continuity Export (5 tests)
# ---------------------------------------------------------------------------


def test_t2_a6_01_composite_missing_page_returns_404(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("compmiss")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=1)
        resp = cli.post(f"/api/projects/{slug}/pages/99/composite", json={})
    assert resp.status_code == 404


def test_t2_a6_02_composite_empty_slots_succeeds_gracefully(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("compempty")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert resp.status_code == 200
        png_bytes = cli.get(f"/api/projects/{slug}/files/{resp.json()['composite_path']}").content
    verify_b5_composite(png_bytes)


def test_t2_a6_03_composite_long_balloon_text_auto_shrinks(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("complong")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s3": {
                        "balloons": [
                            {
                                "id": "b1",
                                "speaker": "Vesper",
                                "text": " ".join(["LONGDIALOGUE"] * 22),
                            }
                        ]
                    }
                }
            },
        )
        resp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert resp.status_code == 200
        png_bytes = cli.get(f"/api/projects/{slug}/files/{resp.json()['composite_path']}").content
    verify_b5_composite(png_bytes)


def test_t2_a6_04_composite_respects_locked_coords_after_template_switch(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("complockc")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, initial_template="escalation_hero_insets")
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [
                            {
                                "id": "b1",
                                "speaker": "A",
                                "text": "Pinned!",
                                "coords": [0.1, 0.1, 0.35, 0.45],
                                "lock_coords": True,
                            }
                        ]
                    }
                }
            },
        )
        sw = cli.patch(f"/api/projects/{slug}/pages/1", json={"template_id": "establishing_5panel"})
        assert sw.status_code == 200
        assert sw.json()["page"]["slots"]["s1"]["balloons"][0]["coords"] == [0.1, 0.1, 0.35, 0.45]
        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
    assert comp.status_code == 200


def test_t2_a6_05_export_missing_project_returns_404(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/pdf")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/continuity")
    with shared_server.make_client() as cli:
        r_pdf = cli.post("/api/projects/missing-proj-xyz/export/pdf", json={})
        r_cont = cli.post("/api/projects/missing-proj-xyz/export/continuity", json={})
    assert r_pdf.status_code == 404
    assert r_cont.status_code == 404


# ---------------------------------------------------------------------------
# A7: Blueprint Rendering & 512x512 Audit Crop (5 tests)
# ---------------------------------------------------------------------------


def test_t2_a7_01_render_locked_slot_without_override_rejected(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("lockblk")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})
        resp = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "blueprint-local"})
        proj = cli.get(f"/api/projects/{slug}").json()["project"]
    assert resp.status_code in (403, 409)
    assert proj["pages"][0]["slots"]["s1"]["active_render_id"] is None


def test_t2_a7_02_crop_without_active_render_returns_404(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/crop")
    slug = _uid("nocrop")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.post(f"/api/projects/{slug}/slots/s1/crop", json={"crop_center": [0.5, 0.5]})
    assert resp.status_code == 404


def test_t2_a7_03_crop_rejects_source_smaller_than_512(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/crop")
    slug = _uid("smallcrop")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        small_path = shared_server.workspace.projects_dir / slug / "panels" / "small.png"
        small_path.write_bytes(make_nonuniform_png_bytes(448, 512))
        patch_resp = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "active_render_id": "small_r1",
                        "renders": [
                            {
                                "render_id": "small_r1",
                                "image_path": "panels/small.png",
                                "width": 448,
                                "height": 512,
                                "seed": 1,
                                "engine_id": "blueprint-local",
                            }
                        ],
                    }
                }
            },
        )
        assert patch_resp.status_code == 200, patch_resp.text
        crop_resp = cli.post(f"/api/projects/{slug}/slots/s1/crop", json={"crop_center": [0.5, 0.5]})
    assert crop_resp.status_code == 422, f"{crop_resp.status_code}: {crop_resp.text}"
    crops_dir = shared_server.workspace.projects_dir / slug / "crops"
    assert list(crops_dir.glob("small_r1*")) == []


def test_t2_a7_04_crop_out_of_range_center_returns_422(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/crop")
    slug = _uid("oorcrop")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.post(f"/api/projects/{slug}/slots/s1/crop", json={"crop_center": [-0.1, 1.5]})
    assert resp.status_code == 422


def test_t2_a7_05_render_unknown_or_disabled_engine_rejected(live_server: PanelPressServer) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("badeng")
    with live_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.post(
            "/api/engines",
            json={
                "id": "disabled-img",
                "name": "Disabled IMG",
                "role": "image",
                "adapter": "draw_things_grpc",
                "endpoint": "127.0.0.1:7859",
                "enabled": False,
            },
        )
        r1 = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "unknown-eng"})
        r2 = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "disabled-img"})
    assert r1.status_code in (400, 404)
    assert r2.status_code in (400, 409)


# ---------------------------------------------------------------------------
# A8: Directive 5 Touch Inpaint Pipeline (6 tests)
# ---------------------------------------------------------------------------


def test_t2_a8_01_directive5_99_active_pixels_fails_fast_before_queue(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inp99")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        mask_b64 = make_rgba_alpha_mask_b64(rend["width"], rend["height"], active_pixels=99)

        # Record latest SSE event id before calling inpaint
        first_ev = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        last_id = first_ev[-1].id

        inp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": mask_b64, "strength": 0.42},
        )
        assert inp.status_code in (400, 422), inp.text
        proj = cli.get(f"/api/projects/{slug}").json()["project"]
        assert len(proj["pages"][0]["slots"]["s1"]["renders"]) == 1

        # Trigger one probe after failed inpaint and ensure no render.signpost appeared between
        after_ev = collect_sse_events(
            shared_server.base_url,
            slug,
            last_event_id=last_id,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        assert all(e.event != "render.signpost" for e in after_ev)


def test_t2_a8_02_directive5_empty_alpha_or_all_black_luminance_fails_fast(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inpempty")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        m_alpha0 = make_rgba_alpha_mask_b64(rend["width"], rend["height"], active_pixels=0)
        m_black = make_uniform_alpha_luminance_mask_b64(rend["width"], rend["height"], active_pixels=0)
        r1 = cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"mask_b64": m_alpha0})
        r2 = cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"mask_b64": m_black})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)


def test_t2_a8_03_directive5_non_64px_mask_without_auto_align_fails_fast(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inp500")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.post(f"/api/projects/{slug}/slots/s1/render", json={})
        mask_b64 = make_rgba_alpha_mask_b64(500, 500, active_pixels=500)
        resp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": mask_b64, "auto_align": False},
        )
    assert resp.status_code in (400, 422)


def test_t2_a8_04_inpaint_without_active_render_rejected(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inpnorend")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        mask_b64 = make_rgba_alpha_mask_b64(512, 512, active_pixels=200)
        resp = cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"mask_b64": mask_b64})
    assert resp.status_code in (400, 404)


def test_t2_a8_05_inpaint_locked_slot_without_override_rejected(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inplock")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})
        mask_b64 = make_rgba_alpha_mask_b64(rend["width"], rend["height"], active_pixels=200)
        resp = cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"mask_b64": mask_b64})
    assert resp.status_code in (403, 409)


def test_t2_a8_06_inpaint_corrupt_base64_or_invalid_strength_rejected(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("inpbad")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        cli.post(f"/api/projects/{slug}/slots/s1/render", json={})
        r1 = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": "!!!not-valid-base64!!!"},
        )
        r2 = cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"strength": 0.0})
        r3 = cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"strength": 1.5})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)
    assert r3.status_code in (400, 422)


# ---------------------------------------------------------------------------
# A9: Protected Node Approval Gate & Headroom Fail-Closed (7 tests)
# ---------------------------------------------------------------------------


def test_t2_a9_01_approval_403_for_agent_sources_matrix(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        for src in ("showrunner", "agent", "tool", "llm", "mcp", "autonomous", "Showrunner", " MCP "):
            resp = cli.post(
                "/api/engines/pnode/approval",
                json={
                    "action": "grant",
                    "scope": "window",
                    "duration_minutes": 30,
                    "source": src,
                    "human_confirmed": True,
                },
            )
            assert resp.status_code == 403, f"source={src!r}: {resp.status_code} {resp.text}"


def test_t2_a9_02_approval_403_for_from_tool_human_confirmed_and_headers(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        cases = [
            ({"source": "human_ui", "from_tool": True, "human_confirmed": True}, {}),
            ({"source": "human_ui", "from_tool": False, "human_confirmed": False}, {}),
            ({"source": "human_ui", "from_tool": False, "human_confirmed": True}, {"X-Showrunner-Tool": "1"}),
            ({"source": "human_ui", "from_tool": False, "human_confirmed": True}, {"X-Agent-Caller": "agent"}),
        ]
        for body, hdrs in cases:
            resp = cli.post("/api/engines/pnode/approval", json=body, headers=hdrs)
            assert resp.status_code == 403, f"{body} {hdrs}: {resp.status_code} {resp.text}"


def test_t2_a9_03_delete_approval_403_for_agent_and_header(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("DELETE", "/api/engines/{engine_id}/approval")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        r1 = cli.delete("/api/engines/pnode/approval", headers={"X-Showrunner-Tool": "1"})
        r2 = cli.delete("/api/engines/pnode/approval?source=agent")
    assert r1.status_code == 403
    assert r2.status_code == 403


def test_t2_a9_04_window_1440m_cap_and_panel_scope_reset(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        bad = cli.post(
            "/api/engines/pnode/approval",
            json={"action": "grant", "scope": "window", "duration_minutes": 1441, "source": "human_ui"},
        )
        assert bad.status_code == 422

        r1 = cli.post(
            "/api/engines/pnode/approval",
            json={"action": "grant", "scope": "window", "duration_minutes": 800, "source": "human_ui"},
        )
        assert r1.status_code == 200
        r2 = cli.post(
            "/api/engines/pnode/approval",
            json={
                "action": "extend",
                "scope": "window",
                "duration_minutes": 800,
                "extend": True,
                "source": "human_ui",
            },
        )
        assert r2.status_code == 200
        rem = r2.json()["approval"]["seconds_remaining"]
        assert 48000 < rem <= 86400

        r3 = cli.post(
            "/api/engines/pnode/approval",
            json={"action": "grant", "scope": "panel", "panel_id": "p1_s1", "source": "human_ui"},
        )
        assert r3.status_code == 200
        app3 = r3.json()["approval"]
        assert app3["scope"] == "panel"
        assert app3["seconds_remaining"] <= 7200


def test_t2_a9_05_headroom_fail_closed_battery_and_lid_closed(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_m3_ready()
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("hdrm-pwr")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        cli.post(
            "/api/engines/pnode/approval",
            json={"action": "grant", "scope": "window", "duration_minutes": 60, "source": "human_ui"},
        )

        mock_headroom.state.power_source = "battery"
        p_batt = cli.post("/api/engines/pnode/probe").json()["probe"]
        assert p_batt["headroom"]["headroom_reachable"] is True
        assert p_batt["headroom"]["eligible"] is False
        assert any(
            "battery" in r.lower() or "ac power" in r.lower()
            for r in p_batt["headroom"]["reasons"]
        )
        r_batt = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
        assert r_batt.status_code == 409, f"{r_batt.status_code}: {r_batt.text}"
        r_batt_detail = r_batt.json().get("detail", "").lower()
        assert "battery" in r_batt_detail or "ac" in r_batt_detail

        mock_headroom.state.power_source = "ac"
        mock_headroom.state.lid_closed = True
        p_lid = cli.post("/api/engines/pnode/probe").json()["probe"]
        assert p_lid["headroom"]["headroom_reachable"] is True
        assert p_lid["headroom"]["lid_closed"] is True
        assert p_lid["headroom"]["eligible"] is False
        assert any("lid" in r.lower() for r in p_lid["headroom"]["reasons"])


def test_t2_a9_06_headroom_fail_closed_loaded_llm_and_low_memory(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_m3_ready()
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)

        mock_headroom.state.lmstudio_loaded_models = [{"id": "qwen-72b", "size_gb": 42.0}]
        p_llm = cli.post("/api/engines/pnode/probe").json()["probe"]
        assert p_llm["headroom"]["headroom_reachable"] is True
        assert p_llm["headroom"]["eligible"] is False
        assert any(
            "lm studio" in r.lower() or "qwen-72b" in r.lower()
            for r in p_llm["headroom"]["reasons"]
        )

        mock_headroom.state.lmstudio_loaded_models = [{"id": "unknown", "size_gb": None}]
        p_unk = cli.post("/api/engines/pnode/probe").json()["probe"]
        assert p_unk["headroom"]["headroom_reachable"] is True
        assert p_unk["headroom"]["eligible"] is False
        assert any(
            "lm studio" in r.lower() or "unknown" in r.lower()
            for r in p_unk["headroom"]["reasons"]
        )

        mock_headroom.state.lmstudio_loaded_models = []
        mock_headroom.state.memory_available_gb = 3.0
        p_mem = cli.post("/api/engines/pnode/probe").json()["probe"]
        assert p_mem["headroom"]["headroom_reachable"] is True
        assert p_mem["headroom"]["eligible"] is False
        assert any("low memory" in r.lower() for r in p_mem["headroom"]["reasons"])


def test_t2_a9_07_headroom_unreachable_fails_closed_even_when_approved(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_m3_ready()
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("hdrm-down")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        cli.post(
            "/api/engines/pnode/approval",
            json={"action": "grant", "scope": "window", "duration_minutes": 60, "source": "human_ui"},
        )
        mock_headroom.stop()
        pr = cli.post("/api/engines/pnode/probe").json()["probe"]
        assert pr["headroom"]["headroom_reachable"] is False
        assert pr["headroom"]["eligible"] is False
        assert any("unreachable" in r.lower() for r in pr["headroom"]["reasons"])
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
        assert rend.status_code == 409, f"{rend.status_code}: {rend.text}"
        assert "unreachable" in rend.json().get("detail", "").lower()


# ---------------------------------------------------------------------------
# A10: SSE Event Stream & Last-Event-ID Boundary Cases (5 tests)
# ---------------------------------------------------------------------------


def test_t2_a10_01_sse_non_integer_last_event_id_returns_400(shared_server: PanelPressServer) -> None:
    slug = _uid("ssebadid")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.get(f"/api/projects/{slug}/stream", headers={"Last-Event-ID": "not-a-number"})
    assert resp.status_code == 400


def test_t2_a10_02_sse_missing_project_404_and_invalid_slug_400(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        r_miss = cli.get("/api/projects/no-such-project/stream")
        r_bad = cli.get("/api/projects/.invalid/stream")
    assert r_miss.status_code == 404
    assert r_bad.status_code == 400


def test_t2_a10_03_sse_last_event_id_beyond_latest_replays_zero(shared_server: PanelPressServer) -> None:
    slug = _uid("ssebeyond")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        first = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
        high_id = (first[-1].id or 1) + 999
        events = collect_sse_events(
            shared_server.base_url,
            slug,
            last_event_id=high_id,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
    assert len(events) == 1
    assert events[0].event == "engine.status"


def test_t2_a10_04_sse_client_disconnect_does_not_block_subsequent_events(
    shared_server: PanelPressServer,
) -> None:
    slug = _uid("ssedisc")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        with cli.stream("GET", f"/api/projects/{slug}/stream") as s1:
            assert s1.status_code == 200
        # Subsequent probe and new subscriber must work smoothly
        ev = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
        )
    assert len(ev) == 1


def test_t2_a10_05_sse_cross_project_isolation(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug_a = _uid("ssea")
    slug_b = _uid("sseb")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug_a)
        _create_project(cli, slug=slug_b)
        events_b = collect_sse_events(
            shared_server.base_url,
            slug_b,
            expected_count=1,
            trigger_fn=lambda: (
                cli.post(f"/api/projects/{slug_a}/pages/1/composite", json={}),
                cli.post(f"/api/projects/{slug_b}/pages/1/composite", json={}),
            ),
        )
    assert len(events_b) == 1
    assert slug_b in events_b[0].data.get("composite_url", "")


# ---------------------------------------------------------------------------
# A11: Director Chat & External Adapter Boundary Cases (5 tests)
# ---------------------------------------------------------------------------


def test_t2_a11_01_director_chat_empty_prompt_returns_422(shared_server: PanelPressServer) -> None:
    slug = _uid("chatempty")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        resp = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "   ", "messages": []})
    assert resp.status_code == 422


def test_t2_a11_02_director_chat_degrades_on_writer_500_or_connection_refused(
    live_server: PanelPressServer, mock_writer
) -> None:
    live_server.require_m3_ready()
    slug = _uid("chatdeg")
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "flaky-writer",
                "name": "Flaky Writer",
                "role": "writer",
                "adapter": "openai_compat",
                "endpoint": mock_writer.base_url,
            },
        )
        _create_project(cli, slug=slug, default_writer_engine_id="flaky-writer")
        mock_writer.state.http_status = 500
        r500 = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "Check page"})
        assert r500.status_code == 200
        assert r500.json()["mode"] == "offline_fallback"

        mock_writer.stop()
        rconn = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "Check again"})
        assert rconn.status_code == 200
        assert rconn.json()["mode"] == "offline_fallback"


def test_t2_a11_03_director_chat_history_caps_at_60_turns(shared_server: PanelPressServer) -> None:
    slug = _uid("chatcap")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        last_resp = None
        for idx in range(32):
            last_resp = cli.post(
                f"/api/projects/{slug}/director/chat",
                json={"prompt": f"Note {idx}"},
            )
            assert last_resp.status_code == 200
    assert last_resp is not None
    assert len(last_resp.json()["project"]["chat_history"]) == 60


def test_t2_a11_04_tiiny_502_luks_locked_trips_circuit_breaker_under_1_5s(
    live_server: PanelPressServer, mock_tiiny
) -> None:
    live_server.require_m3_ready()
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "tiiny-locked",
                "name": "Tiiny Locked",
                "role": "both",
                "adapter": "tiiny_ai",
                "endpoint": mock_tiiny.base_url,
            },
        )
        mock_tiiny.state.http_status = 502
        p1 = cli.post("/api/engines/tiiny-locked/probe")
        assert p1.status_code == 200
        assert p1.json()["probe"]["online"] is False

        t0 = time.monotonic()
        p2 = cli.post("/api/engines/tiiny-locked/probe")
        elapsed = time.monotonic() - t0
    assert p2.status_code == 200
    assert p2.json()["probe"]["online"] is False
    assert elapsed < 1.5


def test_t2_a11_05_director_chat_missing_project_returns_404(shared_server: PanelPressServer) -> None:
    with shared_server.make_client() as cli:
        resp = cli.post("/api/projects/no-such-project/director/chat", json={"prompt": "Hello"})
    assert resp.status_code == 404
