"""Tier 3 Opaque-Box E2E Tests: Cross-Feature Pairwise Combinations (14 tests)."""

from __future__ import annotations

from uuid import uuid4

import httpx
import pytest

from tests.e2e.conftest import (
    PanelPressServer,
    create_isolated_workspace,
)
from tests.e2e.helpers import (
    collect_sse_events,
    make_rgba_alpha_mask_b64,
    sha256_file,
    verify_512_audit_crop,
    verify_b5_composite,
    verify_continuity_sheet,
    verify_tankobon_pdf,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier3]


def _uid(prefix: str = "t3") -> str:
    return f"{prefix}-{uuid4().hex[:8]}"


def _create_project(client: httpx.Client, *, slug: str | None = None, **kwargs) -> dict:
    payload = {"slug": slug or _uid("proj"), "title": "Tier 3 Pairwise Comic", **kwargs}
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


def test_t3_01_template_switch_lettering_coords_and_compositor(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("t301")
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
                                "speaker": "Kuro",
                                "text": "Move!",
                                "coords": [0.12, 0.14, 0.38, 0.48],
                                "tail_target": [0.45, 0.65],
                                "lock_coords": True,
                            }
                        ],
                        "captions": [
                            {
                                "id": "c1",
                                "text": "SECTOR 4",
                                "coords": [0.05, 0.05, 0.35, 0.18],
                                "lock_coords": True,
                            }
                        ],
                        "sfx": [{"id": "x1", "text": "SNAP", "coords": [0.82, 0.25]}],
                    }
                }
            },
        )
        sw = cli.patch(f"/api/projects/{slug}/pages/1", json={"template_id": "establishing_5panel"})
        assert sw.status_code == 200
        s1 = sw.json()["page"]["slots"]["s1"]
        assert s1["balloons"][0]["coords"] == [0.12, 0.14, 0.38, 0.48]
        assert s1["captions"][0]["coords"] == [0.05, 0.05, 0.35, 0.18]
        assert s1["sfx"][0]["coords"] == [0.82, 0.25]
        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp.status_code == 200
        png = cli.get(f"/api/projects/{slug}/files/{comp.json()['composite_path']}").content
    verify_b5_composite(png)


def test_t3_02_multipage_slot_addressing_lock_and_render(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("t302")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        ambig = cli.post(f"/api/projects/{slug}/slots/s1/render", json={})
        assert ambig.status_code == 400
        ok = cli.post(f"/api/projects/{slug}/slots/p2_s1/render", json={})
        assert ok.status_code in (200, 201)
        lk = cli.post(f"/api/projects/{slug}/slots/p2_s1/lock", json={"locked": True})
        assert lk.status_code == 200
        blk = cli.post(f"/api/projects/{slug}/slots/s1/render?page_number=2", json={})
        assert blk.status_code in (403, 409)


def test_t3_03_blueprint_render_crop_recenter_and_audit_crop(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/crop")
    slug = _uid("t303")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/p1_s1/render", json={}).json()["render"]
        full_bytes = cli.get(f"/api/projects/{slug}/files/{rend['image_path']}").content
        b_def = cli.get(f"/api/projects/{slug}/files/{rend['crop_512_path']}").content
        verify_512_audit_crop(b_def, full_bytes, (0.5, 0.35))

        c1 = cli.post(f"/api/projects/{slug}/slots/p1_s1/crop", json={"crop_center": [0.0, 0.0]})
        assert c1.status_code == 200
        b_tl = cli.get(f"/api/projects/{slug}/files/{c1.json()['crop_512_path']}").content
        verify_512_audit_crop(b_tl, full_bytes, (0.0, 0.0))

        c2 = cli.post(f"/api/projects/{slug}/slots/p1_s1/crop", json={"crop_center": [1.0, 1.0]})
        assert c2.status_code == 200
        b_br = cli.get(f"/api/projects/{slug}/files/{c2.json()['crop_512_path']}").content
        verify_512_audit_crop(b_br, full_bytes, (1.0, 1.0))

    assert len({b_def, b_tl, b_br}) == 3


def test_t3_04_inpaint_directive5_slot_lock_and_override(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    slug = _uid("t304")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).json()["render"]
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})

        m_ok = make_rgba_alpha_mask_b64(rend["width"], rend["height"], 150)
        m_bad = make_rgba_alpha_mask_b64(rend["width"], rend["height"], 50)

        r_locked = cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"mask_b64": m_ok})
        assert r_locked.status_code in (403, 409)

        r_dir5 = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": m_bad, "override_locked": True},
        )
        assert r_dir5.status_code in (400, 422)

        r_ok = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": m_ok, "override_locked": True},
        )
        assert r_ok.status_code in (200, 201)
        assert r_ok.json()["render"]["is_inpaint"] is True


def test_t3_05_protected_node_202_sse_human_grant_and_retry(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    slug = _uid("t305")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)

        holders: list[httpx.Response] = []
        ev_gate = collect_sse_events(
            live_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: holders.append(
                cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
            ),
        )
        assert holders[0].status_code == 202
        assert any(e.event == "engine.approval_required" for e in ev_gate)

        grant = cli.post(
            "/api/engines/pnode/approval",
            json={"action": "grant", "scope": "panel", "panel_id": "p1_s1", "source": "human_ui"},
        )
        assert grant.status_code == 200

        retry_holders: list[httpx.Response] = []
        ev_done = collect_sse_events(
            live_server.base_url,
            slug,
            stop_on_event="render.completed",
            timeout=10.0,
            trigger_fn=lambda: retry_holders.append(
                cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
            ),
        )
        assert retry_holders[0].status_code in (200, 201), retry_holders[0].text
        ev_names = [e.event for e in ev_done]
        assert "render.signpost" in ev_names
        assert "render.preview" in ev_names
        assert ev_names[-1] == "render.completed"


def test_t3_06_protected_node_headroom_flip_with_active_window_lease(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    slug = _uid("t306")
    with live_server.make_client() as cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        _create_project(cli, slug=slug)
        cli.post(
            "/api/engines/pnode/approval",
            json={"action": "grant", "scope": "window", "duration_minutes": 60, "source": "human_ui"},
        )
        mock_headroom.state.power_source = "battery"
        resp = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
    assert resp.status_code == 409, f"{resp.status_code}: {resp.text}"
    detail = resp.json().get("detail", "").lower()
    assert "battery" in detail or "ac" in detail


def test_t3_07_clone_page_render_history_reset_and_continuity_sheet(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/continuity")
    slug = _uid("t307")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=1, initial_template="escalation_hero_insets")
        cli.post(f"/api/projects/{slug}/slots/p1_s1/render", json={})
        cli.post(f"/api/projects/{slug}/slots/p1_s1/lock", json={"locked": True})

        cloned = cli.post(f"/api/projects/{slug}/pages/2", json={"clone_from_page": 1}).json()["page"]
        assert cloned["slots"]["s1"]["locked"] is False
        assert cloned["slots"]["s1"]["renders"] == []

        r2 = cli.post(f"/api/projects/{slug}/slots/s1/render?page_number=2", json={})
        assert r2.status_code in (200, 201)

        cont = cli.post(f"/api/projects/{slug}/export/continuity", json={})
        assert cont.status_code == 200
        png = cli.get(f"/api/projects/{slug}/files/{cont.json()['continuity_sheet_path']}").content
    verify_continuity_sheet(png, total_panels=8)


def test_t3_08_delete_page_panel_id_preservation_and_pdf_export(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/pdf")
    slug = _uid("t308")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, page_count=2)
        cli.post(f"/api/projects/{slug}/slots/p2_s1/render", json={})
        del_resp = cli.delete(f"/api/projects/{slug}/pages/1")
        assert del_resp.status_code == 200
        proj = del_resp.json()["project"]
        assert len(proj["pages"]) == 1
        assert proj["pages"][0]["slots"]["s1"]["panel_id"] == "p2_s1"

        pdf = cli.post(f"/api/projects/{slug}/export/pdf", json={})
        assert pdf.status_code == 200
        pdf_bytes = cli.get(f"/api/projects/{slug}/files/{pdf.json()['pdf_path']}").content
    verify_tankobon_pdf(pdf_bytes, expected_pages=1)


def test_t3_09_config_engine_crud_server_restart_and_project_default_engine(
    tmp_path, server_factory, mock_writer
) -> None:
    ws = create_isolated_workspace(tmp_path)
    srv1 = server_factory(ws)
    slug = _uid("t309")
    try:
        srv1.require_m3_ready()
        with srv1.make_client() as cli:
            cli.post(
                "/api/engines",
                json={
                    "id": "restart-writer",
                    "name": "Restart Writer",
                    "role": "writer",
                    "adapter": "openai_compat",
                    "endpoint": mock_writer.base_url,
                    "default_model": "qwen2.5-14b-instruct",
                },
            )
            _create_project(cli, slug=slug, default_writer_engine_id="restart-writer")
    finally:
        srv1.stop()

    srv2 = server_factory(ws)
    try:
        with srv2.make_client() as cli:
            engines = cli.get("/api/engines").json()["engines"]
            assert any(e["id"] == "restart-writer" for e in engines)
            proj = cli.get(f"/api/projects/{slug}").json()["project"]
            assert proj["default_writer_engine_id"] == "restart-writer"
            chat = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "Still online?"})
            assert chat.status_code == 200
            assert chat.json()["mode"] != "offline_fallback"
    finally:
        srv2.stop()


def test_t3_10_sse_last_event_id_replay_mixed_render_and_composite(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("t310")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        rend_events = collect_sse_events(
            shared_server.base_url,
            slug,
            expected_count=2,
            trigger_fn=lambda: cli.post(f"/api/projects/{slug}/slots/s1/render", json={}),
        )
        last_id = rend_events[-1].id
        assert last_id is not None

        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp.status_code == 200

        replayed = collect_sse_events(
            shared_server.base_url,
            slug,
            last_event_id=last_id,
            expected_count=1,
        )
    assert any(e.event == "page.composited" for e in replayed)


def test_t3_11_cover_templates_hide_inset_and_pdf_export(shared_server: PanelPressServer) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/pdf")
    slug = _uid("t311")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, include_covers=True, page_count=1)
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={"cover_meta": {"cover_title": "FRONT HERO", "hide_inset": True}},
        )
        cli.patch(
            f"/api/projects/{slug}/pages/3",
            json={"cover_meta": {"dossier_fields": {"FORMAT": "B5", "STATUS": "FINAL"}}},
        )
        cli.post(f"/api/projects/{slug}/slots/p1_s1/render", json={})
        cli.post(f"/api/projects/{slug}/slots/p2_s1/render", json={})
        cli.post(f"/api/projects/{slug}/slots/p3_s1/render", json={})
        pdf = cli.post(f"/api/projects/{slug}/export/pdf", json={})
        assert pdf.status_code == 200
        pdf_bytes = cli.get(f"/api/projects/{slug}/files/{pdf.json()['pdf_path']}").content
    verify_tankobon_pdf(pdf_bytes, expected_pages=3)


def test_t3_12_environment_panel_type_lora_sanitization_and_render(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    slug = _uid("t312")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug)
        patch = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "panel_type": "environment",
                        "lora_name": "char.safetensors",
                        "lora_strength": 0.8,
                    }
                }
            },
        )
        assert patch.status_code == 200
        assert patch.json()["page"]["slots"]["s1"]["lora_name"] is None
        rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={})
    assert rend.status_code in (200, 201)


def test_t3_13_multi_writer_engine_selection_and_director_chat_override(
    live_server: PanelPressServer, mock_writer
) -> None:
    live_server.require_m3_ready()
    from tests.e2e.mocks import MockWriterServer

    second_writer = MockWriterServer().start()
    second_writer.state.reply_text = "Secondary OpenAI-Compat Writer reply."
    slug = _uid("t313")
    try:
        with live_server.make_client() as cli:
            cli.post(
                "/api/engines",
                json={
                    "id": "writer-ollama",
                    "name": "Writer Ollama",
                    "role": "writer",
                    "adapter": "ollama",
                    "endpoint": mock_writer.base_url,
                    "default_model": "qwen2.5-14b-instruct",
                },
            )
            cli.post(
                "/api/engines",
                json={
                    "id": "writer-oai",
                    "name": "Writer OAI",
                    "role": "writer",
                    "adapter": "openai_compat",
                    "endpoint": second_writer.base_url,
                    "default_model": "qwen2.5-14b-instruct",
                },
            )
            _create_project(cli, slug=slug, default_writer_engine_id="writer-ollama")

            r1 = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "Use default"})
            assert r1.status_code == 200
            assert mock_writer.state.reply_text in r1.json()["content"]

            r2 = cli.post(
                f"/api/projects/{slug}/director/chat",
                json={"prompt": "Use override", "engine_id": "writer-oai"},
            )
            assert r2.status_code == 200
            assert "Secondary OpenAI-Compat Writer reply." in r2.json()["content"]
    finally:
        second_writer.stop()


def test_t3_14_invalid_compound_page_patch_disk_integrity_and_subsequent_composite(
    shared_server: PanelPressServer,
) -> None:
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    slug = _uid("t314")
    with shared_server.make_client() as cli:
        _create_project(cli, slug=slug, initial_template="escalation_hero_insets")
        pjson_path = shared_server.workspace.projects_dir / slug / "project.json"
        before = sha256_file(pjson_path)

        bad = cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "template_id": "establishing_5panel",
                "slots": {"s1": {"crop_center": [5.0, 0.5]}},
            },
        )
        assert bad.status_code == 422
        assert sha256_file(pjson_path) == before

        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp.status_code == 200
        assert comp.json()["page"]["template_id"] == "escalation_hero_insets"
