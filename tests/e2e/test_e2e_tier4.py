"""Tier 4 Opaque-Box E2E Tests: Real-World End-to-End Workflows (6 workflows)."""

from __future__ import annotations

import concurrent.futures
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
    make_rgba_alpha_mask_b64,
    sha256_file,
    verify_512_audit_crop,
    verify_b5_composite,
    verify_continuity_sheet,
    verify_tankobon_pdf,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier4]


def _uid(prefix: str = "wf") -> str:
    return f"{prefix}-{uuid4().hex[:8]}"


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


def test_wf1_full_zero_gpu_tankobon_book_production(shared_server: PanelPressServer) -> None:
    """WF1: Covers + 2 interior pages, 4-chunk prompts, lettering, Blueprint renders, 512 crops, B5 composite, 300 DPI PDF & Continuity."""
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/crop")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/pdf")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/export/continuity")

    slug = _uid("wf1")
    with shared_server.make_client(timeout=30.0) as cli:
        proj = cli.post(
            "/api/projects",
            json={
                "slug": slug,
                "title": "DARKROOM CHRONICLES",
                "include_covers": True,
                "page_count": 2,
                "initial_template": "turning_point_4panel",
            },
        ).json()["project"]
        assert len(proj["pages"]) == 4

        # Populate prompts & lettering on cover + interior pages
        cli.patch(
            f"/api/projects/{slug}/pages/2",
            json={
                "scene_header": "ACT I - RAIN",
                "slots": {
                    "s1": {
                        "chunks": ["detective", "trench coat", "close_up", "rainy street"],
                        "balloons": [
                            {
                                "id": "b1",
                                "speaker": "Vesper",
                                "text": "We move at midnight.",
                                "coords": [0.1, 0.1, 0.45, 0.45],
                                "lock_coords": True,
                            }
                        ],
                        "captions": [{"id": "c1", "text": "23:55 LOCAL"}],
                        "sfx": [{"id": "x1", "text": "DRIP"}],
                    }
                },
            },
        )

        # Render every slot across all 4 pages while exercising SSE
        total_panels = 0
        for page in proj["pages"]:
            pnum = page["page_number"]
            for sid in page["slots"]:
                total_panels += 1
                evs = collect_sse_events(
                    shared_server.base_url,
                    slug,
                    expected_count=2,
                    trigger_fn=lambda p=pnum, s=sid: cli.post(
                        f"/api/projects/{slug}/slots/{s}/render?page_number={p}",
                        json={"engine_id": "blueprint-local"},
                    ),
                )
                assert any(e.event == "render.completed" for e in evs)

        # Verify every 512x512 audit crop pixel-matches its native render
        fresh = cli.get(f"/api/projects/{slug}").json()["project"]
        for page in fresh["pages"]:
            for slot in page["slots"].values():
                rend = slot["renders"][-1]
                crop_b = cli.get(f"/api/projects/{slug}/files/{rend['crop_512_path']}").content
                full_b = cli.get(f"/api/projects/{slug}/files/{rend['image_path']}").content
                verify_512_audit_crop(crop_b, full_b, tuple(slot["crop_center"]))

        # Recenter crop_center on page 2 s1
        rec = cli.post(
            f"/api/projects/{slug}/slots/s1/crop",
            json={"page_number": 2, "crop_center": [0.2, 0.8]},
        )
        assert rec.status_code == 200

        # Composite all 4 pages
        for pnum in range(1, 5):
            comp = cli.post(f"/api/projects/{slug}/pages/{pnum}/composite", json={})
            assert comp.status_code == 200
            png_b = cli.get(f"/api/projects/{slug}/files/{comp.json()['composite_path']}").content
            verify_b5_composite(png_b)

        # Export 300 DPI Tankobon PDF & Continuity Sheet
        pdf_resp = cli.post(f"/api/projects/{slug}/export/pdf", json={})
        assert pdf_resp.status_code == 200
        pdf_bytes = cli.get(f"/api/projects/{slug}/files/{pdf_resp.json()['pdf_path']}").content
        verify_tankobon_pdf(pdf_bytes, expected_pages=4)

        cont_resp = cli.post(f"/api/projects/{slug}/export/continuity", json={})
        assert cont_resp.status_code == 200
        cont_bytes = cli.get(f"/api/projects/{slug}/files/{cont_resp.json()['continuity_sheet_path']}").content
        verify_continuity_sheet(cont_bytes, total_panels=total_panels)


def test_wf2_protected_node_render_gate_approve_revoke_lifecycle(
    live_server: PanelPressServer, mock_headroom, mock_drawthings_grpc
) -> None:
    """WF2: Protected Node 202 gate -> 403 agent block -> human window grant -> render -> mid-flight DELETE /approval abort."""
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    live_server.require_endpoint("DELETE", "/api/engines/{engine_id}/approval")

    slug = _uid("wf2")
    with live_server.make_client(timeout=15.0) as cli, live_server.make_client(timeout=5.0) as ctrl_cli:
        _register_protected_node(cli, "pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        cli.post("/api/projects", json={"slug": slug, "title": "WF2 Node Gate"})

        pr = cli.post("/api/engines/pnode/probe")
        assert pr.status_code == 200 and pr.json()["probe"]["online"] is True

        # Unapproved render -> 202 + SSE event
        r_holders: list[httpx.Response] = []
        ev_gate = collect_sse_events(
            live_server.base_url,
            slug,
            expected_count=1,
            trigger_fn=lambda: r_holders.append(
                cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
            ),
        )
        assert r_holders[0].status_code == 202
        assert any(e.event == "engine.approval_required" for e in ev_gate)

        # Agent/tool attempts rejected 403
        for bad_src in ("showrunner", "agent", "mcp", "tool"):
            assert (
                cli.post(
                    "/api/engines/pnode/approval",
                    json={"scope": "window", "duration_minutes": 30, "source": bad_src},
                ).status_code
                == 403
            )
        assert (
            cli.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "duration_minutes": 30, "source": "human_ui"},
                headers={"X-Showrunner-Tool": "1"},
            ).status_code
            == 403
        )

        # Grant human window approval -> render succeeds
        assert (
            cli.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "duration_minutes": 60, "source": "human_ui"},
            ).status_code
            == 200
        )
        ok_render = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "pnode"})
        assert ok_render.status_code in (200, 201), ok_render.text

        # Second slow render -> mid-flight DELETE /approval abort
        mock_drawthings_grpc.state.step_delay_sec = 0.5
        mock_drawthings_grpc.state.total_steps = 8
        prev_calls = mock_drawthings_grpc.state.generate_calls
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(
                cli.post,
                f"/api/projects/{slug}/slots/s2/render",
                json={"engine_id": "pnode"},
            )
            deadline = time.monotonic() + 3.0
            while mock_drawthings_grpc.state.generate_calls == prev_calls and time.monotonic() < deadline:
                time.sleep(0.02)
            del_resp = ctrl_cli.delete("/api/engines/pnode/approval")
            abort_res = fut.result(timeout=10.0)

    assert del_resp.status_code == 200
    app_data = del_resp.json()["approval"]
    assert app_data["approved"] is False
    assert app_data["cancelled_streams"] >= 1
    assert abort_res.status_code in (409, 499), f"{abort_res.status_code}: {abort_res.text}"
    abort_deadline = time.monotonic() + 0.5
    while mock_drawthings_grpc.state.aborted_calls == 0 and time.monotonic() < abort_deadline:
        time.sleep(0.01)
    assert mock_drawthings_grpc.state.aborted_calls >= 1


def test_wf3_mobile_touch_inpaint_and_panel_lock_protection(shared_server: PanelPressServer) -> None:
    """WF3: Render -> lock -> blocked render/inpaint -> unlock -> <100px reject -> >=100px RGBA mask inpaint -> crop & composite."""
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/inpaint")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")

    slug = _uid("wf3")
    with shared_server.make_client() as cli:
        cli.post("/api/projects", json={"slug": slug, "title": "WF3 Mobile Inpaint"})
        r1 = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "blueprint-local"})
        assert r1.status_code in (200, 201)
        rend1 = r1.json()["render"]

        # Lock slot -> blocks both render and inpaint
        lk = cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": True})
        assert lk.status_code == 200 and lk.json()["slot"]["approval_state"] == "approved"
        assert cli.post(f"/api/projects/{slug}/slots/s1/render", json={}).status_code in (403, 409)
        valid_mask = make_rgba_alpha_mask_b64(rend1["width"], rend1["height"], active_pixels=240)
        assert (
            cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"mask_b64": valid_mask}).status_code
            in (403, 409)
        )

        # Unlock slot
        cli.post(f"/api/projects/{slug}/slots/s1/lock", json={"locked": False})

        # <100px mask rejected fail-fast
        tiny_mask = make_rgba_alpha_mask_b64(rend1["width"], rend1["height"], active_pixels=99)
        assert (
            cli.post(f"/api/projects/{slug}/slots/s1/inpaint", json={"mask_b64": tiny_mask}).status_code
            in (400, 422)
        )

        # >=100px RGBA alpha mask (black RGB, alpha stroke) succeeds
        inp = cli.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"mask_b64": valid_mask, "prompt": "refine fingers", "strength": 0.42},
        )
        assert inp.status_code in (200, 201), inp.text
        data = inp.json()
        assert data["render"]["is_inpaint"] is True
        assert len(data["slot"]["renders"]) == 2

        crop_b = cli.get(f"/api/projects/{slug}/files/{data['render']['crop_512_path']}").content
        full_b = cli.get(f"/api/projects/{slug}/files/{data['render']['image_path']}").content
        verify_512_audit_crop(crop_b, full_b)

        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp.status_code == 200
        verify_b5_composite(cli.get(f"/api/projects/{slug}/files/{comp.json()['composite_path']}").content)


def test_wf4_non_destructive_koma_wari_refactoring_and_lettering_preservation(
    shared_server: PanelPressServer,
) -> None:
    """WF4: 2-page project -> render -> normalized lettering -> lock p2_s1 -> 2 template switches -> reorder -> delete -> composite."""
    shared_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    shared_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")

    slug = _uid("wf4")
    with shared_server.make_client() as cli:
        cli.post(
            "/api/projects",
            json={"slug": slug, "title": "WF4 Refactor", "page_count": 2, "initial_template": "escalation_hero_insets"},
        )
        cli.post(f"/api/projects/{slug}/slots/p1_s1/render", json={})
        cli.post(f"/api/projects/{slug}/slots/p2_s1/render", json={})
        cli.patch(
            f"/api/projects/{slug}/pages/1",
            json={
                "slots": {
                    "s1": {
                        "balloons": [
                            {
                                "id": "b1",
                                "speaker": "Ren",
                                "text": "Stay sharp.",
                                "coords": [0.1, 0.1, 0.4, 0.45],
                                "tail_target": [0.5, 0.6],
                                "lock_coords": True,
                            }
                        ],
                        "captions": [
                            {
                                "id": "c1",
                                "text": "ROOFTOP",
                                "coords": [0.05, 0.75, 0.45, 0.9],
                                "lock_coords": True,
                            }
                        ],
                    }
                }
            },
        )
        cli.post(f"/api/projects/{slug}/slots/p2_s1/lock", json={"locked": True})

        sw1 = cli.patch(f"/api/projects/{slug}/pages/1", json={"template_id": "establishing_5panel"})
        sw2 = cli.patch(f"/api/projects/{slug}/pages/1", json={"template_id": "turning_point_4panel"})
        assert sw1.status_code == 200 and sw2.status_code == 200
        p1 = sw2.json()["page"]
        assert len(p1["snapshots"]) == 2
        assert p1["slots"]["s1"]["balloons"][0]["coords"] == [0.1, 0.1, 0.4, 0.45]

        reord = cli.patch(f"/api/projects/{slug}/pages/1", json={"new_order": [2, 1]})
        assert reord.status_code == 200
        # Original page 1 is now at index 2; delete page 2 to keep locked p2_s1 on page 1
        deleted = cli.delete(f"/api/projects/{slug}/pages/2")
        assert deleted.status_code == 200
        final_proj = deleted.json()["project"]
        assert len(final_proj["pages"]) == 1
        assert final_proj["pages"][0]["slots"]["s1"]["panel_id"] == "p2_s1"

        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp.status_code == 200
        verify_b5_composite(cli.get(f"/api/projects/{slug}/files/{comp.json()['composite_path']}").content)


def test_wf5_multi_engine_persistence_server_restart_and_sse_reconnect(
    tmp_path, server_factory, mock_writer, mock_tiiny, mock_headroom, mock_drawthings_grpc
) -> None:
    """WF5: Register Writer + Tiiny + Protected Node -> studio.yaml untouched -> render -> restart -> Last-Event-ID replay -> live chat."""
    ws = create_isolated_workspace(tmp_path)
    base_hash = sha256_file(ws.config_path)
    srv1 = server_factory(ws)
    slug = _uid("wf5")

    last_eid: int | None = None
    try:
        srv1.require_m3_ready()
        srv1.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
        srv1.require_endpoint("POST", "/api/engines/{engine_id}/approval")
        with srv1.make_client() as cli:
            cli.post(
                "/api/engines",
                json={
                    "id": "wf5-writer",
                    "name": "WF5 Writer",
                    "role": "writer",
                    "adapter": "openai_compat",
                    "endpoint": mock_writer.base_url,
                    "default_model": "qwen2.5-14b-instruct",
                },
            )
            cli.post(
                "/api/engines",
                json={
                    "id": "wf5-tiiny",
                    "name": "WF5 Tiiny",
                    "role": "both",
                    "adapter": "tiiny_ai",
                    "endpoint": mock_tiiny.base_url,
                    "npu_cap_pct": 88,
                },
            )
            _register_protected_node(cli, "wf5-pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
            assert sha256_file(ws.config_path) == base_hash
            assert ws.local_config_path.is_file()

            cli.post("/api/projects", json={"slug": slug, "title": "WF5 Persist", "default_writer_engine_id": "wf5-writer"})
            evs = collect_sse_events(
                srv1.base_url,
                slug,
                expected_count=2,
                trigger_fn=lambda: cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "blueprint-local"}),
            )
            last_eid = evs[-1].id
    finally:
        srv1.stop()

    srv2 = server_factory(ws)
    try:
        with srv2.make_client() as cli:
            engines = {e["id"] for e in cli.get("/api/engines").json()["engines"]}
            assert {"blueprint-local", "wf5-writer", "wf5-tiiny", "wf5-pnode"}.issubset(engines)
            proj = cli.get(f"/api/projects/{slug}").json()["project"]
            assert proj["pages"][0]["slots"]["s1"]["active_render_id"] is not None

            # Reconnect SSE cleanly with Last-Event-ID on restarted server and observe live event
            reconnected = collect_sse_events(
                srv2.base_url,
                slug,
                last_event_id=last_eid or 0,
                expected_count=1,
                trigger_fn=lambda: cli.post("/api/engines/blueprint-local/probe"),
            )
            assert len(reconnected) >= 1

            chat = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "Continue act 2"})
            assert chat.status_code == 200
            assert chat.json()["mode"] != "offline_fallback"
    finally:
        srv2.stop()


def test_wf6_graceful_degradation_under_external_outages(
    live_server: PanelPressServer, mock_tiiny, mock_writer, mock_headroom, mock_drawthings_grpc
) -> None:
    """WF6: Tiiny 502 + offline Writer + battery/lid-closed Protected Node -> health 200, Blueprint+PDF 100% operational."""
    live_server.require_endpoint("POST", "/api/projects/{slug}/slots/{slot_id}/render")
    live_server.require_endpoint("POST", "/api/projects/{slug}/pages/{n}/composite")
    live_server.require_endpoint("POST", "/api/projects/{slug}/export/pdf")
    live_server.require_endpoint("POST", "/api/engines/{engine_id}/approval")
    live_server.require_m3_ready()

    slug = _uid("wf6")
    with live_server.make_client() as cli:
        cli.post(
            "/api/engines",
            json={
                "id": "outage-tiiny",
                "name": "Outage Tiiny",
                "role": "both",
                "adapter": "tiiny_ai",
                "endpoint": mock_tiiny.base_url,
            },
        )
        cli.post(
            "/api/engines",
            json={
                "id": "outage-writer",
                "name": "Outage Writer",
                "role": "writer",
                "adapter": "openai_compat",
                "endpoint": mock_writer.base_url,
            },
        )
        _register_protected_node(cli, "outage-pnode", mock_drawthings_grpc.endpoint, mock_headroom.status_url)
        cli.post(
            "/api/projects",
            json={"slug": slug, "title": "WF6 Outage Resilience", "default_writer_engine_id": "outage-writer"},
        )

        # Inject outages across all 3 external systems
        mock_tiiny.state.http_status = 502
        mock_writer.stop()
        mock_headroom.state.power_source = "battery"
        mock_headroom.state.lid_closed = True

        health = cli.get("/api/health?probe=true")
        assert health.status_code == 200

        # Tiiny circuit breaker fast-path < 1.5s
        t0 = time.monotonic()
        tp = cli.post("/api/engines/outage-tiiny/probe")
        assert tp.status_code == 200 and tp.json()["probe"]["online"] is False
        assert (time.monotonic() - t0) < 1.5

        # Director chat degrades cleanly to offline_fallback
        chat = cli.post(f"/api/projects/{slug}/director/chat", json={"prompt": "Write beat"})
        assert chat.status_code == 200 and chat.json()["mode"] == "offline_fallback"

        # Protected node fails closed even if human approval is granted
        cli.post(
            "/api/engines/outage-pnode/approval",
            json={"scope": "window", "duration_minutes": 60, "source": "human_ui"},
        )
        pnode_rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "outage-pnode"})
        assert pnode_rend.status_code == 409, f"{pnode_rend.status_code}: {pnode_rend.text}"
        pnode_detail = pnode_rend.json().get("detail", "").lower()
        assert "battery" in pnode_detail or "ac" in pnode_detail or "lid" in pnode_detail

        # Blueprint + composite + 300 DPI PDF stay 100% operational
        bp_rend = cli.post(f"/api/projects/{slug}/slots/s1/render", json={"engine_id": "blueprint-local"})
        assert bp_rend.status_code in (200, 201)
        comp = cli.post(f"/api/projects/{slug}/pages/1/composite", json={})
        assert comp.status_code == 200
        pdf = cli.post(f"/api/projects/{slug}/export/pdf", json={})
        assert pdf.status_code == 200
        verify_tankobon_pdf(cli.get(f"/api/projects/{slug}/files/{pdf.json()['pdf_path']}").content, expected_pages=1)
