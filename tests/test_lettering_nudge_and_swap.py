"""Lettering coords auto-pin, nudge_lettering, and swap_slots (REST + MCP)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
from panelpress.mcp_server import MCP_TOOLS
from panelpress.models import Balloon, Caption, PanelRender, SfxItem, Slot

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"
SLUG = "lettering-lab"

# establishing_5panel: s1 bbox 728x828 (aspect 0.879), s2 bbox 468x388 (aspect 1.206)
S1_SIZE = (728, 828)


def _make_client(tmp_path: Path) -> TestClient:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def _png(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "PNG")


@pytest.fixture()
def lab(tmp_path: Path) -> TestClient:
    """Project with page 1 on establishing_5panel; s1/s2 have distinct renders & content."""
    client = _make_client(tmp_path)
    r = client.post("/api/projects", json={"slug": SLUG, "title": "LAB", "page_count": 2})
    assert r.status_code in (200, 201), r.text
    r = client.patch(f"/api/projects/{SLUG}/pages/1", json={"template_id": "establishing_5panel"})
    assert r.status_code == 200, r.text

    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    with store.get_lock(SLUG):
        proj = store.get_project(SLUG)
        page = proj.pages[0]
        specs = {"s1": ((768, 896), (200, 60, 60)), "s2": ((896, 768), (60, 60, 200))}
        for sid, (size, color) in specs.items():
            slot = page.slots[sid]
            rel = f"panels/{slot.panel_id}_take.png"
            _png(pdir / rel, size, color)
            slot.renders = [
                PanelRender(
                    render_id=f"rnd_{sid}",
                    image_path=rel,
                    width=size[0],
                    height=size[1],
                    seed=1,
                    engine_id="blueprint-local",
                )
            ]
            slot.active_render_id = f"rnd_{sid}"
            slot.chunks = [f"{sid} subject", "", "", ""]
        page.slots["s1"].balloons = [Balloon(id="bal_s1_a", speaker="Ana", text="Hello there")]
        page.slots["s1"].captions = [Caption(id="cap_s1_a", text="Meanwhile")]
        page.slots["s1"].sfx = [SfxItem(id="sfx_s1_a", text="BOOM")]
        page.slots["s2"].balloons = [Balloon(id="bal_s2_a", speaker="Bo", text="General Kenobi")]
        store.save_project(proj)
    return client


def _slot(client: TestClient, sid: str = "s1", page: int = 1) -> dict[str, Any]:
    proj = client.get(f"/api/projects/{SLUG}").json()["project"]
    return proj["pages"][page - 1]["slots"][sid]


def _composite(client: TestClient, page: int = 1) -> dict[str, Any]:
    r = client.post(f"/api/projects/{SLUG}/pages/{page}/composite", json={})
    assert r.status_code == 200, r.text
    return r.json()


def _panel_entry(comp: dict[str, Any], sid: str) -> dict[str, Any]:
    return next(p for p in comp["panel_lettering"] if p["slot_id"] == sid)


def _nudge(client: TestClient, sid: str = "s1", page: int = 1, **body: Any):
    return client.post(
        f"/api/projects/{SLUG}/pages/{page}/slots/{sid}/lettering/nudge", json=body
    )


def _swap(client: TestClient, a: str = "s1", b: str = "s2", page: int = 1, **extra: Any):
    return client.post(
        f"/api/projects/{SLUG}/pages/{page}/slots/swap",
        json={"slot_a": a, "slot_b": b, **extra},
    )


# ---------------------------------------------------------------------------
# A1: coords auto-pin
# ---------------------------------------------------------------------------


def test_balloon_and_caption_auto_pin_when_coords_supplied() -> None:
    rect = (0.1, 0.1, 0.5, 0.3)
    assert Balloon(text="x", coords=rect).lock_coords is True
    assert Caption(text="x", coords=rect).lock_coords is True
    assert Balloon.model_validate({"text": "x", "coords": list(rect)}).lock_coords is True
    # no coords -> stays unpinned
    assert Balloon(text="x").lock_coords is False
    assert Caption(text="x").lock_coords is False


def test_explicit_lock_coords_false_is_respected_and_stored_json_roundtrips() -> None:
    rect = (0.1, 0.1, 0.5, 0.3)
    b = Balloon(text="x", coords=rect, lock_coords=False)
    assert b.lock_coords is False
    c = Caption(text="x", coords=rect, lock_coords=False)
    assert c.lock_coords is False
    assert Balloon(text="x", coords=rect, lock_coords=True).lock_coords is True

    # Persisted JSON always carries lock_coords: round trip must not change it.
    for original in (b, Balloon(text="x", coords=rect), Balloon(text="x"), c, Caption(text="y", coords=rect)):
        dumped = json.loads(original.model_dump_json())
        again = type(original).model_validate(dumped)
        assert again.model_dump() == original.model_dump()
    slot = Slot(slot_id="s1", balloons=[b], captions=[c])
    again_slot = Slot.model_validate(json.loads(slot.model_dump_json()))
    assert again_slot.model_dump() == slot.model_dump()
    assert again_slot.balloons[0].lock_coords is False


def test_update_page_slots_coords_without_lock_flag_pins_and_composite_honors_them(
    lab: TestClient,
) -> None:
    coords = [0.5, 0.1, 0.9, 0.3]
    r = lab.patch(
        f"/api/projects/{SLUG}/pages/1",
        json={
            "slots": {
                "s1": {
                    "balloons": [
                        {"id": "pinned", "speaker": "Ana", "text": "Right here", "coords": coords},
                        {
                            "id": "unpinned",
                            "speaker": "Ana",
                            "text": "Explicitly free",
                            "coords": [0.05, 0.6, 0.45, 0.8],
                            "lock_coords": False,
                        },
                    ]
                }
            }
        },
    )
    assert r.status_code == 200, r.text
    stored = _slot(lab)["balloons"]
    assert stored[0]["lock_coords"] is True
    assert stored[1]["lock_coords"] is False

    comp = _composite(lab)
    entry = _panel_entry(comp, "s1")
    pw, ph = entry["panel_size_px"]
    assert [pw, ph] == list(S1_SIZE)
    by_id = {b["id"]: b for b in entry["resolved_balloons"]}
    pinned = by_id["pinned"]
    assert pinned["resolved_position"] == "coords"
    x0, y0, x1, y1 = pinned["local_bbox"]
    assert x0 / pw == pytest.approx(coords[0], abs=0.01)
    assert y0 / ph == pytest.approx(coords[1], abs=0.01)
    assert x1 / pw == pytest.approx(coords[2], abs=0.01)
    assert y1 / ph == pytest.approx(coords[3], abs=0.01)
    assert by_id["unpinned"]["resolved_position"] != "coords"


def test_sfx_coords_are_honored_directly(lab: TestClient) -> None:
    pt = [0.7, 0.8]
    r = lab.patch(
        f"/api/projects/{SLUG}/pages/1",
        json={"slots": {"s1": {"balloons": [], "captions": [], "sfx": [{"id": "s", "text": "CRASH", "coords": pt}]}}},
    )
    assert r.status_code == 200, r.text
    entry = _panel_entry(_composite(lab), "s1")
    sfx = entry["resolved_sfx"][0]
    assert sfx["id"] == "s"
    assert sfx["resolved_position"] == "coords"
    ox, oy = entry["panel_origin_px"]
    pw, ph = entry["panel_size_px"]
    cx = (sfx["canvas_bbox"][0] + sfx["canvas_bbox"][2]) / 2
    cy = (sfx["canvas_bbox"][1] + sfx["canvas_bbox"][3]) / 2
    assert (cx - ox) / pw == pytest.approx(pt[0], abs=0.02)
    assert (cy - oy) / ph == pytest.approx(pt[1], abs=0.02)


# ---------------------------------------------------------------------------
# A2: nudge_lettering
# ---------------------------------------------------------------------------


def test_nudge_without_composite_or_coords_reports_clear_error(lab: TestClient) -> None:
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.05)
    assert r.status_code == 409
    assert "composite_page" in r.json()["detail"] and "coords" in r.json()["detail"]
    assert _slot(lab)["balloons"][0]["coords"] is None


def test_nudge_with_existing_coords_is_relative_and_clamped(lab: TestClient) -> None:
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", coords=[0.1, 0.1, 0.5, 0.3])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["item"]["coords"] == [0.1, 0.1, 0.5, 0.3]
    assert body["item"]["lock_coords"] is True
    assert "composite_page" in body["hint"]

    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.05, dy=0.1)
    assert r.status_code == 200, r.text
    assert r.json()["base_source"] == "stored_coords"
    assert r.json()["previous_coords"] == [0.1, 0.1, 0.5, 0.3]
    assert r.json()["item"]["coords"] == pytest.approx([0.15, 0.2, 0.55, 0.4])
    assert _slot(lab)["balloons"][0]["coords"] == pytest.approx([0.15, 0.2, 0.55, 0.4])

    # clamp to [0,1] keeping size (0.4 wide)
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.9)
    assert r.json()["item"]["coords"][0] == pytest.approx(0.6)
    assert r.json()["item"]["coords"][2] == pytest.approx(1.0)
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=-1.0, dy=-1.0)
    c = r.json()["item"]["coords"]
    assert c[0] == pytest.approx(0.0) and c[1] == pytest.approx(0.0)
    assert c[2] - c[0] == pytest.approx(0.4) and c[3] - c[1] == pytest.approx(0.2)


def test_nudge_uses_last_composite_resolved_box_when_unpinned(lab: TestClient) -> None:
    comp = _composite(lab)
    entry = _panel_entry(comp, "s1")
    pw, ph = entry["panel_size_px"]
    resolved = next(b for b in entry["resolved_balloons"] if b["id"] == "bal_s1_a")
    assert resolved["kind"] == "balloon"
    bx0, by0, bx1, by1 = resolved["local_bbox"]

    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.02, dy=0.03)
    assert r.status_code == 200, r.text
    assert r.json()["base_source"] == "last_composite"
    got = r.json()["item"]["coords"]
    w, h = (bx1 - bx0) / pw, (by1 - by0) / ph
    assert got[0] == pytest.approx(min(bx0 / pw + 0.02, 1 - w), abs=1e-3)
    assert got[1] == pytest.approx(min(by0 / ph + 0.03, 1 - h), abs=1e-3)
    assert got[2] - got[0] == pytest.approx(w, abs=2e-3)
    assert got[3] - got[1] == pytest.approx(h, abs=2e-3)
    assert r.json()["item"]["lock_coords"] is True

    # Caption resolves from the same metadata (different kind, selected by index).
    r = _nudge(lab, kind="caption", index=0, dy=0.01)
    assert r.status_code == 200, r.text
    assert r.json()["item"]["id"] == "cap_s1_a"
    assert r.json()["base_source"] == "last_composite"

    # Re-composite honors the nudge.
    comp2 = _composite(lab)
    moved = next(b for b in _panel_entry(comp2, "s1")["resolved_balloons"] if b["id"] == "bal_s1_a")
    assert moved["resolved_position"] == "coords"
    assert moved["local_bbox"][0] / pw == pytest.approx(got[0], abs=0.01)


def test_nudge_sfx_point_relative_and_absolute(lab: TestClient) -> None:
    r = _nudge(lab, kind="sfx", item_id="sfx_s1_a", dx=0.1)
    assert r.status_code == 409  # unpinned and never composited

    _composite(lab)
    r = _nudge(lab, kind="sfx", item_id="sfx_s1_a", dx=0.05, dy=-0.05)
    assert r.status_code == 200, r.text
    assert r.json()["base_source"] == "last_composite"
    cx, cy = r.json()["item"]["coords"]
    assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0

    r2 = _nudge(lab, kind="sfx", item_id="sfx_s1_a", dx=0.1, dy=0.1)
    assert r2.json()["base_source"] == "stored_coords"
    assert r2.json()["item"]["coords"] == pytest.approx([min(cx + 0.1, 1.0), min(cy + 0.1, 1.0)], abs=1e-3)

    r3 = _nudge(lab, kind="sfx", item_id="sfx_s1_a", coords=[0.25, 0.75])
    assert r3.json()["item"]["coords"] == [0.25, 0.75]
    assert _nudge(lab, kind="sfx", item_id="sfx_s1_a", coords=[0.1, 0.1, 0.4, 0.4]).status_code == 422


def test_nudge_unpin_and_tail_target(lab: TestClient) -> None:
    assert _nudge(lab, kind="balloon", item_id="bal_s1_a", coords=[0.2, 0.2, 0.6, 0.4]).status_code == 200
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", unpin=True)
    assert r.status_code == 200, r.text
    assert r.json()["item"]["coords"] is None
    assert r.json()["item"]["lock_coords"] is False
    assert _slot(lab)["balloons"][0]["coords"] is None

    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", tail_target=[0.3, 0.7])
    assert r.status_code == 200, r.text
    assert r.json()["item"]["tail_target"] == [0.3, 0.7]
    assert _slot(lab)["balloons"][0]["tail_target"] == [0.3, 0.7]
    assert _slot(lab)["balloons"][0]["coords"] is None  # tail-only edit does not pin

    # tail_target together with a move
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", coords=[0.2, 0.2, 0.6, 0.4], tail_target=[0.5, 0.9])
    assert r.json()["item"]["tail_target"] == [0.5, 0.9]

    assert _nudge(lab, kind="caption", item_id="cap_s1_a", tail_target=[0.3, 0.7]).status_code == 422


def test_nudge_validation_errors(lab: TestClient) -> None:
    assert _nudge(lab, kind="balloon", item_id="nope", dx=0.1).status_code == 404
    assert _nudge(lab, kind="balloon", index=7, dx=0.1).status_code == 404
    assert _nudge(lab, kind="balloon", dx=0.1).status_code == 422  # no selector
    assert _nudge(lab, kind="balloon", item_id="bal_s1_a").status_code == 422  # nothing to do
    assert _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.1, coords=[0.1, 0.1, 0.5, 0.3]).status_code == 422
    assert _nudge(lab, kind="balloon", item_id="bal_s1_a", unpin=True, dx=0.1).status_code == 422
    assert _nudge(lab, kind="balloon", item_id="bal_s1_a", coords=[0.5, 0.5, 0.2, 0.2]).status_code == 422
    assert _nudge(lab, kind="bogus", item_id="bal_s1_a", dx=0.1).status_code == 422
    assert _nudge(lab, sid="s9", kind="balloon", item_id="x", dx=0.1).status_code == 404


def test_nudge_allowed_on_locked_slot_and_by_panel_id(lab: TestClient) -> None:
    assert lab.post(f"/api/projects/{SLUG}/slots/s1/lock?page_number=1", json={"locked": True}).status_code == 200
    assert _slot(lab)["locked"] is True
    r = _nudge(lab, sid="p1_s1", kind="balloon", index=0, coords=[0.3, 0.3, 0.7, 0.5])
    assert r.status_code == 200, r.text
    assert r.json()["slot_id"] == "s1" and r.json()["panel_id"] == "p1_s1"


# ---------------------------------------------------------------------------
# A3: swap_slots
# ---------------------------------------------------------------------------


def test_swap_slots_swaps_content_but_not_identity(lab: TestClient) -> None:
    before_s1, before_s2 = _slot(lab, "s1"), _slot(lab, "s2")
    comp = _composite(lab)
    assert comp["page"]["composite_path"]
    snaps_before = len(comp["page"]["snapshots"])

    r = _swap(lab)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["swapped"] == ["s1", "s2"]
    assert body["composite_stale"] is True
    assert "composite_page" in body["hint"]

    after_s1, after_s2 = _slot(lab, "s1"), _slot(lab, "s2")
    assert (after_s1["slot_id"], after_s1["panel_id"]) == ("s1", "p1_s1")
    assert (after_s2["slot_id"], after_s2["panel_id"]) == ("s2", "p1_s2")
    assert after_s1["renders"] == before_s2["renders"]
    assert after_s1["active_render_id"] == "rnd_s2"
    assert after_s2["active_render_id"] == "rnd_s1"
    assert after_s1["balloons"] == before_s2["balloons"]
    assert after_s2["balloons"] == before_s1["balloons"]
    assert after_s2["captions"] == before_s1["captions"] and after_s1["captions"] == []
    assert after_s2["sfx"] == before_s1["sfx"]
    assert after_s1["chunks"] == before_s2["chunks"]
    assert body["slots"]["s1"]["active_render_id"] == "rnd_s2"

    # image files stay put and remain valid project-relative paths
    pdir = lab.app.state.project_store.project_dir(SLUG)
    for slot in (after_s1, after_s2):
        assert (pdir / slot["renders"][0]["image_path"]).is_file()

    # stale composite/critic handling + snapshot for undo
    page = lab.get(f"/api/projects/{SLUG}").json()["project"]["pages"][0]
    assert page["composite_path"] is None
    assert page["critic_report"] is None
    assert len(page["snapshots"]) == snaps_before + 1
    assert body["snapshot_id"] == page["snapshots"][-1]["snapshot_id"]
    assert page["snapshots"][-1]["slots"]["s1"]["active_render_id"] == "rnd_s1"

    # swapping back restores the original content
    assert _swap(lab, "p1_s2", "p1_s1").status_code == 200
    restored = _slot(lab, "s1")
    assert restored["renders"] == before_s1["renders"] and restored["balloons"] == before_s1["balloons"]

    # panel_id invariants still validate on reload
    assert lab.get(f"/api/projects/{SLUG}").status_code == 200


def test_swap_clears_cached_composite_meta(lab: TestClient) -> None:
    _composite(lab)
    assert (SLUG, 1) in lab.app.state.page_composite_meta
    assert _swap(lab).status_code == 200
    assert (SLUG, 1) not in lab.app.state.page_composite_meta
    # relative nudge of an unpinned item now needs a fresh composite
    assert _nudge(lab, sid="s1", kind="balloon", index=0, dx=0.05).status_code == 409


def test_swap_refuses_locked_unless_allowed(lab: TestClient) -> None:
    assert lab.post(f"/api/projects/{SLUG}/slots/s2/lock?page_number=1", json={"locked": True}).status_code == 200
    r = _swap(lab)
    assert r.status_code == 409
    assert "allow_locked" in r.json()["detail"] and "s2" in r.json()["detail"]
    assert _slot(lab, "s1")["active_render_id"] == "rnd_s1"  # untouched

    r = _swap(lab, allow_locked=True)
    assert r.status_code == 200, r.text
    assert _slot(lab, "s1")["locked"] is True  # lock state travels with content
    assert _slot(lab, "s1")["active_render_id"] == "rnd_s2"
    assert _slot(lab, "s2")["locked"] is False


def test_swap_rejects_same_and_unknown_slots(lab: TestClient) -> None:
    assert _swap(lab, "s1", "s1").status_code == 400
    assert _swap(lab, "s1", "p1_s1").status_code == 400
    assert _swap(lab, "s1", "s9").status_code == 404
    assert _swap(lab, "s1", "s2", page=9).status_code == 404


def test_swap_aspect_warnings(lab: TestClient) -> None:
    body = _swap(lab).json()
    warns = {w["slot_id"]: w for w in body["aspect_warnings"]}
    assert set(warns) == {"s1", "s2"}
    assert warns["s1"]["render_aspect"] == pytest.approx(896 / 768, abs=1e-3)
    assert warns["s1"]["difference_pct"] > 25
    assert "crop_slot" in warns["s1"]["message"]

    # Swap back: matching aspect -> no warnings.
    assert _swap(lab).json()["aspect_warnings"] == []


# ---------------------------------------------------------------------------
# MCP
# ---------------------------------------------------------------------------


def _mcp_call(client: TestClient, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
    )
    assert resp.status_code == 200
    return resp.json()["result"]


def test_mcp_tool_schemas_and_annotations(lab: TestClient) -> None:
    specs = {t["name"]: t for t in MCP_TOOLS}
    nudge, swap = specs["nudge_lettering"], specs["swap_slots"]
    assert set(nudge["inputSchema"]["required"]) == {"slug", "page_number", "slot_id", "kind"}
    assert nudge["inputSchema"]["properties"]["kind"]["enum"] == ["balloon", "caption", "sfx"]
    for prop in ("item_id", "index", "dx", "dy", "coords", "tail_target", "unpin"):
        assert prop in nudge["inputSchema"]["properties"]
    assert set(swap["inputSchema"]["required"]) == {"slug", "page_number", "slot_a", "slot_b"}
    assert "allow_locked" in swap["inputSchema"]["properties"]
    for spec in (nudge, swap):
        assert spec["annotations"] == {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        }

    upd = specs["update_page_slots"]["description"]
    assert "normalized 0..1 WITHIN THE PANEL" in upd and "lock_coords" in upd and "coords=null" in upd

    listed = lab.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()["result"]["tools"]
    assert {"nudge_lettering", "swap_slots"} <= {t["name"] for t in listed}
    llms = lab.get("/llms.txt").text
    assert "nudge_lettering" in llms and "swap_slots" in llms


def test_mcp_handlers_pass_through(lab: TestClient) -> None:
    res = _mcp_call(
        lab,
        "nudge_lettering",
        {"slug": SLUG, "page_number": 1, "slot_id": "s1", "kind": "balloon", "item_id": "bal_s1_a", "coords": [0.2, 0.2, 0.6, 0.4], "tail_target": [0.4, 0.8]},
    )
    assert res["isError"] is False
    out = json.loads(res["content"][0]["text"])
    assert out["item"]["coords"] == [0.2, 0.2, 0.6, 0.4] and out["item"]["tail_target"] == [0.4, 0.8]
    assert "project" not in out

    err = _mcp_call(
        lab,
        "nudge_lettering",
        {"slug": SLUG, "page_number": 1, "slot_id": "s1", "kind": "caption", "index": 0, "dx": 0.1},
    )
    assert err["isError"] is True
    assert "composite_page" in err["content"][0]["text"]

    bad_kind = _mcp_call(
        lab, "nudge_lettering", {"slug": SLUG, "page_number": 1, "slot_id": "s1", "kind": "bogus", "dx": 0.1}
    )
    assert bad_kind["isError"] is True

    sw = _mcp_call(lab, "swap_slots", {"slug": SLUG, "page_number": 1, "slot_a": "p1_s1", "slot_b": "s2"})
    assert sw["isError"] is False
    swapped = json.loads(sw["content"][0]["text"])
    assert swapped["swapped"] == ["s1", "s2"]
    assert swapped["slots"]["s1"]["active_render_id"] == "rnd_s2"
    assert len(swapped["aspect_warnings"]) == 2
    assert "renders" not in swapped["slots"]["s1"]  # compact summary

    same = _mcp_call(lab, "swap_slots", {"slug": SLUG, "page_number": 1, "slot_a": "s1", "slot_b": "s1"})
    assert same["isError"] is True


# ---------------------------------------------------------------------------
# Stale-base guard: cached composite layout must match the current page state
# ---------------------------------------------------------------------------


def _set_balloon_text_via_rest(lab: TestClient, text: str) -> None:
    r = lab.patch(
        f"/api/projects/{SLUG}/pages/1",
        json={"slots": {"s1": {"balloons": [{"id": "bal_s1_a", "speaker": "Ana", "text": text}]}}},
    )
    assert r.status_code == 200, r.text


def test_nudge_409_after_update_page_slots_text_change_until_recomposite(lab: TestClient) -> None:
    _composite(lab)
    _set_balloon_text_via_rest(lab, "A much longer line of dialogue that reflows the balloon box")
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.05)
    assert r.status_code == 409, r.text
    assert "composite_page" in r.json()["detail"]
    assert _slot(lab)["balloons"][0]["coords"] is None  # nothing was written

    _composite(lab)
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.05)
    assert r.status_code == 200, r.text
    assert r.json()["base_source"] == "last_composite"


def test_nudge_409_when_text_edited_behind_the_caches_back(lab: TestClient) -> None:
    """The fingerprint (not just cache eviction) must catch edits that bypass the REST patch."""
    _composite(lab)
    store = lab.app.state.project_store
    with store.get_lock(SLUG):
        proj = store.get_project(SLUG)
        proj.pages[0].slots["s1"].balloons[0].text = "Edited directly in the store"
        store.save_project(proj)
    assert (SLUG, 1) in lab.app.state.page_composite_meta
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.05)
    assert r.status_code == 409, r.text
    assert "changed" in r.json()["detail"]


def test_nudge_409_when_composite_file_regenerated_without_cache_update(lab: TestClient) -> None:
    """Mirrors _refresh_existing_page_composite: the PNG is rewritten but the cache is not."""
    comp = _composite(lab)
    pdir = lab.app.state.project_store.project_dir(SLUG)
    png = pdir / comp["composite_path"]
    png.write_bytes(png.read_bytes() + b"\0")  # size/mtime change
    r = _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.05)
    assert r.status_code == 409, r.text


def test_nudge_409_when_composite_path_cleared_but_cache_present(lab: TestClient) -> None:
    _composite(lab)
    store = lab.app.state.project_store
    with store.get_lock(SLUG):
        proj = store.get_project(SLUG)
        proj.pages[0].composite_path = None
        store.save_project(proj)
    assert _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.05).status_code == 409


def test_nudge_after_nudge_does_not_invalidate_other_items(lab: TestClient) -> None:
    """Nudging rewrites coords only; the layout of other un-pinned items stays a valid base."""
    _composite(lab)
    assert _nudge(lab, kind="balloon", item_id="bal_s1_a", dx=0.02).status_code == 200
    r = _nudge(lab, kind="caption", item_id="cap_s1_a", dy=0.01)
    assert r.status_code == 200, r.text
    assert r.json()["base_source"] == "last_composite"
