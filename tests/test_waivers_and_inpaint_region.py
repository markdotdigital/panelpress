"""MCP region/box inpaint + dry-run mask preview, and critic/lint waivers."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.app import create_app
from panelpress.compositor.koma import render_koma_page
from panelpress.jobs import get_job_manager
from panelpress.mcp_server import (
    AGENT_HEADERS,
    MCP_TOOLS,
    PanelPressMCPServer,
    _overlay_mask_on_render,
    _validate_region_box,
)
from panelpress.models import (
    Balloon,
    CastMember,
    Page,
    PanelRender,
    ProjectState,
    SfxItem,
    Slot,
    Waiver,
)
from panelpress.page_critic import audit_composited_page
from panelpress.render_service import RenderService
from panelpress.script_lint import lint_project_script
from panelpress.waivers import CRITIC_CODE_CATEGORY, validate_waiver

GUARDED_YAML = (
    "  - id: guarded-gpu\n"
    "    name: Guarded Local GPU\n"
    "    role: image\n"
    "    adapter: draw_things_grpc\n"
    "    endpoint: 127.0.0.1:17859\n"
    "    enabled: true\n"
    "    guard_policy:\n"
    "      headroom_url: http://127.0.0.1:17865/status\n"
    "      require_human_approval: true\n"
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_client(tmp_path: Path, extra_engines_yaml: str = "") -> TestClient:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Layout Engine\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n" + extra_engines_yaml,
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def _call(client: TestClient, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
    )
    assert resp.status_code == 200
    return resp.json()["result"]


def _text_json(result: dict[str, Any]) -> Any:
    return json.loads(result["content"][0]["text"])


def _b64_png(size: tuple[int, int], fill: tuple[int, int, int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGBA", size, fill).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _probe_guarded(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from panelpress import approval_gate as ag
    from panelpress.adapters.base import EngineProbeResult

    registry = client.app.state.engine_registry  # type: ignore[attr-defined]
    dt_adapter = registry.get_image_adapter("draw_things_grpc")
    monkeypatch.setattr(
        dt_adapter,
        "probe",
        lambda eng: EngineProbeResult(
            engine_id=eng.id,
            adapter=eng.adapter,
            status="online",
            online=True,
            url=eng.endpoint,
            active_model="sdxl.ckpt",
        ),
    )
    monkeypatch.setattr(
        ag,
        "probe_node_headroom",
        lambda *a, **kw: {
            "reachable": True,
            "power_source": "ac",
            "lid_closed": False,
            "memory_available_gb": 32.0,
            "lmstudio_loaded_models": [],
        },
    )


@pytest.fixture
def rendered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, str]:
    """Studio with a guarded GPU engine and a project whose s1 has a blueprint render."""
    client = _make_client(tmp_path, GUARDED_YAML)
    _probe_guarded(client, monkeypatch)
    assert _call(client, "create_project", {"slug": "wvr", "title": "Waivers"})["isError"] is False
    out = _call(
        client,
        "render_slot",
        {"slug": "wvr", "slot_id": "s1", "page_number": 1, "engine_id": "blueprint-local"},
    )
    assert out["isError"] is False
    return client, "wvr"


# ---------------------------------------------------------------------------
# B1: schema + pass-through + validation (mock transport, no studio)
# ---------------------------------------------------------------------------


def _mock_server(recorded: list[tuple[str, str, dict[str, Any]]]) -> PanelPressMCPServer:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded.append((request.method, request.url.path, body))
        return httpx.Response(200, json={"ok": True})

    return PanelPressMCPServer(
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(_handler),
            base_url="http://panelpress.local",
            headers=AGENT_HEADERS,
        )
    )


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_inpaint_schema_is_gemini_friendly() -> None:
    spec = next(t for t in MCP_TOOLS if t["name"] == "inpaint_slot")
    props = spec["inputSchema"]["properties"]
    assert props["region"]["enum"] == ["face", "hands", "upper_half", "lower_half", "full_img2img"]
    box = props["region_box"]
    assert box["type"] == "array" and box["items"] == {"type": "number"}
    assert box["minItems"] == 4 and box["maxItems"] == 4
    assert props["dry_run"]["type"] == "boolean"
    flat = json.dumps(spec["inputSchema"])
    assert "oneOf" not in flat and "anyOf" not in flat and "allOf" not in flat
    desc = spec["description"]
    for token in ("region_box", "dry_run", "0.35-0.55", "async_mode=true", "precedence"):
        assert token in desc
    names = {t["name"] for t in MCP_TOOLS}
    assert "manage_waivers" in names
    for tool in ("run_page_critic", "lint_script"):
        assert "manage_waivers" in next(t for t in MCP_TOOLS if t["name"] == tool)["description"]


def test_region_and_region_box_pass_through_to_rest() -> None:
    recorded: list[tuple[str, str, dict[str, Any]]] = []
    server = _mock_server(recorded)

    async def _go() -> None:
        try:
            r1 = await server.call_tool(
                "inpaint_slot", {"slug": "demo", "slot_id": "s1", "region": "hands", "prompt": "fix hand"}
            )
            r2 = await server.call_tool(
                "inpaint_slot",
                {
                    "slug": "demo",
                    "slot_id": "s1",
                    "region_box": [0.1, 0.2, 0.5, 0.6],
                    "strength": 0.4,
                    "async_mode": True,
                },
            )
            r3 = await server.call_tool(
                "inpaint_slot", {"slug": "demo", "slot_id": "s1", "region": "full_img2img", "dry_run": False}
            )
            assert not r1["isError"] and not r2["isError"] and not r3["isError"]
        finally:
            await server.aclose()

    _run(_go())
    assert recorded == [
        ("POST", "/api/projects/demo/slots/s1/inpaint", {"region": "hands", "prompt": "fix hand"}),
        (
            "POST",
            "/api/projects/demo/slots/s1/inpaint",
            {"region": [0.1, 0.2, 0.5, 0.6], "strength": 0.4, "async_mode": True},
        ),
        ("POST", "/api/projects/demo/slots/s1/inpaint", {"region": "full_img2img"}),
    ]


@pytest.mark.parametrize(
    "bad_args, fragment",
    [
        ({"region_box": [0.1, 0.2, 0.3]}, "exactly 4"),
        ({"region_box": "0.1,0.2,0.3,0.4"}, "exactly 4"),
        ({"region_box": [0.5, 0.1, 0.5, 0.4]}, "x0 < x1"),
        ({"region_box": [0.1, 0.6, 0.4, 0.2]}, "y0 < y1"),
        ({"region_box": [-0.1, 0.1, 0.4, 0.4]}, "0..1"),
        ({"region_box": [0.1, 0.1, 1.2, 0.4]}, "0..1"),
        ({"region_box": [0.1, 0.1, "x", 0.4]}, "finite numbers"),
        ({"region_box": [0.1, 0.1, True, 0.4]}, "finite numbers"),
        ({"region_box": [0.1, 0.1, float("nan"), 0.4]}, "finite numbers"),
        ({"region": "chin"}, "region must be one of"),
        ({"region": "face", "region_box": [0.1, 0.1, 0.4, 0.4]}, "only one of"),
    ],
)
def test_region_box_validation_errors_make_no_http_call(bad_args: dict[str, Any], fragment: str) -> None:
    recorded: list[tuple[str, str, dict[str, Any]]] = []
    server = _mock_server(recorded)

    async def _go() -> dict[str, Any]:
        try:
            return await server.call_tool("inpaint_slot", {"slug": "demo", "slot_id": "s1", **bad_args})
        finally:
            await server.aclose()

    res = _run(_go())
    assert res["isError"] is True
    assert fragment in _text_json(res)["error"]
    assert recorded == []


def test_validate_region_box_accepts_ints_and_full_frame() -> None:
    assert _validate_region_box([0, 0, 1, 1]) == [0.0, 0.0, 1.0, 1.0]


# ---------------------------------------------------------------------------
# B1: dry-run preview (live app)
# ---------------------------------------------------------------------------


def test_overlay_tints_masked_pixels_red_only() -> None:
    base = Image.new("RGB", (128, 128), (100, 100, 100))
    mask = Image.new("L", (128, 128), 0)
    ImageDraw.Draw(mask).rectangle([32, 32, 95, 95], fill=255)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    out = _overlay_mask_on_render(base, buf.getvalue())
    inside = out.getpixel((64, 64))
    assert inside[0] > 150 and inside[1] < 100 and inside[2] < 100  # red tint
    assert out.getpixel((5, 5)) == (100, 100, 100)  # untouched outside the mask


def test_dry_run_returns_image_block_and_meta_without_side_effects(
    rendered: tuple[TestClient, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, slug = rendered
    gate_calls: list[str] = []
    orig_check = RenderService._check_protected_node

    def _spy(self: RenderService, *a: Any, **kw: Any) -> Any:
        gate_calls.append("check")
        return orig_check(self, *a, **kw)

    monkeypatch.setattr(RenderService, "_check_protected_node", _spy)
    approvals: list[str] = []
    gate = client.app.state.engine_registry.approval_gate  # type: ignore[attr-defined]
    orig_is_approved = gate.is_approved
    monkeypatch.setattr(
        gate, "is_approved", lambda *a, **kw: (approvals.append("is_approved"), orig_is_approved(*a, **kw))[1]
    )

    store = client.app.state.project_store  # type: ignore[attr-defined]
    before = store.get_project(slug)
    renders_before = len(before.pages[0].slots["s1"].renders)
    jobs_before = dict(get_job_manager(client.app)._jobs)
    masks_before = sorted(p.name for p in (store.project_dir(slug) / "masks").glob("*"))

    res = _call(
        client,
        "inpaint_slot",
        {
            "slug": slug,
            "slot_id": "s1",
            "page_number": 1,
            "engine_id": "guarded-gpu",  # protected engine: must NOT trigger approval flow in dry_run
            "region_box": [0.2, 0.2, 0.6, 0.6],
            "dry_run": True,
            "async_mode": True,
        },
    )
    assert res["isError"] is False
    meta = _text_json(res)
    assert res["content"][1]["type"] == "image"
    assert res["content"][1]["mimeType"] == "image/jpeg"
    decoded = Image.open(io.BytesIO(base64.b64decode(res["content"][1]["data"])))
    assert decoded.format == "JPEG"

    assert meta["dry_run"] is True
    assert meta["would_pass_directive5"] is True
    assert meta["directive5_error"] is None
    assert meta["mask_active_pixels"] >= 100
    # region_resolved is the pixel-snapped box the mask really covers; the request is echoed back.
    assert meta["region_resolved"] == pytest.approx([0.2, 0.2, 0.6, 0.6], abs=0.005)
    assert meta["region_requested"] == [0.2, 0.2, 0.6, 0.6]
    assert meta["mask_source"] == "region"
    aw, ah = meta["aligned_size"]
    assert aw % 64 == 0 and ah % 64 == 0
    x0, y0, x1, y1 = meta["mask_bbox_px"]
    iw, ih = meta["image_size"]
    assert 0 <= x0 < x1 <= iw and 0 <= y0 < y1 <= ih
    assert "mask_png_b64" not in meta

    after = store.get_project(slug)
    assert len(after.pages[0].slots["s1"].renders) == renders_before
    assert dict(get_job_manager(client.app)._jobs) == jobs_before
    assert sorted(p.name for p in (store.project_dir(slug) / "masks").glob("*")) == masks_before
    assert gate_calls == []
    assert approvals == []


def test_dry_run_prediction_matches_real_request_for_pass_and_too_small(
    rendered: tuple[TestClient, str],
) -> None:
    client, slug = rendered
    cases = [
        ([0.2, 0.2, 0.6, 0.6], True),
        ([0.50, 0.50, 0.505, 0.505], False),
    ]
    for box, expected in cases:
        dry = _text_json(
            _call(client, "inpaint_slot", {"slug": slug, "slot_id": "s1", "region_box": box, "dry_run": True})
        )
        assert dry["would_pass_directive5"] is expected, dry
        real = client.post(
            f"/api/projects/{slug}/slots/s1/inpaint",
            json={"region": box, "engine_id": "guarded-gpu", "prompt": "fix"},
        )
        if expected:
            # Directive 5 passed -> request proceeded to the Protected Node gate (202), never 422.
            assert real.status_code == 202, real.text
            assert real.json()["approval_needed"] is True
            assert dry["directive5_error"] is None
        else:
            assert real.status_code == 422, real.text
            assert dry["directive5_error"] is not None
            assert "active pixels" in dry["directive5_error"]
            assert dry["directive5_error"].split("Directive 5: ")[-1] in real.text or "active pixels" in real.text


def test_dry_run_too_small_box_still_returns_image_with_failure_meta(
    rendered: tuple[TestClient, str],
) -> None:
    client, slug = rendered
    res = _call(
        client,
        "inpaint_slot",
        {"slug": slug, "slot_id": "s1", "region_box": [0.5, 0.5, 0.505, 0.505], "dry_run": True},
    )
    assert res["isError"] is False
    meta = _text_json(res)
    assert meta["would_pass_directive5"] is False
    assert meta["mask_active_pixels"] < 100
    assert res["content"][1]["type"] == "image"


def test_mask_precedence_mask_b64_over_mask_path_over_region(rendered: tuple[TestClient, str]) -> None:
    client, slug = rendered
    tiny = _b64_png((32, 32), (255, 255, 255, 255))
    good = _b64_png((128, 128), (255, 255, 255, 255))

    # Explicit (invalid) mask_b64 wins over a perfectly valid region_box -> same 422 a real call gets.
    dry = _text_json(
        _call(
            client,
            "inpaint_slot",
            {"slug": slug, "slot_id": "s1", "mask_b64": tiny, "region_box": [0.2, 0.2, 0.6, 0.6], "dry_run": True},
        )
    )
    assert dry["mask_source"] == "mask_b64"
    assert dry["would_pass_directive5"] is False
    assert ">= 64x64" in dry["directive5_error"]
    real = _call(
        client,
        "inpaint_slot",
        {"slug": slug, "slot_id": "s1", "mask_b64": tiny, "region_box": [0.2, 0.2, 0.6, 0.6], "engine_id": "guarded-gpu"},
    )
    assert real["isError"] is True
    assert _text_json(real)["status_code"] == 422

    # mask_b64 beats mask_path (a path that does not exist is never touched).
    dry2 = _text_json(
        _call(
            client,
            "inpaint_slot",
            {"slug": slug, "slot_id": "s1", "mask_b64": good, "mask_path": "masks/nope.png", "dry_run": True},
        )
    )
    assert dry2["mask_source"] == "mask_b64" and dry2["would_pass_directive5"] is True

    # mask_path beats region_box.
    dry3 = _call(
        client,
        "inpaint_slot",
        {"slug": slug, "slot_id": "s1", "mask_path": "masks/nope.png", "region_box": [0.2, 0.2, 0.6, 0.6], "dry_run": True},
    )
    assert dry3["isError"] is True  # missing mask_path file is reported, region is not silently used


def test_rest_inpaint_region_box_validation_422(rendered: tuple[TestClient, str]) -> None:
    """REST must reject what MCP rejects: inverted, out-of-range, non-finite, wrong length."""
    client, slug = rendered
    bad_boxes: list[Any] = [
        [0.6, 0.2, 0.2, 0.6],  # inverted x
        [0.2, 0.6, 0.6, 0.2],  # inverted y
        [0.5, 0.1, 0.5, 0.4],  # zero width
        [-0.1, 0.1, 0.4, 0.4],  # out of range low
        [0.1, 0.1, 1.2, 0.4],  # out of range high
        [0.1, 0.2, 0.3],  # wrong length
        [0.1, 0.1, True, 0.4],  # bool is not a number
    ]
    for box in bad_boxes:
        for path in ("inpaint", "inpaint/preview"):
            r = client.post(
                f"/api/projects/{slug}/slots/s1/{path}?page_number=1", json={"region": box}
            )
            assert r.status_code == 422, (path, box, r.text)
    # Non-finite floats are not valid JSON; the raw-body path must reject them too.
    r = client.post(
        f"/api/projects/{slug}/slots/s1/inpaint/preview?page_number=1",
        content='{"region": [0.1, 0.1, NaN, 0.4]}',
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422, r.text
    # Nothing was rendered by the rejected calls.
    store = client.app.state.project_store  # type: ignore[attr-defined]
    assert len(store.get_project(slug).pages[0].slots["s1"].renders) == 1

    # Named regions and valid boxes are unchanged.
    ok_named = client.post(
        f"/api/projects/{slug}/slots/s1/inpaint/preview?page_number=1", json={"region": "hands"}
    )
    assert ok_named.status_code == 200, ok_named.text
    ok_box = client.post(
        f"/api/projects/{slug}/slots/s1/inpaint/preview?page_number=1",
        json={"region": [0, 0, 1, 1]},
    )
    assert ok_box.status_code == 200, ok_box.text


def test_preview_reports_effective_box_and_requested_box(rendered: tuple[TestClient, str]) -> None:
    client, slug = rendered
    requested = [0.2013, 0.2007, 0.6001, 0.6003]
    r = client.post(
        f"/api/projects/{slug}/slots/s1/inpaint/preview?page_number=1", json={"region": requested}
    )
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["region_requested"] == requested
    aw, ah = meta["aligned_size"]
    px0, py0 = round(requested[0] * aw), round(requested[1] * ah)
    px1, py1 = round(requested[2] * aw), round(requested[3] * ah)
    assert meta["region_resolved"] == [
        round(px0 / aw, 4),
        round(py0 / ah, 4),
        round(px1 / aw, 4),
        round(py1 / ah, 4),
    ]
    assert meta["region_resolved"] != requested  # pixel-snapped, not the raw request

    # A box thinner than the 16px minimum is reported at the size actually painted.
    sliver = [0.5, 0.5, 0.5 + 4 / aw, 0.5 + 4 / ah]
    r2 = client.post(
        f"/api/projects/{slug}/slots/s1/inpaint/preview?page_number=1", json={"region": sliver}
    )
    assert r2.status_code == 200, r2.text
    eff = r2.json()["region_resolved"]
    assert (eff[2] - eff[0]) * aw == pytest.approx(16, abs=0.5)
    assert (eff[3] - eff[1]) * ah == pytest.approx(16, abs=0.5)
    assert r2.json()["region_requested"] == sliver

    # Named regions: resolved is the name, requested is what was sent.
    r3 = client.post(
        f"/api/projects/{slug}/slots/s1/inpaint/preview?page_number=1", json={"region": "Lower_Half"}
    )
    assert r3.status_code == 200, r3.text
    assert r3.json()["region_resolved"] == "lower_half"
    assert r3.json()["region_requested"] == "Lower_Half"


def test_build_region_mask_effective_box_matches_painted_pixels() -> None:
    from panelpress.render_service import build_region_mask_image, resolve_region_box

    w, h = 512, 640
    region = [0.25, 0.25, 0.75, 0.5]
    box = resolve_region_box(w, h, region)
    mask = build_region_mask_image(w, h, region)
    # Centre of the effective box is fully painted; well outside it is empty.
    assert mask.getpixel((int((box[0] + box[2]) / 2 * w), int((box[1] + box[3]) / 2 * h))) == 255
    assert mask.getpixel((5, 5)) == 0
    # Inverted input (only reachable from internal callers now) reports the fallback it used.
    assert resolve_region_box(w, h, [0.8, 0.2, 0.2, 0.6])[0::2] == pytest.approx([0.2, 0.8], abs=0.005)


def test_dry_run_named_regions_and_full_img2img(rendered: tuple[TestClient, str]) -> None:
    client, slug = rendered
    lower = _text_json(
        _call(client, "inpaint_slot", {"slug": slug, "slot_id": "s1", "region": "lower_half", "dry_run": True})
    )
    assert lower["would_pass_directive5"] is True and lower["region_resolved"] == "lower_half"
    full = _call(
        client, "inpaint_slot", {"slug": slug, "slot_id": "s1", "region": "full_img2img", "dry_run": True}
    )
    meta = _text_json(full)
    assert meta["masked"] is False and meta["mask_active_pixels"] == 0
    assert meta["would_pass_directive5"] is True
    assert full["content"][1]["type"] == "image"


# ---------------------------------------------------------------------------
# B2: waivers REST + MCP CRUD
# ---------------------------------------------------------------------------


def test_waiver_models_default_empty_and_validate() -> None:
    proj = ProjectState(slug="x", title="X", pages=[Page(page_number=1, template_id="turning_point_4panel")])
    assert proj.waivers == []
    assert ProjectState.model_validate(proj.model_dump(exclude={"waivers"})).waivers == []
    with pytest.raises(ValueError):
        Waiver(scope="critic", code="awkward_or_misspelled_sfx", reason="   ")
    with pytest.raises(ValueError):
        validate_waiver(Waiver(scope="lint", code="non_ascii_leak", reason="please"))
    validate_waiver(Waiver(scope="critic", code="non_ascii_leak", reason="critic never emits it; harmless"))


def test_manage_waivers_add_list_remove_and_rejections(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    assert _call(client, "create_project", {"slug": "wv", "title": "WV"})["isError"] is False

    added = _call(
        client,
        "manage_waivers",
        {
            "slug": "wv",
            "action": "add",
            "scope": "critic",
            "code": "awkward_or_misspelled_sfx",
            "page_number": 1,
            "slot_id": "s1",
            "match": "HSSSS-THUNK!",
            "reason": "Deliberate stylised SFX",
        },
    )
    assert added["isError"] is False
    waiver = _text_json(added)["waiver"]
    assert waiver["id"].startswith("wvr_") and waiver["match"] == "HSSSS-THUNK!"

    listed = _text_json(_call(client, "manage_waivers", {"slug": "wv", "action": "list"}))
    assert [w["id"] for w in listed["waivers"]] == [waiver["id"]]
    assert _text_json(_call(client, "manage_waivers", {"slug": "wv", "action": "list", "scope": "lint"}))["waivers"] == []
    # persisted on the project itself
    assert client.get("/api/projects/wv").json()["project"]["waivers"][0]["id"] == waiver["id"]

    # non_ascii_leak lint waivers are refused with 400 and an explanation
    bad = _call(
        client,
        "manage_waivers",
        {"slug": "wv", "action": "add", "scope": "lint", "code": "non_ascii_leak", "reason": "I like hearts"},
    )
    assert bad["isError"] is True
    err = _text_json(bad)
    assert err["status_code"] == 400
    assert "token leak" in err["detail"]
    rest_bad = client.post(
        "/api/projects/wv/waivers",
        json={"scope": "lint", "code": "non_ascii_leak", "reason": "nope"},
    )
    assert rest_bad.status_code == 400

    # reason is required & non-empty; missing required args are clean errors
    assert _call(client, "manage_waivers", {"slug": "wv", "action": "add", "scope": "lint", "code": "x", "reason": " "})["isError"]
    assert _call(client, "manage_waivers", {"slug": "wv", "action": "add", "scope": "lint"})["isError"]
    assert _call(client, "manage_waivers", {"slug": "wv", "action": "remove"})["isError"]
    assert _call(client, "manage_waivers", {"slug": "wv", "action": "frobnicate"})["isError"]
    missing = _call(client, "manage_waivers", {"slug": "wv", "action": "remove", "waiver_id": "wvr_missing"})
    assert missing["isError"] is True and _text_json(missing)["status_code"] == 404

    removed = _text_json(_call(client, "manage_waivers", {"slug": "wv", "action": "remove", "waiver_id": waiver["id"]}))
    assert removed["removed"]["id"] == waiver["id"]
    assert _text_json(_call(client, "manage_waivers", {"slug": "wv", "action": "list"}))["waivers"] == []

    # REST mirror
    created = client.post(
        "/api/projects/wv/waivers",
        json={"scope": "lint", "code": "non_canonical_sfx", "match": "WHSOSH", "reason": "stylised"},
    )
    assert created.status_code == 201
    wid = created.json()["waiver"]["id"]
    assert client.get("/api/projects/wv/waivers?scope=lint").json()["waivers"][0]["id"] == wid
    assert client.delete(f"/api/projects/wv/waivers/{wid}").status_code == 200
    assert client.delete(f"/api/projects/wv/waivers/{wid}").status_code == 404


# ---------------------------------------------------------------------------
# B2: Page Critic waivers
# ---------------------------------------------------------------------------


def _portrait(path: Path) -> Path:
    im = Image.new("RGB", (896, 832), (30, 40, 65))
    d = ImageDraw.Draw(im)
    d.ellipse([280, 140, 616, 520], fill=(235, 195, 175), outline=(25, 20, 20), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()
    return path


def _critic_page(tmp_path: Path, sfx_by_slot: dict[str, str]) -> tuple[Page, Path, dict[str, Any]]:
    img = _portrait(tmp_path / "panel.png")
    slots: dict[str, Slot] = {}
    for idx, sid in enumerate(("s1", "s2", "s3", "s4"), start=1):
        slots[sid] = Slot(
            slot_id=sid,
            panel_id=f"p1_{sid}",
            renders=[
                PanelRender(
                    render_id=f"r{idx}",
                    image_path=str(img),
                    width=896,
                    height=832,
                    seed=idx,
                    engine_id="blueprint-local",
                )
            ],
            balloons=[Balloon(speaker="Hero", text="Stay sharp!", position="top_left")] if sid == "s1" else [],
            sfx=[SfxItem(text=sfx_by_slot[sid])] if sid in sfx_by_slot else [],
        )
    page = Page(page_number=1, template_id="turning_point_4panel", scene_header="OPEN", slots=slots)
    out_png = tmp_path / "page_001.png"
    meta: dict[str, Any] = {}
    render_koma_page(page, out_png, metadata_out=meta)
    return page, out_png, meta


def _proj(page: Page, waivers: list[Waiver]) -> ProjectState:
    return ProjectState(
        slug="critic-w",
        title="T",
        cast={"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="black hair")},
        pages=[page],
        waivers=waivers,
    )


def _critic(page: Page, png: Path, meta: dict[str, Any], waivers: list[Waiver] | None) -> Any:
    proj = _proj(page, waivers) if waivers is not None else None
    return audit_composited_page(page, png, meta, project=proj, use_vlm=False)


def test_critic_unwaived_reports_are_unchanged(tmp_path: Path) -> None:
    page, png, meta = _critic_page(tmp_path, {"s1": "WARMTH", "s2": "KRAKCK"})
    base = _critic(page, png, meta, None)
    with_empty = _critic(page, png, meta, [])
    # A waiver for something that never fires must not alter anything.
    irrelevant = _critic(
        page, png, meta, [Waiver(scope="critic", code="reading_order_violation", reason="n/a")]
    )
    lint_scoped = _critic(page, png, meta, [Waiver(scope="lint", code="awkward_or_misspelled_sfx", reason="x")])
    for other in (with_empty, irrelevant, lint_scoped):
        a = base.model_dump(exclude={"created_at"})
        b = other.model_dump(exclude={"created_at"})
        assert a == b
    assert base.waived_issues == [] and base.waived_count == 0
    assert base.passed is False and base.sfx_spelling_ok is False
    assert len(base.issues) == 2


def test_critic_waiver_moves_issue_and_recomputes_everything(tmp_path: Path) -> None:
    page, png, meta = _critic_page(tmp_path, {"s1": "WARMTH", "s2": "KRAKCK"})
    base = _critic(page, png, meta, None)
    base_score = base.score
    sev = {i.slot_id: i.severity for i in base.issues}

    w1 = Waiver(scope="critic", code="awkward_or_misspelled_sfx", match="warmth", reason="intentional mood word")
    partial = _critic(page, png, meta, [w1])
    assert partial.waived_count == 1
    assert [i.slot_id for i in partial.waived_issues] == ["s1"]
    assert partial.waived_issues[0].details["waiver_id"] == w1.id
    assert [i.slot_id for i in partial.issues] == ["s2"]
    assert partial.sfx_spelling_ok is False and partial.passed is False  # s2 still fails
    assert partial.score > base_score
    expected_partial = 100 - (18 if sev["s2"] == "error" else 8)
    assert partial.score == expected_partial

    w2 = Waiver(scope="critic", code="awkward_or_misspelled_sfx", slot_id="s2", reason="intentional typo-style")
    full = _critic(page, png, meta, [w1, w2])
    assert full.waived_count == 2 and full.issues == []
    assert full.sfx_spelling_ok is True
    assert full.passed is True
    assert full.score == 100
    # categories untouched by the waivers stay as they were
    assert full.balloon_face_ok and full.tail_starburst_bounds_ok
    assert full.reading_order_ok and full.cross_panel_consistency_ok
    assert {i.details["waiver_id"] for i in full.waived_issues} == {w1.id, w2.id}


def test_critic_waiver_scoping_page_slot_and_match(tmp_path: Path) -> None:
    page, png, meta = _critic_page(tmp_path, {"s1": "WARMTH", "s2": "KRAKCK"})
    code = "awkward_or_misspelled_sfx"
    wrong_page = _critic(page, png, meta, [Waiver(scope="critic", code=code, page_number=2, reason="r")])
    wrong_slot = _critic(page, png, meta, [Waiver(scope="critic", code=code, slot_id="s3", reason="r")])
    wrong_match = _critic(page, png, meta, [Waiver(scope="critic", code=code, match="THUNK", reason="r")])
    wrong_code = _critic(page, png, meta, [Waiver(scope="critic", code="clipped_tail", reason="r")])
    for rep in (wrong_page, wrong_slot, wrong_match, wrong_code):
        assert rep.waived_count == 0 and len(rep.issues) == 2 and rep.passed is False

    right_page = _critic(page, png, meta, [Waiver(scope="critic", code=code, page_number=1, reason="r")])
    assert right_page.waived_count == 2 and right_page.passed is True
    panel_style = _critic(page, png, meta, [Waiver(scope="critic", code=code, slot_id="p1_s2", reason="r")])
    assert [i.slot_id for i in panel_style.waived_issues] == ["s2"]
    # match is searched in details too (suggestion CRACK lives in details)
    by_details = _critic(page, png, meta, [Waiver(scope="critic", code=code, match="crack", reason="r")])
    assert [i.slot_id for i in by_details.waived_issues] == ["s2"]


def test_critic_code_category_map_covers_every_boolean() -> None:
    assert set(CRITIC_CODE_CATEGORY.values()) == {
        "balloon_face_ok",
        "tail_starburst_bounds_ok",
        "reading_order_ok",
        "sfx_spelling_ok",
        "cross_panel_consistency_ok",
    }
    assert CRITIC_CODE_CATEGORY["clipped_tail"] == "tail_starburst_bounds_ok"


# ---------------------------------------------------------------------------
# B2: lint waivers
# ---------------------------------------------------------------------------


def _lint_project(sfx: list[str], waivers: list[Waiver] | None = None, extra_slot_sfx: list[str] | None = None) -> ProjectState:
    page = Page(page_number=1, template_id="turning_point_4panel")
    page.slots["s1"] = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        chunks=["Hero leaping across alley", "dark coat", "dynamic kick", "rain"],
        sfx=[SfxItem(text=t) for t in sfx],
    )
    if extra_slot_sfx is not None:
        page.slots["s2"] = Slot(
            slot_id="s2",
            panel_id="p1_s2",
            chunks=["Hero lands", "coat flaring", "low angle", "rain"],
            sfx=[SfxItem(text=t) for t in extra_slot_sfx],
        )
    return ProjectState(
        slug="lint-w",
        title="Lint W",
        cast={"hero": CastMember(id="hero", name="Hero", canonical_hair_lock="spiky black hair")},
        pages=[page],
        waivers=waivers or [],
    )


def test_lint_waiver_prevents_sfx_auto_clean_but_other_sfx_still_cleaned() -> None:
    baseline = _lint_project(["WHSOSH", "KRAKCK"])
    base_rep = lint_project_script(baseline, auto_clean=True)
    assert [s.text for s in baseline.pages[0].slots["s1"].sfx] == ["WHOOSH", "CRACK"]
    assert base_rep.waived_count == 0 and base_rep.waived_issues == []

    w = Waiver(scope="lint", code="non_canonical_sfx", match="whsosh", reason="character's hissing speech")
    proj = _lint_project(["WHSOSH", "KRAKCK"], [w])
    rep = lint_project_script(proj, auto_clean=True)
    assert [s.text for s in proj.pages[0].slots["s1"].sfx] == ["WHSOSH", "CRACK"]
    assert rep.waived_count == 1
    assert rep.waived_issues[0].waiver_id == w.id
    assert rep.waived_issues[0].before == "WHSOSH"
    assert rep.auto_cleaned_count == base_rep.auto_cleaned_count - 1
    assert all("WHSOSH" not in (i.before or "") for i in rep.issues if i.code == "non_canonical_sfx")
    assert rep.passed is True


def test_lint_waiver_blocking_sfx_does_not_count_and_works_without_auto_clean() -> None:
    plain = _lint_project(["HSSSS-THUNK!"])
    rep_plain = lint_project_script(plain, auto_clean=True)
    assert rep_plain.passed is False and rep_plain.blocking_count == 1

    w = Waiver(scope="lint", code="non_canonical_sfx", match="HSSSS-THUNK!", reason="deliberate")
    for auto_clean in (True, False):
        proj = _lint_project(["HSSSS-THUNK!"], [w])
        rep = lint_project_script(proj, auto_clean=auto_clean)
        assert rep.passed is True and rep.blocking_count == 0 and rep.warning_count == rep_plain.warning_count
        assert rep.waived_count == 1
        assert [s.text for s in proj.pages[0].slots["s1"].sfx] == ["HSSSS-THUNK!"]


def test_lint_waiver_scoping_by_page_slot_and_code() -> None:
    def blocking(waivers: list[Waiver]) -> int:
        proj = _lint_project(["HSSSS-THUNK!"], waivers)
        return lint_project_script(proj, auto_clean=True).blocking_count

    code = "non_canonical_sfx"
    assert blocking([Waiver(scope="lint", code=code, page_number=2, reason="r")]) == 1
    assert blocking([Waiver(scope="lint", code=code, slot_id="s9", reason="r")]) == 1
    assert blocking([Waiver(scope="lint", code=code, match="other", reason="r")]) == 1
    assert blocking([Waiver(scope="critic", code=code, reason="r")]) == 1  # wrong scope
    assert blocking([Waiver(scope="lint", code="overwordy_balloon", reason="r")]) == 1  # wrong code
    assert blocking([Waiver(scope="lint", code=code, page_number=1, slot_id="s1", reason="r")]) == 0
    assert blocking([Waiver(scope="lint", code=code, slot_id="p1_s1", reason="r")]) == 0


def test_lint_per_page_cap_can_be_waived() -> None:
    sfx = ["CRASH", "BANG", "BOOM"]
    capped = lint_project_script(_lint_project(sfx), auto_clean=False)
    assert capped.blocking_count == 1 and capped.issues[0].code == "sfx_per_page_cap"
    w = Waiver(scope="lint", code="sfx_per_page_cap", page_number=1, reason="action finale page")
    rep = lint_project_script(_lint_project(sfx, [w]), auto_clean=False)
    assert rep.blocking_count == 0 and rep.waived_count == 1

    kept = _lint_project(sfx, [w])
    lint_project_script(kept, auto_clean=True)
    assert [s.text for s in kept.pages[0].slots["s1"].sfx] == sfx  # excess SFX preserved when waived


def test_non_ascii_leak_is_never_waived_even_if_injected_into_project() -> None:
    rogue = Waiver.model_construct(
        id="wvr_rogue",
        scope="lint",
        code="non_ascii_leak",
        page_number=None,
        slot_id=None,
        match=None,
        reason="bypass attempt",
        created_at="2026-01-01T00:00:00Z",
    )
    proj = _lint_project(["BANG\u2665"], [rogue])
    rep = lint_project_script(proj, auto_clean=True)
    assert rep.waived_count == 0 and rep.waived_issues == []
    assert any(i.code == "non_ascii_leak" for i in rep.issues)
    assert [s.text for s in proj.pages[0].slots["s1"].sfx] == ["BANG!"]  # still normalized to ASCII


def test_lint_endpoint_reports_waivers_and_keeps_waived_text(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    assert _call(client, "create_project", {"slug": "lw", "title": "LW"})["isError"] is False
    upd = _call(
        client,
        "update_page_slots",
        {
            "slug": "lw",
            "page_number": 1,
            "slots": {
                "s1": {
                    "chunks": ["Hero leaping", "dark coat", "dynamic kick", "rain"],
                    "sfx": [{"text": "WHSOSH"}, {"text": "KRAKCK"}],
                }
            },
        },
    )
    assert upd["isError"] is False
    add = _call(
        client,
        "manage_waivers",
        {
            "slug": "lw",
            "action": "add",
            "scope": "lint",
            "code": "non_canonical_sfx",
            "match": "WHSOSH",
            "reason": "intentional",
        },
    )
    assert add["isError"] is False
    lint = _text_json(_call(client, "lint_script", {"slug": "lw", "auto_clean": True}))
    assert lint["report"]["waived_count"] == 1
    assert lint["report"]["waived_issues"][0]["waiver_id"] == _text_json(add)["waiver"]["id"]
    persisted = client.get("/api/projects/lw").json()["project"]["pages"][0]["slots"]["s1"]["sfx"]
    assert [s["text"] for s in persisted] == ["WHSOSH", "CRACK"]
