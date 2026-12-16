"""Slice 2 tests: Shared JobManager, async parity (render/inpaint/cast/location), Directive 5 & cancel guard."""

from __future__ import annotations

import base64
import io
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters import drawthings_client
from panelpress.adapters.base import AdapterRenderResult, EngineProbeResult
from panelpress.adapters.cloud_image import RenderCancelledError
from panelpress.app import create_app
from panelpress.jobs import JobManager, get_job_manager
from panelpress.models import DeviceLimits, EngineConfig, GuardPolicy

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def _make_app_client(tmp_path: Path) -> tuple[TestClient, Any]:
    base_cfg = tmp_path / "studio.yaml"
    base_cfg.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    app = create_app(
        config_path=base_cfg,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    return TestClient(app), app


def _make_protected_engine(engine_id: str = "guarded-gpu") -> EngineConfig:
    return EngineConfig(
        id=engine_id,
        name="Guarded GPU",
        role="image",
        adapter="draw_things_grpc",
        endpoint="workstation.local:7859",
        enabled=True,
        device_limits=DeviceLimits(downscale_qwen=True),
        guard_policy=GuardPolicy(
            headroom_url="http://workstation.local:7862/status",
            require_human_approval=True,
            require_ac=True,
            require_lid_open=True,
            min_free_gb=12.0,
            safety_margin_gb=6.0,
            reject_large_llm_gb=8.0,
            max_lease_minutes=120,
        ),
    )


def _encode_png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _poll_until_terminal(
    client: TestClient, job_id: str, *, timeout: float = 5.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] != "running":
            return data
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout}s")


def _setup_guarded_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    power_source: str = "ac",
) -> None:
    monkeypatch.setattr(
        "panelpress.approval_gate.probe_node_headroom",
        lambda url, **_kw: {
            "reachable": True,
            "url": url,
            "power_source": power_source,
            "lid_closed": False,
            "memory_available_gb": 48.0,
            "lmstudio_loaded_models": [],
        },
    )
    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda e, **_kw: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            protocol="grpc",
            url="grpc+tls://workstation.local:7859",
            active_model="nova.ckpt",
            models=["nova.ckpt"],
        ),
    )


# ---------------------------------------------------------------------------
# 1. JobManager Lifecycle, Eviction, Lock-Free Cancel & Key Stripping
# ---------------------------------------------------------------------------


def test_job_manager_eviction_and_internal_key_stripping(tmp_path: Path) -> None:
    client, app = _make_app_client(tmp_path)
    mgr = get_job_manager(app)
    assert isinstance(mgr, JobManager)
    assert app.state.render_jobs is mgr._jobs
    assert app.state.render_jobs_lock is mgr._lock

    # Pre-seed 200 completed records + 1 running record; submitting another evicts oldest completed down to 180
    with mgr._lock:
        for i in range(200):
            mgr._jobs[f"old_{i:03d}"] = {
                "job_id": f"old_{i:03d}",
                "kind": "render_slot",
                "status": "completed",
                "slug": "demo",
                "_started_mono": float(i),
            }
        mgr._jobs["stay_running"] = {
            "job_id": "stay_running",
            "kind": "render_slot",
            "status": "running",
            "slug": "demo",
            "_started_mono": 1.0,
            "_cancel_event": threading.Event(),
        }

    assert mgr.has_running_for_slug("demo") is True
    assert mgr.has_running_for_slug("other") is False

    done = threading.Event()
    mgr.submit(
        "new_job",
        meta={
            "kind": "inpaint_slot",
            "slug": "other",
            "engine_id": "blueprint-local",
            "_secret_internal": "hidden",
        },
        fn=lambda _ev: (done.set(), {"ok": True})[1],
    )
    assert done.wait(timeout=2.0)

    with mgr._lock:
        assert "stay_running" in mgr._jobs
        assert "new_job" in mgr._jobs
        assert "old_000" not in mgr._jobs
        assert len(mgr._jobs) <= 182

    status_payload = mgr.get_status("new_job")
    assert status_payload is not None
    assert not any(k.startswith("_") for k in status_payload)

    r_status = client.get("/api/jobs/stay_running")
    assert r_status.status_code == 200
    body = r_status.json()
    assert not any(k.startswith("_") for k in body)


def test_delete_job_cancels_matching_adapter_without_holding_lock(tmp_path: Path) -> None:
    client, app = _make_app_client(tmp_path)
    app.state.config_manager.upsert_engine(
        EngineConfig(
            id="my-comfy",
            name="My ComfyUI",
            role="image",
            adapter="comfyui",
            endpoint="http://127.0.0.1:8188",
            enabled=True,
        )
    )
    mgr = get_job_manager(app)

    comfy_calls: list[tuple[str, str | None, bool]] = []
    dt_calls: list[tuple[str, str | None]] = []

    class FakeComfyAdapter:
        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            # Must NOT hold mgr._lock while calling adapter.cancel!
            comfy_calls.append((engine_id, job_id, mgr._lock.locked()))
            return 1

    class FakeDTAdapter:
        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            dt_calls.append((engine_id, job_id))
            return 1

    app.state.engine_registry.register_image_adapter("comfyui", FakeComfyAdapter())
    app.state.engine_registry.register_image_adapter("draw_things_grpc", FakeDTAdapter())

    entered = threading.Event()
    release = threading.Event()

    def _slow_job(cancel_event: threading.Event) -> dict[str, Any]:
        entered.set()
        assert cancel_event.wait(timeout=3.0)
        release.wait(timeout=3.0)
        # Even if fn returns normally without raising, JobManager MUST preserve "cancelled"
        return {"ok": True, "should_not_win": True}

    mgr.submit(
        "c_job_1",
        meta={
            "kind": "render_slot",
            "slug": "demo",
            "engine_id": "my-comfy",
            "_adapter_type": "comfyui",
        },
        fn=_slow_job,
    )
    assert entered.wait(timeout=2.0)

    # Unknown job -> 404
    assert client.delete("/api/jobs/does-not-exist").status_code == 404

    # Cancel running job -> 200, adapter.cancel called unlocked ONLY on comfyui
    r_cancel = client.delete("/api/jobs/c_job_1")
    assert r_cancel.status_code == 200
    cdata = r_cancel.json()
    assert cdata == {
        "ok": True,
        "job_id": "c_job_1",
        "status": "cancelled",
        "cancelled": True,
        "cancelled_streams": 1,
    }
    assert comfy_calls == [("my-comfy", "c_job_1", False)]
    assert dt_calls == []

    release.set()
    time.sleep(0.05)

    # Terminal job status stays "cancelled", and second DELETE returns cancelled=False
    r_get = client.get("/api/jobs/c_job_1")
    assert r_get.status_code == 200
    assert r_get.json()["status"] == "cancelled"
    assert r_get.json()["result"] is None

    r_cancel2 = client.delete("/api/jobs/c_job_1")
    assert r_cancel2.status_code == 200
    assert r_cancel2.json() == {
        "ok": True,
        "job_id": "c_job_1",
        "status": "cancelled",
        "cancelled": False,
        "cancelled_streams": 0,
    }


# ---------------------------------------------------------------------------
# 2. Async Parity & Post-Cancel Persistence Guard Across All 4 Endpoints
# ---------------------------------------------------------------------------


def test_async_render_and_inpaint_slot_complete_and_cancel_guard(tmp_path: Path) -> None:
    client, app = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "async-slot", "title": "Async Slot"})
    client.patch(
        "/api/projects/async-slot/pages/1",
        json={"slots": {"s1": {"chunks": ["hero", "coat", "standing", "alley"]}}},
    )

    # 1. Async render_slot completes cleanly
    r_ren = client.post(
        "/api/projects/async-slot/slots/s1/render",
        json={"engine_id": "blueprint-local", "async_mode": True},
    )
    assert r_ren.status_code == 202, r_ren.text
    rj = r_ren.json()
    assert rj["status"] == "running"
    assert rj["poll_url"] == f"/api/jobs/{rj['job_id']}"

    done_ren = _poll_until_terminal(client, rj["job_id"])
    assert done_ren["status"] == "completed"
    assert done_ren["kind"] == "render_slot"
    assert done_ren["result"]["ok"] is True

    # 2. Async inpaint_slot completes cleanly
    mask_im = Image.new("L", (512, 512), 0)
    for x in range(160, 260):
        for y in range(160, 260):
            mask_im.putpixel((x, y), 255)
    mask_b64 = _encode_png_b64(mask_im)

    r_inp = client.post(
        "/api/projects/async-slot/slots/s1/inpaint",
        json={
            "engine_id": "blueprint-local",
            "mask_b64": mask_b64,
            "prompt": "fix eyes",
            "async_mode": True,
        },
    )
    assert r_inp.status_code == 202, r_inp.text
    ij = r_inp.json()
    assert ij["status"] == "running"
    assert ij["poll_url"] == f"/api/jobs/{ij['job_id']}"

    done_inp = _poll_until_terminal(client, ij["job_id"])
    assert done_inp["status"] == "completed"
    assert done_inp["kind"] == "inpaint_slot"
    assert done_inp["result"]["render"]["is_inpaint"] is True

    proj_before = app.state.project_store.get_project("async-slot")
    renders_before = len(proj_before.pages[0].slots["s1"].renders)
    assert renders_before == 2

    # 3. Post-cancel persistence guard: slow adapter finishes without raising, but cancelled job MUST NOT mutate project.json
    bp_adapter = app.state.engine_registry.get_image_adapter("blueprint")
    orig_inpaint = bp_adapter.inpaint_panel
    entered = threading.Event()
    release = threading.Event()

    def slow_inpaint(eng: Any, req: Any, emit_event: Any = None) -> AdapterRenderResult:
        entered.set()
        assert release.wait(timeout=3.0)
        return orig_inpaint(eng, req, emit_event=emit_event)

    bp_adapter.inpaint_panel = slow_inpaint
    try:
        r_inp_cancel = client.post(
            "/api/projects/async-slot/slots/s1/inpaint",
            json={
                "engine_id": "blueprint-local",
                "mask_b64": mask_b64,
                "prompt": "cancelled edit",
                "async_mode": True,
            },
        )
        assert r_inp_cancel.status_code == 202
        c_job_id = r_inp_cancel.json()["job_id"]
        assert entered.wait(timeout=2.0)

        r_del = client.delete(f"/api/jobs/{c_job_id}")
        assert r_del.status_code == 200
        assert r_del.json()["cancelled"] is True
        release.set()

        term = _poll_until_terminal(client, c_job_id)
        assert term["status"] == "cancelled"
    finally:
        bp_adapter.inpaint_panel = orig_inpaint

    proj_after = app.state.project_store.get_project("async-slot")
    assert len(proj_after.pages[0].slots["s1"].renders) == renders_before


def test_async_cast_and_location_sheets_complete_and_cancel_guard(tmp_path: Path) -> None:
    client, app = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "async-sheets", "title": "Async Sheets"})
    client.put(
        "/api/projects/async-sheets/cast/nova",
        json={"name": "Nova Lin", "canonical_hair_lock": "silver bob"},
    )
    client.post(
        "/api/projects/async-sheets/locations",
        json={"id": "rooftop", "name": "Neon Rooftop", "visual_description": "rainy skyline"},
    )

    # 1. Async render_cast_sheet completes
    r_cast = client.post(
        "/api/projects/async-sheets/cast/nova/sheet",
        json={"generate": True, "engine_id": "blueprint-local", "async_mode": True},
    )
    assert r_cast.status_code == 202, r_cast.text
    cj = r_cast.json()
    assert cj["job_id"].startswith("cjob_")
    assert cj["profile_id"] == "nova"
    done_cast = _poll_until_terminal(client, cj["job_id"])
    assert done_cast["status"] == "completed"
    assert done_cast["kind"] == "render_cast_sheet"
    assert len(app.state.project_store.get_project("async-sheets").cast["nova"].sheet_paths) == 1

    # 2. Async render_location_sheet completes
    r_loc = client.post(
        "/api/projects/async-sheets/locations/rooftop/sheet",
        json={"engine_id": "blueprint-local", "async_mode": True},
    )
    assert r_loc.status_code == 202, r_loc.text
    lj = r_loc.json()
    assert lj["job_id"].startswith("ljob_")
    assert lj["location_id"] == "rooftop"
    done_loc = _poll_until_terminal(client, lj["job_id"])
    assert done_loc["status"] == "completed"
    assert done_loc["kind"] == "render_location_sheet"
    assert len(app.state.project_store.get_project("async-sheets").locations["rooftop"].sheet_paths) == 1

    # 3. Cancel guard on cast sheet + location sheet never mutates project.json
    bp_adapter = app.state.engine_registry.get_image_adapter("blueprint")
    orig_render = bp_adapter.render_panel

    for endpoint, payload, check_fn in [
        (
            "/api/projects/async-sheets/cast/nova/sheet",
            {"generate": True, "engine_id": "blueprint-local", "async_mode": True},
            lambda p: len(p.cast["nova"].sheet_paths) == 1,
        ),
        (
            "/api/projects/async-sheets/locations/rooftop/sheet",
            {"engine_id": "blueprint-local", "async_mode": True},
            lambda p: len(p.locations["rooftop"].sheet_paths) == 1,
        ),
    ]:
        entered = threading.Event()
        release = threading.Event()

        def slow_render(
            eng: Any,
            req: Any,
            emit_event: Any = None,
            _entered: threading.Event = entered,
            _release: threading.Event = release,
        ) -> AdapterRenderResult:
            _entered.set()
            assert _release.wait(timeout=3.0)
            return orig_render(eng, req, emit_event=emit_event)

        bp_adapter.render_panel = slow_render
        try:
            r_start = client.post(endpoint, json=payload)
            assert r_start.status_code == 202
            jid = r_start.json()["job_id"]
            assert entered.wait(timeout=2.0)
            assert client.delete(f"/api/jobs/{jid}").status_code == 200
            release.set()
            term = _poll_until_terminal(client, jid)
            assert term["status"] == "cancelled"
        finally:
            bp_adapter.render_panel = orig_render

        assert check_fn(app.state.project_store.get_project("async-sheets"))


def test_render_slot_forwards_job_id_into_auto_cast_sheets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, app = _make_app_client(tmp_path)
    app.state.config_manager.upsert_engine(
        EngineConfig(
            id="mock-comfy",
            name="Mock Comfy",
            role="image",
            adapter="comfyui",
            endpoint="http://127.0.0.1:8188",
            enabled=True,
        )
    )
    client.post(
        "/api/projects",
        json={"slug": "auto-cs", "title": "Auto CS", "default_image_engine_id": "mock-comfy"},
    )
    client.put("/api/projects/auto-cs/cast/nova", json={"name": "Nova"})
    client.patch(
        "/api/projects/auto-cs/pages/1",
        json={
            "slots": {
                "s1": {
                    "character_profile_ids": ["nova"],
                    "chunks": ["Nova standing", "jacket", "medium shot", "alley"],
                }
            }
        },
    )

    seen_job_ids: list[str] = []

    class FakeComfy:
        def probe(self, eng: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=eng.id, adapter=eng.adapter, status="online", online=True, models=["qwen.safetensors"]
            )

        def render_panel(self, eng: EngineConfig, req: Any, emit_event: Any = None) -> AdapterRenderResult:
            seen_job_ids.append(req.job_id)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (40, 60, 90)).save(req.out_path, format="PNG")
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=eng.id,
                model=req.model or "qwen.safetensors",
            )

        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            return 0

    app.state.engine_registry.register_image_adapter("comfyui", FakeComfy())

    r_ren = client.post(
        "/api/projects/auto-cs/slots/s1/render",
        json={"engine_id": "mock-comfy", "job_id": "rjob_shared123", "async_mode": True},
    )
    assert r_ren.status_code == 202
    done = _poll_until_terminal(client, "rjob_shared123")
    assert done["status"] == "completed"
    # Both auto cast sheet and slot render used the shared job_id
    assert len(seen_job_ids) >= 2
    assert all(jid == "rjob_shared123" for jid in seen_job_ids)


# ---------------------------------------------------------------------------
# 3. Directive 5 & Protected Node Synchronous Preflight on Async Endpoints
# ---------------------------------------------------------------------------


def test_async_inpaint_enforces_directive5_before_protected_node_and_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Directive 5 must fail with 422 even when Protected Node is unapproved, with zero orphan masks or queued jobs."""
    client, app = _make_app_client(tmp_path)
    eng = _make_protected_engine("guarded-gpu")
    app.state.config_manager.upsert_engine(eng)
    _setup_guarded_mocks(monkeypatch, power_source="ac")

    client.post("/api/projects", json={"slug": "d5-async", "title": "D5 Async"})
    # Seed a base render on blueprint-local so slot s1 has an active render
    r_base = client.post(
        "/api/projects/d5-async/slots/s1/render",
        json={"engine_id": "blueprint-local"},
    )
    assert r_base.status_code == 200

    pdir = app.state.project_store.project_dir("d5-async")
    masks_dir = pdir / "masks"
    mgr = get_job_manager(app)

    # 1. Blank mask (< 100 active pixels) -> 422 (NOT 202 approval_needed!)
    blank_b64 = _encode_png_b64(Image.new("L", (512, 512), 0))
    r_blank = client.post(
        "/api/projects/d5-async/slots/s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": blank_b64, "async_mode": True},
    )
    assert r_blank.status_code == 422

    # 2. Small mask (< 64x64) -> 422
    small_b64 = _encode_png_b64(Image.new("L", (32, 32), 255))
    r_small = client.post(
        "/api/projects/d5-async/slots/s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": small_b64, "async_mode": True},
    )
    assert r_small.status_code == 422

    # 3. Unaligned mask (100x100 with auto_align=False) -> 422
    unaligned_b64 = _encode_png_b64(Image.new("L", (100, 100), 255))
    r_unaligned = client.post(
        "/api/projects/d5-async/slots/s1/inpaint",
        json={
            "engine_id": eng.id,
            "mask_b64": unaligned_b64,
            "auto_align": False,
            "async_mode": True,
        },
    )
    assert r_unaligned.status_code == 422

    assert not masks_dir.exists() or list(masks_dir.iterdir()) == []
    with mgr._lock:
        assert len(mgr._jobs) == 0

    # 4. Valid mask when Protected Node is unapproved -> 202 approval_needed (no job queued!)
    valid_im = Image.new("L", (512, 512), 0)
    for x in range(100, 200):
        for y in range(100, 200):
            valid_im.putpixel((x, y), 255)
    valid_b64 = _encode_png_b64(valid_im)

    r_202 = client.post(
        "/api/projects/d5-async/slots/s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": valid_b64, "async_mode": True},
    )
    assert r_202.status_code == 202
    assert r_202.json()["status"] == "approval_needed"
    assert r_202.json()["approval_needed"] is True
    assert not masks_dir.exists() or list(masks_dir.iterdir()) == []
    with mgr._lock:
        assert len(mgr._jobs) == 0

    # 5. Valid mask when approved but on battery power -> 409 headroom error (no job queued!)
    client.post(f"/api/engines/{eng.id}/approval", json={"scope": "window", "duration_minutes": 30})
    _setup_guarded_mocks(monkeypatch, power_source="battery")
    r_409 = client.post(
        "/api/projects/d5-async/slots/s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": valid_b64, "async_mode": True},
    )
    assert r_409.status_code == 409
    assert not masks_dir.exists() or list(masks_dir.iterdir()) == []
    with mgr._lock:
        assert len(mgr._jobs) == 0


def test_async_cast_and_location_sheets_preflight_protected_node_before_queuing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, app = _make_app_client(tmp_path)
    eng = _make_protected_engine("guarded-gpu")
    app.state.config_manager.upsert_engine(eng)
    _setup_guarded_mocks(monkeypatch, power_source="ac")

    client.post("/api/projects", json={"slug": "pn-sheets", "title": "PN Sheets"})
    client.put("/api/projects/pn-sheets/cast/nova", json={"name": "Nova"})
    client.post("/api/projects/pn-sheets/locations", json={"id": "dock", "name": "Canal Dock"})
    mgr = get_job_manager(app)

    # Unapproved -> synchronous 202 approval_needed without queuing
    for endpoint, payload in [
        (
            "/api/projects/pn-sheets/cast/nova/sheet",
            {"generate": True, "engine_id": eng.id, "async_mode": True},
        ),
        (
            "/api/projects/pn-sheets/locations/dock/sheet",
            {"engine_id": eng.id, "async_mode": True},
        ),
    ]:
        r_202 = client.post(endpoint, json=payload)
        assert r_202.status_code == 202
        assert r_202.json()["status"] == "approval_needed"
        assert r_202.json()["approval_needed"] is True
        with mgr._lock:
            assert len(mgr._jobs) == 0

    # Approved, but battery power -> synchronous 409 headroom error without queuing
    client.post(f"/api/engines/{eng.id}/approval", json={"scope": "window", "duration_minutes": 30})
    _setup_guarded_mocks(monkeypatch, power_source="battery")
    for endpoint, payload in [
        (
            "/api/projects/pn-sheets/cast/nova/sheet",
            {"generate": True, "engine_id": eng.id, "async_mode": True},
        ),
        (
            "/api/projects/pn-sheets/locations/dock/sheet",
            {"engine_id": eng.id, "async_mode": True},
        ),
    ]:
        r_409 = client.post(endpoint, json=payload)
        assert r_409.status_code == 409
        with mgr._lock:
            assert len(mgr._jobs) == 0

    # Video model rejected synchronously -> 400
    _setup_guarded_mocks(monkeypatch, power_source="ac")
    r_vid_cast = client.post(
        "/api/projects/pn-sheets/cast/nova/sheet",
        json={"generate": True, "engine_id": eng.id, "model": "wan_2.1_t2v.ckpt", "async_mode": True},
    )
    assert r_vid_cast.status_code == 400
    r_vid_loc = client.post(
        "/api/projects/pn-sheets/locations/dock/sheet",
        json={"engine_id": eng.id, "model": "wan_2.1_t2v.ckpt", "async_mode": True},
    )
    assert r_vid_loc.status_code == 400
    with mgr._lock:
        assert len(mgr._jobs) == 0


def test_render_cancelled_error_propagates_in_render_service_without_mutating_project(
    tmp_path: Path,
) -> None:
    """Direct RenderService guard ensures pre-set cancel_event stops persistence cleanly."""
    client, app = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "direct-cancel", "title": "Direct Cancel"})
    client.put("/api/projects/direct-cancel/cast/nova", json={"name": "Nova"})
    client.post("/api/projects/direct-cancel/locations", json={"id": "dock", "name": "Dock"})

    svc = app.state.render_service
    ev = threading.Event()
    ev.set()

    with pytest.raises(RenderCancelledError):
        svc.render_cast_sheet("direct-cancel", "nova", engine_id="blueprint-local", cancel_event=ev)
    with pytest.raises(RenderCancelledError):
        svc.render_location_sheet("direct-cancel", "dock", engine_id="blueprint-local", cancel_event=ev)

    proj = app.state.project_store.get_project("direct-cancel")
    assert proj.cast["nova"].sheet_paths == []
    assert proj.locations["dock"].sheet_paths == []
