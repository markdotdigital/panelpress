from __future__ import annotations

import base64
import importlib.util
import io
import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters import drawthings_client
from panelpress.adapters.base import AdapterInpaintRequest, EngineProbeResult
from panelpress.app import create_app
from panelpress.approval_gate import (
    AgentBoundaryError,
    ProtectedNodeGate,
    clear_headroom_cache,
    expected_model_footprint_gb,
    probe_node_headroom,
)
from panelpress.config import ConfigManager
from panelpress.models import (
    DeviceLimits,
    EngineConfig,
    GuardPolicy,
)

_HEADROOM_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "node_headroom_service.py"
_HEADROOM_SPEC = importlib.util.spec_from_file_location("node_headroom_service", _HEADROOM_SCRIPT_PATH)
assert _HEADROOM_SPEC is not None and _HEADROOM_SPEC.loader is not None
node_headroom_service = importlib.util.module_from_spec(_HEADROOM_SPEC)
_HEADROOM_SPEC.loader.exec_module(node_headroom_service)


def _make_protected_engine(
    engine_id: str = "workstation-dt",
    headroom_url: str | None = "http://workstation.local:7862/status",
    require_human_approval: bool = True,
) -> EngineConfig:
    return EngineConfig(
        id=engine_id,
        name="Protected Workstation",
        role="image",
        adapter="draw_things_grpc",
        endpoint="workstation.local:7859",
        enabled=True,
        device_limits=DeviceLimits(
            downscale_qwen=True,
        ),
        guard_policy=GuardPolicy(
            headroom_url=headroom_url,
            require_human_approval=require_human_approval,
            require_ac=True,
            require_lid_open=True,
            min_free_gb=12.0,
            safety_margin_gb=6.0,
            reject_large_llm_gb=8.0,
            max_window_minutes=1440,
            default_panel_ttl_minutes=30,
            default_batch_ttl_minutes=240,
            default_window_ttl_minutes=60,
        ),
    )


def _create_app_client(tmp_path: Path) -> tuple[TestClient, object]:
    app = create_app(
        config_path=tmp_path / "panelpress.yaml",
        local_config_path=tmp_path / "panelpress.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app), app


@pytest.fixture(autouse=True)
def _clean_caches():
    clear_headroom_cache()
    drawthings_client.clear_drawthings_wedged("workstation-dt")
    yield
    clear_headroom_cache()
    drawthings_client.clear_drawthings_wedged("workstation-dt")


# ---------------------------------------------------------------------------
# 1. Node Headroom Daemon Parsing & Status Collection + URL Normalization
# ---------------------------------------------------------------------------


def test_headroom_daemon_parsers_and_url_normalization(monkeypatch):
    mp = node_headroom_service.parse_memory_pressure(
        "The system has 68719476736 (4194304 pages with a page size of 16384).\n"
        "System-wide memory free percentage: 64%\n"
    )
    assert mp["total_ram_gb"] == pytest.approx(64.0, abs=0.1)
    assert mp["memory_free_pct"] == 64
    assert mp["memory_available_gb"] == pytest.approx(40.96, abs=0.1)

    vm_txt = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                             50000.\n"
        "Pages inactive:                         40000.\n"
        "Pages speculative:                      10000.\n"
        "Pages wired down:                       20000.\n"
    )
    vm = node_headroom_service.parse_vm_stat(vm_txt)
    expected_reclaim_gb = round((100000 * 16384) / (1024**3), 2)
    assert vm["reclaimable_gb"] == pytest.approx(expected_reclaim_gb, abs=0.02)

    assert node_headroom_service.parse_pmset_batt(
        "Now drawing from 'AC Power'\n -InternalBattery-0 100%; charged"
    ) == {"power_source": "ac", "battery_pct": 100}
    assert node_headroom_service.parse_lid_closed('    "AppleClamshellState" = Yes') is True

    monkeypatch.setattr(
        node_headroom_service,
        "_run_cmd",
        lambda args, timeout=2.0: (
            vm_txt
            if args[0] == "vm_stat"
            else (
                "The system has 68719476736.\nSystem-wide memory free percentage: 68%"
                if args[0] == "memory_pressure"
                else (
                    "Now drawing from 'AC Power'\n -InternalBattery-0 99%"
                    if args[0] == "pmset"
                    else ('    "AppleClamshellState" = No' if args[0] == "ioreg" else "68719476736")
                )
            )
        ),
    )
    monkeypatch.setattr(
        node_headroom_service,
        "_probe_tcp_open",
        lambda host, port, timeout=0.4: port == 7859,
    )
    monkeypatch.setattr(
        node_headroom_service,
        "probe_lmstudio_loaded_models",
        lambda timeout=0.6: [],
    )
    status = node_headroom_service.collect_node_headroom_status()
    assert status["ok"] is True
    assert status["memory_free_pct"] == 68
    assert status["power_source"] == "ac"
    assert status["lid_closed"] is False
    assert status["drawthings_port_open"] is True
    assert status["drawthings_running"] is True

    # Regression #2a: probe_node_headroom MUST NOT produce /status/status
    requested_urls = []

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"ok": True, "power_source": "ac", "memory_available_gb": 48.0}).encode()

    def fake_urlopen(req, timeout=1.0):
        requested_urls.append(req.full_url)
        return _FakeResp()

    monkeypatch.setattr("panelpress.approval_gate.urllib.request.urlopen", fake_urlopen)
    r1 = probe_node_headroom("http://workstation.local:7862/status", force_refresh=True)
    r2 = probe_node_headroom("http://workstation.local:7862", force_refresh=True)
    r3 = probe_node_headroom("http://workstation.local:7862/health", force_refresh=True)
    assert r1["reachable"] is True and r2["reachable"] is True and r3["reachable"] is True
    assert requested_urls == [
        "http://workstation.local:7862/status",
        "http://workstation.local:7862/status",
        "http://workstation.local:7862/health",
    ]

    # Regression: clear_headroom_cache("http://host:port") clears normalized ".../status" key
    r_cached = probe_node_headroom("http://workstation.local:7862/status", force_refresh=False)
    assert r_cached["reachable"] is True
    assert len(requested_urls) == 3
    clear_headroom_cache("http://workstation.local:7862")
    r_after_clear = probe_node_headroom("http://workstation.local:7862/status", force_refresh=False)
    assert r_after_clear["reachable"] is True
    assert len(requested_urls) == 4


# ---------------------------------------------------------------------------
# 2. ProtectedNodeGate 7 Fail-Closed Gates + Probe force_refresh Regression
# ---------------------------------------------------------------------------


def test_protected_node_gate_seven_fail_closed_checks_and_probe_refresh(monkeypatch, tmp_path):
    gate = ProtectedNodeGate()
    eng = _make_protected_engine()

    unprotected = EngineConfig(
        id="local", name="Local", role="image", adapter="blueprint", enabled=True
    )
    assert gate.evaluate_node_eligibility(unprotected).eligible is True

    # Gate 1: Wedged engine fails closed
    res_wedged = gate.evaluate_node_eligibility(
        eng,
        headroom={
            "reachable": True,
            "power_source": "ac",
            "lid_closed": False,
            "memory_available_gb": 40.0,
            "lmstudio_loaded_models": [],
        },
        wedged_state={"wedged": True, "reason": "stalled mid-render"},
    )
    assert res_wedged.eligible is False and "stalled" in res_wedged.reason.lower()

    # Gate 2: API Offline fails closed
    res_offline = gate.evaluate_node_eligibility(
        eng,
        probe_result=EngineProbeResult(
            engine_id=eng.id, adapter=eng.adapter, status="offline", online=False
        ),
        headroom={
            "reachable": True,
            "power_source": "ac",
            "lid_closed": False,
            "memory_available_gb": 40.0,
            "lmstudio_loaded_models": [],
        },
    )
    assert res_offline.eligible is False and "offline" in res_offline.reason.lower()

    # Gate 3: Missing headroom_url / unreachable fails closed
    no_url = _make_protected_engine(headroom_url=None)
    res_nourl = gate.evaluate_node_eligibility(no_url)
    assert res_nourl.eligible is False and "unreachable" in res_nourl.reason.lower()

    # Gate 4: Battery power -> ineligible
    res_batt = gate.evaluate_node_eligibility(
        eng,
        headroom={
            "reachable": True,
            "power_source": "battery",
            "lid_closed": False,
            "memory_available_gb": 40.0,
            "lmstudio_loaded_models": [],
        },
    )
    assert res_batt.eligible is False and "ac power" in res_batt.reason.lower()

    # Gate 5: Clamshell lid closed -> ineligible
    res_lid = gate.evaluate_node_eligibility(
        eng,
        headroom={
            "reachable": True,
            "power_source": "ac",
            "lid_closed": True,
            "memory_available_gb": 40.0,
            "lmstudio_loaded_models": [],
        },
    )
    assert res_lid.eligible is False and "lid is closed" in res_lid.reason.lower()

    # Gate 6: Resident large LM Studio model -> ineligible
    res_lms = gate.evaluate_node_eligibility(
        eng,
        model_name="nova_anime_xl.ckpt",
        headroom={
            "reachable": True,
            "power_source": "ac",
            "lid_closed": False,
            "memory_available_gb": 40.0,
            "lmstudio_loaded_models": [{"id": "qwen3-32b", "size_gb": 20.0}],
        },
    )
    assert res_lms.eligible is False and "lm studio" in res_lms.reason.lower()

    # Gate 7: Insufficient free RAM vs model footprint + safety margin -> ineligible
    assert expected_model_footprint_gb("qwen_image_2.1_q8p.ckpt") >= 10.0
    res_ram = gate.evaluate_node_eligibility(
        eng,
        model_name="qwen_image_2.1_q8p.ckpt",
        headroom={
            "reachable": True,
            "power_source": "ac",
            "lid_closed": False,
            "memory_available_gb": 13.0,
            "lmstudio_loaded_models": [],
        },
    )
    assert res_ram.eligible is False and "low memory headroom" in res_ram.reason.lower()

    # Regression #2b: POST /api/engines/{id}/probe passes force_refresh=True to bypass 3s cache
    client, app = _create_app_client(tmp_path)
    app.state.config_manager.upsert_engine(eng)
    force_refresh_flags = []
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

    def fake_probe_headroom(url, timeout=0.9, force_refresh=False):
        force_refresh_flags.append(force_refresh)
        return {
            "reachable": True,
            "url": url,
            "power_source": "ac" if len(force_refresh_flags) == 1 else "battery",
            "lid_closed": False,
            "memory_available_gb": 48.0,
            "lmstudio_loaded_models": [],
        }

    monkeypatch.setattr("panelpress.approval_gate.probe_node_headroom", fake_probe_headroom)
    pr1 = client.post(f"/api/engines/{eng.id}/probe")
    pr2 = client.post(f"/api/engines/{eng.id}/probe")
    assert pr1.status_code == 200 and pr2.status_code == 200
    assert force_refresh_flags == [True, True]
    assert pr2.json()["probe"]["headroom"]["eligible"] is False


# ---------------------------------------------------------------------------
# 3. Approval Scopes, Cumulative 1440m Cap, Agent 403 Boundary & 422 Harmonization
# ---------------------------------------------------------------------------


def test_approval_agent_boundary_403_window_cap_and_422_patch(tmp_path):
    client, app = _create_app_client(tmp_path)
    cfg_mgr: ConfigManager = app.state.config_manager
    eng = _make_protected_engine()
    cfg_mgr.upsert_engine(eng)

    for case_kwargs in (
        {"headers": {"X-Showrunner-Tool": "1"}},
        {"headers": {"X-Agent-Caller": "true"}},
        {"json": {"scope": "panel", "panel_id": "p001_s1", "source": "agent"}},
        {"json": {"scope": "panel", "panel_id": "p001_s1", "from_tool": True}},
        {"json": {"scope": "panel", "panel_id": "p001_s1", "human_confirmed": False}},
    ):
        r = client.post(
            f"/api/engines/{eng.id}/approval",
            **({"json": {"scope": "panel", "panel_id": "p001_s1"}} | case_kwargs),
        )
        assert r.status_code == 403

    d = client.delete(
        f"/api/engines/{eng.id}/approval",
        headers={"X-Agent-Caller": "1"},
    )
    assert d.status_code == 403

    gate: ProtectedNodeGate = app.state.engine_registry.approval_gate
    assert not gate.is_approved(eng, panel_id="p001_s1")

    # Cumulative window grant caps at 1440m
    w1 = client.post(
        f"/api/engines/{eng.id}/approval",
        json={"scope": "window", "duration_minutes": 900},
    )
    assert w1.status_code == 200
    w2 = client.post(
        f"/api/engines/{eng.id}/approval",
        json={"scope": "window", "duration_minutes": 900, "action": "extend"},
    )
    assert w2.status_code == 200
    assert w2.json()["approval"]["scope"] == "window"
    assert w2.json()["approval"]["seconds_remaining"] <= 1440 * 60 + 5

    # Panel lease after window resets expiry to 30m panel lease
    p1 = client.post(
        f"/api/engines/{eng.id}/approval",
        json={"scope": "panel", "panel_id": "p001_s1"},
    )
    assert p1.status_code == 200
    assert p1.json()["approval"]["scope"] == "panel"
    assert p1.json()["approval"]["panel_id"] == "p001_s1"
    assert p1.json()["approval"]["seconds_remaining"] <= 30 * 60 + 5

    # PATCH /api/engines/{id} validation error returns 422 with list detail
    bad_patch = client.patch(
        f"/api/engines/{eng.id}",
        json={"npu_cap_pct": "not-an-integer"},
    )
    assert bad_patch.status_code == 422
    assert isinstance(bad_patch.json()["detail"], list)


# ---------------------------------------------------------------------------
# 4. Live Revocation (<=50ms Stream Abort & HTTP 409 Mid-Flight Cancellation)
# ---------------------------------------------------------------------------


def test_live_revocation_aborts_streams_within_50ms_and_returns_409(monkeypatch, tmp_path):
    gate = ProtectedNodeGate()
    eng = _make_protected_engine()
    gate.grant_approval(eng, scope="panel", panel_id="p001_s1")
    assert gate.is_approved(eng, panel_id="p001_s1")

    called = [0]
    ev = threading.Event()
    monkeypatch.setattr(
        "panelpress.adapters.drawthings_grpc.cancel_active_grpc_streams_for_host",
        lambda host_id: (called.__setitem__(0, called[0] + 1) or 1),
    )

    with gate.render_cancel_scope(eng.id, ev) as eff_ev:
        assert not eff_ev.is_set()
        t0 = time.monotonic()
        rev = gate.revoke_approval(eng.id)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert rev.cancelled_streams == 1
        assert eff_ev.is_set()
        assert elapsed_ms < 50.0
        assert called[0] == 1

    assert not gate.is_approved(eng, panel_id="p001_s1")

    # Regression #4: Mid-flight cancel raises RenderCancelledError -> HTTP 409 (never 500!)
    client, app = _create_app_client(tmp_path)
    app.state.config_manager.upsert_engine(eng)
    client.post("/api/projects", json={"slug": "demo-abort", "title": "Demo Abort", "num_pages": 1})
    monkeypatch.setattr(
        "panelpress.approval_gate.probe_node_headroom",
        lambda url, **_kw: {
            "reachable": True,
            "url": url,
            "power_source": "ac",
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
    client.post(f"/api/engines/{eng.id}/approval", json={"scope": "window", "duration_minutes": 60})
    monkeypatch.setattr(
        drawthings_client,
        "generate_on_drawthings",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("Protected Workstation render cancelled.")),
    )
    r_abort = client.post(
        "/api/projects/demo-abort/slots/s1/render",
        json={"engine_id": eng.id},
    )
    assert r_abort.status_code == 409
    assert "cancelled" in r_abort.json()["detail"].lower()


# ---------------------------------------------------------------------------
# 5. Render/Inpaint APIs + HTTP 202 + 404 Unknown Engine + Directive 5 Fail-Fast 422
# ---------------------------------------------------------------------------


def test_render_and_inpaint_api_202_400_404_409_and_directive5_422(monkeypatch, tmp_path):
    client, app = _create_app_client(tmp_path)
    cfg_mgr: ConfigManager = app.state.config_manager
    eng = _make_protected_engine()
    cfg_mgr.upsert_engine(eng)

    c_resp = client.post(
        "/api/projects",
        json={"slug": "demo-gate", "title": "Demo Gate", "num_pages": 2, "engine_id": eng.id},
    )
    assert c_resp.status_code == 201
    p2_resp = client.post("/api/projects/demo-gate/pages/2", json={})
    assert p2_resp.status_code in (200, 201)

    # Regression #3: Unknown engine_id returns HTTP 404 Not Found (never 409)
    r_unknown = client.post(
        "/api/projects/demo-gate/slots/s1/render?page_number=1",
        json={"engine_id": "nonexistent-engine"},
    )
    assert r_unknown.status_code == 404

    monkeypatch.setattr(
        "panelpress.approval_gate.probe_node_headroom",
        lambda url, **_kw: {
            "reachable": True,
            "url": url,
            "power_source": "ac",
            "battery_pct": 100,
            "lid_closed": False,
            "total_ram_gb": 64.0,
            "memory_free_pct": 70,
            "memory_available_gb": 48.0,
            "lmstudio_loaded_models": [],
            "lmstudio_loaded": False,
            "drawthings_running": True,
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
            active_model="nova_anime_xl_v10.ckpt",
            models=["nova_anime_xl_v10.ckpt"],
            inventory={
                "models": [{"file": "nova_anime_xl_v10.ckpt", "version": "sdxl_base_v0.9"}],
                "files": ["nova_anime_xl_v10.ckpt"],
            },
        ),
    )

    # Ambiguous slot `s1` on 2-page project -> HTTP 400
    r_ambig = client.post("/api/projects/demo-gate/slots/s1/render", json={})
    assert r_ambig.status_code == 400

    # Protected node without approval -> HTTP 202 + approval_needed
    r_need = client.post(
        "/api/projects/demo-gate/slots/s1/render?page_number=1",
        json={"engine_id": eng.id},
    )
    assert r_need.status_code == 202
    assert r_need.json()["approval_needed"] is True
    assert r_need.json()["engine_id"] == eng.id

    # Grant human panel approval -> render succeeds & generates 512 audit crop
    client.post(
        f"/api/engines/{eng.id}/approval",
        json={"scope": "panel", "panel_id": "p1_s1"},
    )

    def fake_render(prompt, out_path, **kw):
        im = Image.new("RGB", (640, 640), (30, 80, 140))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path, format="PNG")
        return Path(out_path)

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings", fake_render)
    r_ok = client.post(
        "/api/projects/demo-gate/slots/p1_s1/render",
        json={"engine_id": eng.id},
    )
    assert r_ok.status_code == 200, r_ok.text
    body = r_ok.json()
    assert body["render"]["crop_512_path"]
    assert (
        app.state.project_store.project_dir("demo-gate") / body["render"]["crop_512_path"]
    ).is_file()

    # Revoke approval -> test Directive 5 fail-fast 422 BEFORE approval gate (must NOT return 202!)
    client.delete(f"/api/engines/{eng.id}/approval")

    tiny_buf = io.BytesIO()
    tiny_im = Image.new("L", (640, 640), 0)
    for x in range(5):
        for y in range(5):
            tiny_im.putpixel((x, y), 255)
    tiny_im.save(tiny_buf, format="PNG")
    tiny_b64 = base64.b64encode(tiny_buf.getvalue()).decode()

    r_422_tiny = client.post(
        "/api/projects/demo-gate/slots/p1_s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": tiny_b64, "prompt": "fix eyes"},
    )
    assert r_422_tiny.status_code == 422

    rgba_buf = io.BytesIO()
    rgba_im = Image.new("RGBA", (640, 640), (0, 0, 0, 0))
    for x in range(100, 160):
        for y in range(100, 160):
            rgba_im.putpixel((x, y), (255, 255, 255, 0))
    rgba_im.save(rgba_buf, format="PNG")
    rgba_b64 = base64.b64encode(rgba_buf.getvalue()).decode()

    r_422_rgba = client.post(
        "/api/projects/demo-gate/slots/p1_s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": rgba_b64, "prompt": "fix eyes"},
    )
    assert r_422_rgba.status_code == 422

    # Lock slot -> HTTP 409 without override_locked=True
    client.post("/api/projects/demo-gate/slots/p1_s1/lock", json={"locked": True})
    r_locked = client.post(
        "/api/projects/demo-gate/slots/p1_s1/render",
        json={"engine_id": eng.id},
    )
    assert r_locked.status_code == 409


def test_headroom_cache_fail_closed_eviction_and_flip_under_3s(monkeypatch, tmp_path):
    """Regression #5: Immediate 409 when headroom flips to battery/unreachable < 3s after healthy probe."""
    client, app = _create_app_client(tmp_path)
    eng = _make_protected_engine()
    app.state.config_manager.upsert_engine(eng)
    client.post("/api/projects", json={"slug": "flip-3s", "title": "Flip 3s", "num_pages": 1})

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

    state = {"mode": "healthy"}

    class _FakeResp:
        status = 200

        def __init__(self, payload):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self._payload).encode()

    def fake_urlopen(req, timeout=1.0):
        if state["mode"] == "unreachable":
            raise OSError("connection refused")
        return _FakeResp(
            {
                "ok": True,
                "power_source": "ac" if state["mode"] == "healthy" else "battery",
                "lid_closed": False,
                "memory_available_gb": 48.0,
                "lmstudio_loaded_models": [],
            }
        )

    monkeypatch.setattr("panelpress.approval_gate.urllib.request.urlopen", fake_urlopen)

    # 1. Healthy probe populates 3s headroom cache
    pr = client.post(f"/api/engines/{eng.id}/probe")
    assert pr.status_code == 200 and pr.json()["probe"]["headroom"]["eligible"] is True

    # 2. Grant human window approval
    gr = client.post(
        f"/api/engines/{eng.id}/approval",
        json={"scope": "window", "duration_minutes": 60},
    )
    assert gr.status_code == 200

    # 3. Immediately flip to battery (< 3s) -> render MUST fail closed with 409
    state["mode"] = "battery"
    r_batt = client.post("/api/projects/flip-3s/slots/s1/render", json={"engine_id": eng.id})
    assert r_batt.status_code == 409
    assert "ac power" in r_batt.json()["detail"].lower()

    # 4. Restore healthy, re-cache, then fail unreachable -> cache entry MUST be evicted & render returns 409
    state["mode"] = "healthy"
    assert probe_node_headroom(eng.guard_policy.headroom_url, force_refresh=True)["reachable"] is True
    state["mode"] = "unreachable"
    r_down = client.post("/api/projects/flip-3s/slots/s1/render", json={"engine_id": eng.id})
    assert r_down.status_code == 409
    # Cached read WITHOUT force_refresh must also see reachable=False (stale entry evicted!)
    cached_after = probe_node_headroom(eng.guard_policy.headroom_url, force_refresh=False)
    assert cached_after["reachable"] is False


def test_probe_node_headroom_single_transient_timeout_retry_and_fail_closed(monkeypatch):
    """Fix 3: Recover from a single transient timeout while failing closed & evicting cache < 3s on persistent timeout."""
    import urllib.error

    url = "http://workstation.local:7862/status"

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {
                    "ok": True,
                    "power_source": "ac",
                    "lid_closed": False,
                    "memory_available_gb": 48.0,
                    "lmstudio_loaded_models": [],
                }
            ).encode()

    # Case A1: Direct TimeoutError recovers on attempt 2
    attempts = [0]

    def fake_urlopen_timeout_once(req, timeout=1.1):
        attempts[0] += 1
        if attempts[0] == 1:
            raise TimeoutError("timed out")
        return _FakeResp()

    monkeypatch.setattr("panelpress.approval_gate.urllib.request.urlopen", fake_urlopen_timeout_once)
    res_ok = probe_node_headroom(url, force_refresh=True)
    assert res_ok["reachable"] is True
    assert attempts[0] == 2

    # Case A2: URLError wrapping socket.timeout recovers on attempt 2
    clear_headroom_cache()
    attempts_url = [0]

    def fake_urlopen_urlerror_once(req, timeout=1.1):
        attempts_url[0] += 1
        if attempts_url[0] == 1:
            raise urllib.error.URLError(TimeoutError("timed out"))
        return _FakeResp()

    monkeypatch.setattr("panelpress.approval_gate.urllib.request.urlopen", fake_urlopen_urlerror_once)
    res_ok2 = probe_node_headroom(url, force_refresh=True)
    assert res_ok2["reachable"] is True
    assert attempts_url[0] == 2

    # Case B: Persistent timeouts fail closed, evict warm cache, and stay < 3s
    attempts_fail = [0]

    def fake_urlopen_always_timeout(req, timeout=1.1):
        attempts_fail[0] += 1
        raise TimeoutError("timed out")

    monkeypatch.setattr("panelpress.approval_gate.urllib.request.urlopen", fake_urlopen_always_timeout)
    t0 = time.monotonic()
    res_fail = probe_node_headroom(url, force_refresh=True)
    elapsed = time.monotonic() - t0
    assert res_fail["reachable"] is False
    assert attempts_fail[0] == 2
    assert elapsed < 3.0

    # Warm cache was evicted: force_refresh=False must NOT serve stale reachable=True
    res_after = probe_node_headroom(url, force_refresh=False)
    assert res_after["reachable"] is False
    assert attempts_fail[0] == 4



# ---------------------------------------------------------------------------
# 6. Qwen Full-Res Image.composite Background Preservation
# ---------------------------------------------------------------------------


def test_qwen_inpaint_fullres_composite_preserves_unmasked_pixels(monkeypatch, tmp_path):
    eng = _make_protected_engine()
    adapter = drawthings_client.DrawThingsGrpcAdapter()

    init_p = tmp_path / "full_panel.png"
    mask_p = tmp_path / "hand_mask.png"
    out_p = tmp_path / "composited_out.png"

    bg_arr = np.zeros((1024, 1024, 3), dtype=np.uint8)
    bg_arr[:, :, 0] = 17
    bg_arr[:, :, 1] = 113
    bg_arr[:, :, 2] = 211
    Image.fromarray(bg_arr, mode="RGB").save(init_p)

    m_im = Image.new("L", (1024, 1024), 0)
    for x in range(400, 624):
        for y in range(400, 624):
            m_im.putpixel((x, y), 255)
    m_im.save(mask_p)

    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda e, **_kw: MagicMock(
            inventory={
                "models": [{"file": "qwen_image_2.1_turbo_q8p.ckpt", "version": "qwen_image"}],
                "files": ["qwen_image_2.1_turbo_q8p.ckpt"],
            }
        ),
    )

    def fake_gen_downscaled(*, width, height, out_path, **_kw):
        assert (width * height) < (1024 * 1024)
        Image.new("RGB", (width, height), (250, 10, 10)).save(out_path, format="PNG")
        return {"path": str(out_path), "elapsed_sec": 0.1}

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings_grpc", fake_gen_downscaled)

    res = adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="job_qwen_comp",
            project_slug="demo-comp",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_qwen_comp",
            chunks=("1girl", "", "", ""),
            init_image_path=init_p,
            mask_path=mask_p,
            prompt="fix fingers",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            width=1024,
            height=1024,
            out_path=out_p,
            is_masked=True,
        ),
    )
    assert res.image_path.is_file()
    with Image.open(res.image_path) as out_im:
        assert out_im.size == (1024, 1024)
        out_arr = np.asarray(out_im.convert("RGB"))
        assert tuple(int(c) for c in out_arr[50, 50]) == (17, 113, 211)
        assert out_arr[512, 512, 0] > 200


def test_palette_transparency_mask_422_and_no_orphan_mask_on_gate_reject(monkeypatch, tmp_path):
    """
    Regressions for Challenger #4 & Reviewer #2:
    1. Palette PNG (`mode="P"`) with `info["transparency"]` pointing to a white
       palette index must convert to RGBA and fail Directive 5 (`422`), NOT read
       palette RGB luminance.
    2. Masked `/inpaint` returning `202` (`ApprovalRequiredError`) or `409`
       (`HeadroomIneligibleError`) must leave zero orphan mask PNGs in `pdir/masks/`.
    """
    client, app = _create_app_client(tmp_path)
    eng = _make_protected_engine()
    app.state.config_manager.upsert_engine(eng)
    client.post(
        "/api/projects",
        json={"slug": "mask-clean", "title": "Mask Clean", "num_pages": 1, "engine_id": eng.id},
    )

    state = {"power": "ac"}
    monkeypatch.setattr(
        "panelpress.approval_gate.probe_node_headroom",
        lambda url, **_kw: {
            "reachable": True,
            "url": url,
            "power_source": state["power"],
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

    def fake_render(prompt, out_path, **kw):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 640), (30, 80, 140)).save(out_path, format="PNG")
        return Path(out_path)

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings", fake_render)
    client.post(f"/api/engines/{eng.id}/approval", json={"scope": "window", "duration_minutes": 60})
    r_base = client.post("/api/projects/mask-clean/slots/s1/render", json={"engine_id": eng.id})
    assert r_base.status_code == 200
    client.delete(f"/api/engines/{eng.id}/approval")

    pdir = app.state.project_store.project_dir("mask-clean")
    masks_dir = pdir / "masks"

    # 1. Mode="P" palette PNG with transparency=0 and white palette index 0 -> 422
    pal_im = Image.new("P", (640, 640), 0)
    pal_im.putpalette([255, 255, 255, 0, 0, 0] + [0] * (256 * 3 - 6))
    pal_buf = io.BytesIO()
    pal_im.save(pal_buf, format="PNG", transparency=0)
    pal_b64 = base64.b64encode(pal_buf.getvalue()).decode()

    r_pal = client.post(
        "/api/projects/mask-clean/slots/p1_s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": pal_b64, "prompt": "fix eyes"},
    )
    assert r_pal.status_code == 422
    assert not masks_dir.exists() or list(masks_dir.iterdir()) == []

    # 2. Valid mask when Protected Node returns 202 (ApprovalRequiredError) -> zero orphan masks
    valid_im = Image.new("L", (640, 640), 0)
    for x in range(100, 140):
        for y in range(100, 140):
            valid_im.putpixel((x, y), 255)
    valid_buf = io.BytesIO()
    valid_im.save(valid_buf, format="PNG")
    valid_b64 = base64.b64encode(valid_buf.getvalue()).decode()

    r_202 = client.post(
        "/api/projects/mask-clean/slots/p1_s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": valid_b64, "prompt": "fix eyes"},
    )
    assert r_202.status_code == 202
    assert not masks_dir.exists() or list(masks_dir.iterdir()) == []

    # 3. Valid mask when Protected Node returns 409 (HeadroomIneligibleError) -> zero orphan masks
    client.post(f"/api/engines/{eng.id}/approval", json={"scope": "window", "duration_minutes": 60})
    state["power"] = "battery"
    r_409 = client.post(
        "/api/projects/mask-clean/slots/p1_s1/inpaint",
        json={"engine_id": eng.id, "mask_b64": valid_b64, "prompt": "fix eyes"},
    )
    assert r_409.status_code == 409
    assert not masks_dir.exists() or list(masks_dir.iterdir()) == []


def test_engine_registry_active_render_tracking_and_api_exposure(monkeypatch, tmp_path):
    """Track 1B: EngineRegistry tracks in-flight renders cleanly and exposes active_render in /api/engines and /api/health."""
    client, app = _create_app_client(tmp_path)
    reg = app.state.engine_registry

    reg.set_active_render(
        "mac-drawthings",
        {
            "job_id": "job_1",
            "project_slug": "demo",
            "page_number": 2,
            "slot_id": "s3",
            "panel_id": "p2_s3",
            "model": "qwen.ckpt",
            "kind": "render",
        },
    )
    snap = reg.get_active_render("mac-drawthings")
    assert snap is not None
    assert snap["job_id"] == "job_1"
    assert snap["panel_id"] == "p2_s3"
    assert snap["elapsed_sec"] >= 0.0

    # Mismatched job_id must not clear a newer job
    reg.clear_active_render("mac-drawthings", job_id="other_job")
    assert reg.get_active_render("mac-drawthings") is not None
    reg.clear_active_render("mac-drawthings", job_id="job_1")
    assert reg.get_active_render("mac-drawthings") is None

    eng = _make_protected_engine()
    app.state.config_manager.upsert_engine(eng)
    client.post(
        "/api/projects",
        json={"slug": "busy-track", "title": "Busy Track", "num_pages": 1, "engine_id": eng.id},
    )
    monkeypatch.setattr(
        "panelpress.approval_gate.probe_node_headroom",
        lambda url, **_kw: {
            "reachable": True,
            "url": url,
            "power_source": "ac",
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

    entered = threading.Event()
    release = threading.Event()
    seen_during_flight: dict[str, object] = {}

    def slow_render(prompt, out_path, **kw):
        entered.set()
        assert release.wait(timeout=5.0)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 640), (30, 80, 140)).save(out_path, format="PNG")
        return Path(out_path)

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings", slow_render)
    client.post(f"/api/engines/{eng.id}/approval", json={"scope": "window", "duration_minutes": 60})

    def _run_render() -> None:
        seen_during_flight["resp"] = client.post(
            "/api/projects/busy-track/slots/s1/render",
            json={"engine_id": eng.id},
        )

    t = threading.Thread(target=_run_render, daemon=True)
    t.start()
    assert entered.wait(timeout=3.0)
    try:
        engines_resp = client.get("/api/engines").json()
        eng_item = next(e for e in engines_resp["engines"] if e["id"] == eng.id)
        assert eng_item["active_render"] is not None
        assert eng_item["active_render"]["project_slug"] == "busy-track"
        assert eng_item["active_render"]["slot_id"] == "s1"

        health_resp = client.get("/api/health").json()
        health_eng = next(e for e in health_resp["engines"] if e["id"] == eng.id)
        assert health_eng["active_render"] is not None
        assert health_eng["active_render"]["panel_id"] == "p1_s1"
    finally:
        release.set()
        t.join(timeout=5.0)

    assert seen_during_flight["resp"].status_code == 200
    after_engines = client.get("/api/engines").json()
    after_item = next(e for e in after_engines["engines"] if e["id"] == eng.id)
    assert after_item["active_render"] is None

    # Failure path also clears active_render cleanly
    def failing_render(*_a, **_kw):
        raise RuntimeError("boom during render")

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings", failing_render)
    r_fail = client.post(
        "/api/projects/busy-track/slots/s1/render",
        json={"engine_id": eng.id},
    )
    assert r_fail.status_code >= 400
    after_fail = client.get("/api/engines").json()
    fail_item = next(e for e in after_fail["engines"] if e["id"] == eng.id)
    assert fail_item["active_render"] is None


def test_headroom_cache_and_drawthings_process_detection(monkeypatch) -> None:
    """Track F: _HeadroomCache serves cached snapshots, fails closed when stale, and detects DrawThings."""
    calls = {"n": 0}

    def fake_collector() -> dict[str, object]:
        calls["n"] += 1
        return {"ok": True, "seq": calls["n"]}

    cache = node_headroom_service._HeadroomCache(
        refresh_interval_sec=10.0, max_stale_sec=0.25, collector=fake_collector
    )
    assert cache.get_snapshot() is None

    cache.refresh_once()
    s1 = cache.get_snapshot()
    s2 = cache.get_snapshot()
    assert s1 is not None and s2 is not None
    assert s1["seq"] == 1 and s2["seq"] == 1
    assert calls["n"] == 1  # No extra collector calls on cached reads

    # Simulate stale cache (> max_stale_sec) -> fail closed (None)
    with cache._lock:
        cache._last_ok_mono = time.monotonic() - 1.0
    assert cache.get_snapshot() is None

    # Verify DrawThings (no space) process detection via pgrep
    monkeypatch.setattr(
        node_headroom_service,
        "_run_cmd",
        lambda args, timeout=2.0: (
            "98765\n"
            if args[:3] == ["pgrep", "-x", "DrawThings"]
            else (
                "The system has 68719476736.\nSystem-wide memory free percentage: 70%"
                if args[0] == "memory_pressure"
                else (
                    "Now drawing from 'AC Power'\n -InternalBattery-0 100%"
                    if args[0] == "pmset"
                    else ('    "AppleClamshellState" = No' if args[0] == "ioreg" else "68719476736")
                )
            )
        ),
    )
    monkeypatch.setattr(
        node_headroom_service, "_probe_tcp_open", lambda host, port, timeout=0.4: False
    )
    monkeypatch.setattr(
        node_headroom_service, "probe_lmstudio_loaded_models", lambda timeout=0.6: []
    )
    snap = node_headroom_service.collect_node_headroom_status()
    assert snap["drawthings_port_open"] is False
    assert snap["drawthings_running"] is True


def test_approval_lease_persistence_expiry_purge_and_agent_boundary_integrity(
    tmp_path: Path,
) -> None:
    """Human-only Protected Node leases persist across restarts, purge expired/tampered entries, and keep 403 boundary."""
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = cfg_dir / "studio.yaml"
    local_cfg = cfg_dir / "studio.local.yaml"
    proj_dir = tmp_path / "projects"

    base_cfg.write_text(
        "version: 1\nengines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "  - id: protected-dt\n"
        "    name: Protected Workstation\n"
        "    role: image\n"
        "    adapter: draw_things_grpc\n"
        "    endpoint: workstation.local:7859\n"
        "    enabled: true\n"
        "    guard_policy:\n"
        "      headroom_url: http://workstation.local:7865/status\n"
        "      require_human_approval: true\n"
        "      max_lease_minutes: 120\n",
        encoding="utf-8",
    )

    approvals_file = cfg_dir / "approvals.json"

    # 1. Agent/tool callers receive 403 and NEVER create or write approvals.json
    app1 = create_app(config_path=base_cfg, local_config_path=local_cfg, projects_dir=proj_dir)
    with TestClient(app1) as c1:
        for bad_payload, bad_headers in (
            ({"scope": "window", "source": "showrunner"}, {}),
            ({"scope": "window", "granted_by": "showrunner"}, {}),
            ({"scope": "window", "granted_by": "agent"}, {}),
            ({"scope": "window", "from_tool": True}, {}),
            ({"scope": "window", "human_confirmed": False}, {}),
            ({"scope": "window"}, {"X-Agent-Caller": "1"}),
            ({"scope": "window"}, {"X-Tool-Caller": "1"}),
        ):
            r403 = c1.post("/api/engines/protected-dt/approval", json=bad_payload, headers=bad_headers)
            assert r403.status_code == 403
        assert not approvals_file.exists()

        # 2. Human grant persists to approvals.json
        r_ok = c1.post(
            "/api/engines/protected-dt/approval",
            json={"scope": "window", "duration_minutes": 45, "granted_by": "human_ui"},
        )
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()["approval"]["approved"] is True
        assert approvals_file.is_file()

    # 3. Simulated container restart reloads the unexpired human lease
    app2 = create_app(config_path=base_cfg, local_config_path=local_cfg, projects_dir=proj_dir)
    with TestClient(app2) as c2:
        eng_list = c2.get("/api/engines").json()["engines"]
        prot = next(e for e in eng_list if e["id"] == "protected-dt")
        assert prot["approval"]["approved"] is True
        assert prot["approval"]["scope"] == "window"
        assert prot["approval"]["granted_by"] == "human_ui"

        # 4. Human revocation clears approvals.json so restart stays locked
        r_rev = c2.delete("/api/engines/protected-dt/approval")
        assert r_rev.status_code == 200
        assert r_rev.json()["approval"]["approved"] is False

    app3 = create_app(config_path=base_cfg, local_config_path=local_cfg, projects_dir=proj_dir)
    with TestClient(app3) as c3:
        prot3 = next(e for e in c3.get("/api/engines").json()["engines"] if e["id"] == "protected-dt")
        assert prot3["approval"]["approved"] is False

    # 5. Expired leases and tampered agent granted_by on disk are rejected & purged on startup
    approvals_file.write_text(
        json.dumps(
            {
                "version": 1,
                "engines": {
                    "protected-dt": {
                        "approved": True,
                        "scope": "window",
                        "expires_at": time.time() - 60.0,
                        "granted_at": time.time() - 3600.0,
                        "granted_by": "human_ui",
                    },
                    "tampered-agent": {
                        "approved": True,
                        "scope": "window",
                        "expires_at": time.time() + 3600.0,
                        "granted_at": time.time(),
                        "granted_by": "showrunner",
                    },
                    "tampered-eternal": {
                        "approved": True,
                        "scope": "window",
                        "expires_at": time.time() + 10_000_000.0,
                        "granted_at": time.time(),
                        "granted_by": "human_ui",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    gate_reload = ProtectedNodeGate(state_path=approvals_file)
    assert gate_reload.is_approved("protected-dt") is False
    assert gate_reload.is_approved("tampered-agent") is False
    assert gate_reload.is_approved("tampered-eternal") is False
    with pytest.raises(AgentBoundaryError):
        gate_reload.grant_approval("protected-dt", scope="window", granted_by="showrunner")
    cleaned_disk = json.loads(approvals_file.read_text(encoding="utf-8"))
    assert cleaned_disk["engines"] == {}

    # 6. Consuming a panel lease purges it from disk
    gate_reload.grant_approval("protected-dt", scope="panel", panel_id="p1_s1", duration_minutes=15)
    assert gate_reload.is_approved("protected-dt", panel_id="p1_s1") is True
    gate_reload.consume_panel_approval("protected-dt", "p1_s1")
    gate_after_consume = ProtectedNodeGate(state_path=approvals_file)
    assert gate_after_consume.is_approved("protected-dt", panel_id="p1_s1") is False

    # 7. Corrupted JSON fails closed without crashing
    approvals_file.write_text("{not valid json", encoding="utf-8")
    gate_corrupt = ProtectedNodeGate(state_path=approvals_file)
    assert gate_corrupt.is_approved("protected-dt") is False


def test_human_window_extend_stacks_repeatedly_up_to_24h_cap_including_over_active_batch_lease(
    tmp_path: Path,
) -> None:
    """Human +60m clicks stack onto active batch or window leases up to 24h (1440m) cap, persist to disk, and stay human-only."""
    approvals_file = tmp_path / "approvals.json"
    eng = _make_protected_engine()
    assert eng.guard_policy is not None
    eng.guard_policy.max_lease_minutes = 1440
    gate = ProtectedNodeGate(state_path=approvals_file)

    # Start with a 4h batch lease
    st1 = gate.grant_approval(eng, scope="batch", duration_minutes=240, granted_by="human_ui")
    assert st1.approved is True
    assert st1.scope == "batch"
    assert st1.seconds_remaining is not None
    assert 235 * 60 <= st1.seconds_remaining <= 241 * 60

    # Clicking +60m (extend=True) stacks onto the active 4h batch lease -> ~5h window lease
    st2 = gate.grant_approval(
        eng, scope="window", duration_minutes=60, granted_by="human_ui", extend=True
    )
    assert st2.approved is True
    assert st2.scope == "window"
    assert st2.seconds_remaining is not None
    assert 295 * 60 <= st2.seconds_remaining <= 301 * 60

    # Clicking +60m repeatedly stacks up to the 24h (1440m) ceiling and clamps cleanly
    st = st2
    for _ in range(25):
        st = gate.grant_approval(
            eng, scope="window", duration_minutes=60, granted_by="human_ui", extend=True
        )
    assert st.seconds_remaining is not None
    assert 1435 * 60 <= st.seconds_remaining <= 1441 * 60

    # Reload from approvals.json after simulated restart preserves the 24h stacked lease
    gate_reloaded = ProtectedNodeGate(state_path=approvals_file)
    st_reload = gate_reloaded.get_approval_state(eng)
    assert st_reload is not None and st_reload.approved is True
    assert st_reload.scope == "window"
    assert st_reload.seconds_remaining is not None
    assert st_reload.seconds_remaining >= 1430 * 60

    # Agent callers remain strictly forbidden even when trying to extend
    with pytest.raises(AgentBoundaryError):
        gate_reloaded.grant_approval(
            eng, scope="window", duration_minutes=60, granted_by="showrunner", extend=True
        )



