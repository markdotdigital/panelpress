"""Empirical adversarial & regression tests for PanelPress Wave 2 cloud multi-ref adapters."""

from __future__ import annotations

import ast
import base64
import io
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.base import AdapterInpaintRequest, AdapterRenderRequest
from panelpress.adapters.cloud_image import (
    CloudHttpResponse,
    MaskValidationError,
    RenderCancelledError,
    save_cloud_image_bytes,
)
from panelpress.adapters.fal_ai import FalAIAdapter
from panelpress.adapters.gemini_image import GeminiImageAdapter
from panelpress.adapters.openai_image import OpenAIImageAdapter
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.approval_gate import ApprovalRequiredError, ProtectedNodeGate
from panelpress.model_registry import get_model_registry
from panelpress.models import EngineConfig, GuardPolicy, Page, PanelRender, ProjectState, Slot

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "panelpress"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _png_bytes(width: int = 128, height: int = 128, color: tuple[int, int, int] = (20, 90, 180)) -> bytes:
    buf = io.BytesIO()
    im = Image.new("RGB", (width, height), color)
    try:
        im.save(buf, format="PNG")
    finally:
        im.close()
    return buf.getvalue()


def _write_png(path: Path, width: int = 128, height: int = 128, color: tuple[int, int, int] = (20, 90, 180)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(width, height, color))
    return path


def _write_mask(
    path: Path,
    *,
    width: int = 128,
    height: int = 128,
    active_pixels: int = 256,
    luma_value: int = 255,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width), dtype=np.uint8)
    remaining = max(0, int(active_pixels))
    if remaining > 0:
        flat = arr.reshape(-1)
        count = min(remaining, flat.size)
        flat[:count] = np.uint8(luma_value)
    im = Image.fromarray(arr, mode="L")
    try:
        im.save(path, format="PNG")
    finally:
        im.close()
    return path


def _mask_b64(
    *,
    width: int = 128,
    height: int = 128,
    active_pixels: int = 256,
    luma_value: int = 255,
) -> str:
    arr = np.zeros((height, width), dtype=np.uint8)
    remaining = max(0, int(active_pixels))
    if remaining > 0:
        flat = arr.reshape(-1)
        count = min(remaining, flat.size)
        flat[:count] = np.uint8(luma_value)
    buf = io.BytesIO()
    im = Image.fromarray(arr, mode="L")
    try:
        im.save(buf, format="PNG")
    finally:
        im.close()
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _cloud_engine(
    adapter: str,
    *,
    engine_id: str | None = None,
    endpoint: str | None = None,
    api_key_env: str | None = None,
    default_model: str | None = None,
    require_approval: bool = True,
) -> EngineConfig:
    defaults = {
        "fal_ai": ("https://queue.fal.run", "FAL_KEY", "fal-ai/flux-pro/kontext"),
        "gemini_image": (
            "https://generativelanguage.googleapis.com/v1beta",
            "GEMINI_API_KEY",
            "gemini-2.5-flash-image",
        ),
        "openai_image": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-image-1"),
    }
    def_ep, def_env, def_model = defaults[adapter]
    return EngineConfig(
        id=engine_id or f"{adapter}-adv",
        name=f"Adversarial {adapter}",
        role="image",
        adapter=adapter,  # type: ignore[arg-type]
        enabled=True,
        endpoint=endpoint if endpoint is not None else def_ep,
        api_key_env=api_key_env if api_key_env is not None else def_env,
        default_model=default_model if default_model is not None else def_model,
        guard_policy=GuardPolicy(
            require_human_approval=require_approval,
            require_ac=False,
            require_lid_open=False,
            min_free_gb=0.0,
            safety_margin_gb=0.0,
            max_lease_minutes=240,
        ),
    )


def _setup_test_app(
    tmp_path: Path,
    engines: list[EngineConfig],
    *,
    with_rendered_slot: bool = True,
) -> tuple[Any, TestClient, str, Path]:
    cfg_path = tmp_path / "studio.yaml"
    local_cfg_path = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"

    engine_dicts = [e.model_dump(mode="json") for e in engines]
    import yaml

    cfg_path.write_text(
        yaml.safe_dump(
            {
                "server": {"host": "127.0.0.1", "port": 8090, "projects_dir": str(projects_dir)},
                "engines": engine_dicts,
            }
        ),
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=local_cfg_path,
        projects_dir=projects_dir,
    )
    slug = "adv-wave2"
    pdir = app.state.project_store.project_dir(slug)
    pdir.mkdir(parents=True, exist_ok=True)

    slot_kwargs: dict[str, Any] = {
        "slot_id": "s1",
        "panel_id": "p01_s1",
        "chunks": ["Akira, black trenchcoat", "cyberpunk alley", "dramatic stance", "neon rain"],
    }
    if with_rendered_slot:
        init_rel = "panels/p01_s1_init.png"
        _write_png(pdir / init_rel, 512, 512, (40, 80, 120))
        slot_kwargs["active_render_id"] = "ren_init"
        slot_kwargs["renders"] = [
            PanelRender(
                render_id="ren_init",
                image_path=init_rel,
                width=512,
                height=512,
                seed=42,
                engine_id=engines[0].id,
                model=engines[0].default_model or "blueprint-grid-v1",
            )
        ]

    proj = ProjectState(
        slug=slug,
        title="ADVERSARIAL WAVE 2",
        default_image_engine_id=engines[0].id,
        pages=[
            Page(
                page_number=1,
                template_id="escalation_hero_insets",
                slots={
                    "s1": Slot(**slot_kwargs),
                    "s2": Slot(slot_id="s2", panel_id="p01_s2", chunks=["a", "b", "c", "d"]),
                    "s3": Slot(slot_id="s3", panel_id="p01_s3", chunks=["a", "b", "c", "d"]),
                    "s4": Slot(slot_id="s4", panel_id="p01_s4", chunks=["a", "b", "c", "d"]),
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)
    return app, TestClient(app), slug, pdir


def _build_inpaint_req(
    tmp_path: Path,
    *,
    init_path: Path,
    mask_path: Path | None,
    is_masked: bool = True,
    auto_align: bool = False,
    model: str | None = None,
    reference_images: list[Path] | None = None,
    cancel_event: threading.Event | None = None,
) -> AdapterInpaintRequest:
    return AdapterInpaintRequest(
        job_id="job_adv_inpaint",
        project_slug="adv-wave2",
        page_number=1,
        slot_id="s1",
        panel_id="p01_s1",
        render_id="ren_adv_inp",
        out_path=tmp_path / "out_inpaint.png",
        width=512,
        height=512,
        chunks=("hero", "alley", "pose", "rain"),
        prompt="fix lighting",
        model=model,
        init_image_path=init_path,
        mask_path=mask_path,
        is_masked=is_masked,
        auto_align=auto_align,
        reference_images=reference_images or [],
        cancel_event=cancel_event,
    )


def _build_render_req(
    tmp_path: Path,
    *,
    model: str | None = None,
    width: int = 512,
    height: int = 512,
    reference_images: list[Path] | None = None,
    cancel_event: threading.Event | None = None,
    job_id: str = "job_adv_render",
) -> AdapterRenderRequest:
    return AdapterRenderRequest(
        job_id=job_id,
        project_slug="adv-wave2",
        page_number=1,
        slot_id="s1",
        panel_id="p01_s1",
        render_id="ren_adv",
        out_path=tmp_path / "out_render.png",
        width=width,
        height=height,
        chunks=("hero", "alley", "pose", "rain"),
        prompt="cinematic cyberpunk panel",
        model=model,
        reference_images=reference_images or [],
        cancel_event=cancel_event,
    )


def _success_transport_for(adapter: str, seen_calls: list[dict[str, Any]]) -> Any:
    sample_png = _png_bytes(128, 128, (30, 140, 210))
    sample_b64 = base64.b64encode(sample_png).decode("ascii")

    def _transport(req: urllib.request.Request, timeout: float) -> CloudHttpResponse:
        del timeout
        hdrs = {k.lower(): v for k, v in req.header_items()}
        seen_calls.append({"method": req.get_method(), "url": req.full_url, "headers": hdrs, "data": req.data})
        if adapter == "fal_ai":
            if req.get_method() == "POST":
                return CloudHttpResponse(
                    status=200,
                    body=json.dumps(
                        {
                            "request_id": "req_1",
                            "status_url": "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_1/status",
                            "response_url": "https://queue.fal.run/fal-ai/flux-pro/kontext/requests/req_1",
                        }
                    ).encode(),
                )
            if req.full_url.endswith("/status"):
                return CloudHttpResponse(status=200, body=json.dumps({"status": "COMPLETED"}).encode())
            if req.full_url.endswith("/requests/req_1"):
                return CloudHttpResponse(
                    status=200,
                    body=json.dumps({"images": [{"url": "https://fal.media/files/out.png"}]}).encode(),
                )
            return CloudHttpResponse(status=200, body=sample_png)
        if adapter == "gemini_image":
            if req.get_method() == "GET":
                return CloudHttpResponse(
                    status=200,
                    body=json.dumps({"models": [{"name": "models/gemini-2.5-flash-image"}]}).encode(),
                )
            return CloudHttpResponse(
                status=200,
                body=json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"inlineData": {"mimeType": "image/png", "data": sample_b64}}
                                    ]
                                }
                            }
                        ]
                    }
                ).encode(),
            )
        if req.get_method() == "GET":
            return CloudHttpResponse(
                status=200,
                body=json.dumps({"data": [{"id": "gpt-image-1"}]}).encode(),
            )
        return CloudHttpResponse(
            status=200,
            body=json.dumps({"data": [{"b64_json": sample_b64}]}).encode(),
        )

    return _transport


# ---------------------------------------------------------------------------
# 1. Directive 5 Mask Fail-Fast BEFORE Approval & Outbound HTTP (python & -O)
# ---------------------------------------------------------------------------


def test_zero_assert_statements_in_cloud_adapter_modules() -> None:
    """`python -O` strips `assert`; Directive 5 & cloud modules must use explicit raises only."""
    targets = (
        SRC_ROOT / "adapters" / "cloud_image.py",
        SRC_ROOT / "adapters" / "fal_ai.py",
        SRC_ROOT / "adapters" / "gemini_image.py",
        SRC_ROOT / "adapters" / "openai_image.py",
    )
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert not asserts, f"Found assert statements in {path.name} at lines {asserts}"


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
@pytest.mark.parametrize(
    "case_name",
    ["too_small_32", "too_small_63x64", "unaligned_100", "low_active_99", "threshold_127", "missing_mask_path"],
)
def test_adapters_fail_fast_directive5_before_secret_or_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
    case_name: str,
) -> None:
    """Invalid masks fail with MaskValidationError even with missing secret & zero HTTP calls."""
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    init_path = _write_png(tmp_path / "init.png", 512, 512)
    mask_path: Path | None = tmp_path / f"mask_{case_name}.png"
    if case_name == "too_small_32":
        _write_mask(mask_path, width=32, height=32, active_pixels=200)
    elif case_name == "too_small_63x64":
        _write_mask(mask_path, width=63, height=64, active_pixels=200)
    elif case_name == "unaligned_100":
        _write_mask(mask_path, width=100, height=100, active_pixels=200)
    elif case_name == "low_active_99":
        _write_mask(mask_path, width=128, height=128, active_pixels=99, luma_value=255)
    elif case_name == "threshold_127":
        _write_mask(mask_path, width=128, height=128, active_pixels=500, luma_value=127)
    elif case_name == "missing_mask_path":
        mask_path = None

    http_calls: list[Any] = []

    def _forbidden_transport(req: urllib.request.Request, timeout: float) -> CloudHttpResponse:
        http_calls.append((req.full_url, timeout))
        raise AssertionError("Outbound HTTP must not execute on Directive 5 violation")

    def _forbidden_urlopen(*args: Any, **kwargs: Any) -> Any:
        http_calls.append((args, kwargs))
        raise AssertionError("urllib.request.urlopen must not execute on Directive 5 violation")

    monkeypatch.setattr("urllib.request.urlopen", _forbidden_urlopen)

    adapter_cls = {
        "fal_ai": FalAIAdapter,
        "gemini_image": GeminiImageAdapter,
        "openai_image": OpenAIImageAdapter,
    }[adapter_name]
    adapter = adapter_cls(transport=_forbidden_transport)
    engine = _cloud_engine(adapter_name, require_approval=True)
    req = _build_inpaint_req(
        tmp_path,
        init_path=init_path,
        mask_path=mask_path,
        is_masked=True,
        auto_align=False,
    )

    with pytest.raises(MaskValidationError):
        adapter.inpaint_panel(engine, req)
    assert http_calls == []


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
def test_http_inpaint_route_fails_fast_422_before_approval_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
) -> None:
    """
    POST /api/projects/{slug}/slots/{slot_id}/inpaint MUST return 422 BEFORE checking
    ProtectedNodeGate approval (even when unapproved AND missing API key) and make 0 HTTP calls.
    """
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    http_calls: list[str] = []
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, *a, **kw: (http_calls.append(req.full_url), (_ for _ in ()).throw(AssertionError("HTTP forbidden")))[1],
    )

    eng = _cloud_engine(adapter_name, require_approval=True)
    app, client, slug, _ = _setup_test_app(tmp_path, [eng])

    gate_calls: list[str] = []
    orig_is_approved = app.state.engine_registry.approval_gate.is_approved

    def _spy_is_approved(*args: Any, **kwargs: Any) -> bool:
        gate_calls.append("is_approved")
        return orig_is_approved(*args, **kwargs)

    monkeypatch.setattr(app.state.engine_registry.approval_gate, "is_approved", _spy_is_approved)

    bad_payloads = [
        {"engine_id": eng.id, "mask_b64": _mask_b64(width=32, height=32, active_pixels=200)},
        {"engine_id": eng.id, "mask_b64": _mask_b64(width=100, height=100, active_pixels=200), "auto_align": False},
        {"engine_id": eng.id, "mask_b64": _mask_b64(width=128, height=128, active_pixels=99, luma_value=255)},
        {"engine_id": eng.id, "mask_b64": _mask_b64(width=128, height=128, active_pixels=400, luma_value=127)},
        {"engine_id": eng.id, "mask_b64": ""},
    ]
    for payload in bad_payloads:
        resp = client.post(f"/api/projects/{slug}/slots/s1/inpaint", json=payload)
        assert resp.status_code == 422, f"{adapter_name} expected 422 for {payload.keys()}, got {resp.status_code}: {resp.text}"

    assert gate_calls == [], "ProtectedNodeGate was invoked before Directive 5 mask validation!"
    assert http_calls == []


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
def test_auto_align_and_unmasked_img2img_succeed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
) -> None:
    """`auto_align=True` aligns unaligned >=64x64 masks cleanly; `is_masked=False, mask_path=None` succeeds."""
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

    init_path = _write_png(tmp_path / "init.png", 512, 512)
    unaligned_mask = _write_mask(tmp_path / "mask_100.png", width=100, height=100, active_pixels=5000)

    seen_calls: list[dict[str, Any]] = []
    adapter_cls = {
        "fal_ai": FalAIAdapter,
        "gemini_image": GeminiImageAdapter,
        "openai_image": OpenAIImageAdapter,
    }[adapter_name]
    adapter = adapter_cls(transport=_success_transport_for(adapter_name, seen_calls))
    engine = _cloud_engine(adapter_name, require_approval=False)

    # 1. auto_align=True with 100x100 mask -> succeeds
    req_aligned = _build_inpaint_req(
        tmp_path,
        init_path=init_path,
        mask_path=unaligned_mask,
        is_masked=True,
        auto_align=True,
    )
    res_aligned = adapter.inpaint_panel(engine, req_aligned)
    assert res_aligned.image_path.is_file()
    assert len(seen_calls) >= 1

    # 2. auto_align=True with <64x64 mask -> STILL fails Directive 5!
    tiny_mask = _write_mask(tmp_path / "mask_32.png", width=32, height=32, active_pixels=500)
    req_tiny = _build_inpaint_req(
        tmp_path,
        init_path=init_path,
        mask_path=tiny_mask,
        is_masked=True,
        auto_align=True,
    )
    with pytest.raises(MaskValidationError):
        adapter.inpaint_panel(engine, req_tiny)

    # 3. is_masked=False, mask_path=None -> unmasked full img2img succeeds
    seen_calls.clear()
    req_unmasked = _build_inpaint_req(
        tmp_path,
        init_path=init_path,
        mask_path=None,
        is_masked=False,
        auto_align=False,
    )
    res_unmasked = adapter.inpaint_panel(engine, req_unmasked)
    assert res_unmasked.image_path.is_file()
    assert res_unmasked.metadata.get("is_masked") is not True


# ---------------------------------------------------------------------------
# 2. < 50ms Revocation & External Cancellation Abort
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trigger_mode", ["cancel_event", "adapter_cancel"])
def test_fal_slow_queue_polling_aborts_under_50ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trigger_mode: str,
) -> None:
    """Blocked/slow fal.ai queue polling aborts in < 50ms on cancel_event or adapter.cancel()."""
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    polling_entered = threading.Event()

    def _polling_transport(req: urllib.request.Request, timeout: float) -> CloudHttpResponse:
        del timeout
        if req.get_method() == "POST":
            return CloudHttpResponse(status=200, body=json.dumps({"request_id": "req_slow"}).encode())
        polling_entered.set()
        return CloudHttpResponse(status=200, body=json.dumps({"status": "IN_PROGRESS"}).encode())

    adapter = FalAIAdapter(poll_interval=2.0, transport=_polling_transport)
    engine = _cloud_engine("fal_ai", require_approval=False)
    cancel_ev = threading.Event()
    req = _build_render_req(tmp_path, cancel_event=cancel_ev, job_id=f"job_poll_{trigger_mode}")

    outcome: dict[str, Any] = {}

    def _run() -> None:
        try:
            adapter.render_panel(engine, req)
        except BaseException as exc:
            outcome["exc"] = exc
            outcome["done_at"] = time.perf_counter()

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    assert polling_entered.wait(timeout=2.0)
    time.sleep(0.015)  # Ensure worker is inside cancellable_sleep

    t_cancel = time.perf_counter()
    if trigger_mode == "cancel_event":
        cancel_ev.set()
    else:
        cancelled_count = adapter.cancel(engine.id)
        assert cancelled_count == 1

    worker.join(timeout=1.0)
    assert not worker.is_alive()
    assert isinstance(outcome.get("exc"), RenderCancelledError)
    elapsed = outcome["done_at"] - t_cancel
    assert elapsed < 0.05, f"fal_ai polling cancel took {elapsed * 1000:.1f}ms (>= 50ms)"


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
@pytest.mark.parametrize("trigger_mode", ["cancel_event", "revoke_approval"])
def test_blocked_inflight_http_aborts_under_50ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
    trigger_mode: str,
) -> None:
    """Blocked in-flight HTTP requests abort in < 50ms on cancel_event or ProtectedNodeGate.revoke_approval."""
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

    inflight_entered = threading.Event()
    release_http = threading.Event()

    def _blocking_transport(req: urllib.request.Request, timeout: float) -> CloudHttpResponse:
        del req, timeout
        inflight_entered.set()
        release_http.wait(timeout=5.0)
        return CloudHttpResponse(status=500, body=b"should never be observed")

    registry = EngineRegistry(approval_state_path=tmp_path / "approvals.json")
    adapter_cls = {
        "fal_ai": FalAIAdapter,
        "gemini_image": GeminiImageAdapter,
        "openai_image": OpenAIImageAdapter,
    }[adapter_name]
    adapter = adapter_cls(transport=_blocking_transport)
    registry.register_image_adapter(adapter_name, adapter)

    engine = _cloud_engine(adapter_name, require_approval=True)
    registry.approval_gate.grant_approval(engine, scope="window", granted_by="human_ui")

    cancel_ev = threading.Event()
    req = _build_render_req(tmp_path, cancel_event=cancel_ev, job_id=f"job_http_{adapter_name}_{trigger_mode}")
    outcome: dict[str, Any] = {}

    def _run() -> None:
        try:
            adapter.render_panel(engine, req)
        except BaseException as exc:
            outcome["exc"] = exc
            outcome["done_at"] = time.perf_counter()

    worker = threading.Thread(target=_run, daemon=True)
    try:
        worker.start()
        assert inflight_entered.wait(timeout=2.0)

        t_cancel = time.perf_counter()
        if trigger_mode == "cancel_event":
            cancel_ev.set()
        else:
            state = registry.approval_gate.revoke_approval(engine.id, registry=registry)
            assert state.approved is False
            assert (state.cancelled_streams or 0) >= 1

        worker.join(timeout=1.0)
        assert not worker.is_alive()
        assert isinstance(outcome.get("exc"), RenderCancelledError)
        elapsed = outcome["done_at"] - t_cancel
        assert elapsed < 0.05, f"{adapter_name}/{trigger_mode} took {elapsed * 1000:.1f}ms (>= 50ms)"
    finally:
        release_http.set()
        worker.join(timeout=0.5)


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
def test_http_delete_approval_aborts_inflight_render_with_409_under_50ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
) -> None:
    """
    `DELETE /api/engines/{id}/approval` aborts an in-flight render (via monkeypatched
    `urllib.request.urlopen` response stream) in < 50ms and returns HTTP 409.
    """
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

    eng = _cloud_engine(adapter_name, require_approval=True)
    app, client, slug, _ = _setup_test_app(tmp_path, [eng])

    # Pre-seed online probe cache & human approval so POST /render enters adapter immediately
    app.state.engine_registry.approval_gate.grant_approval(eng, scope="window", granted_by="human_ui")

    inflight_entered = threading.Event()
    release_stream = threading.Event()
    stream_closed = threading.Event()

    class _FakeHangingResponse:
        status = 200
        headers: dict[str, str] = {}

        def read(self) -> bytes:
            inflight_entered.set()
            release_stream.wait(timeout=5.0)
            return b"{}"

        def close(self) -> None:
            stream_closed.set()
            release_stream.set()

        def __enter__(self) -> _FakeHangingResponse:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 10.0) -> Any:
        del timeout
        if req.get_method() == "GET" and req.full_url.endswith("/models"):
            payload = (
                {"models": [{"name": "models/gemini-2.5-flash-image"}]}
                if adapter_name == "gemini_image"
                else {"data": [{"id": "gpt-image-1"}]}
            )
            body_bytes = json.dumps(payload).encode()

            class _ProbeResp:
                status = 200
                headers: dict[str, str] = {}

                def read(self) -> bytes:
                    return body_bytes

                def close(self) -> None:
                    pass

                def __enter__(self) -> _ProbeResp:
                    return self

                def __exit__(self, *args: Any) -> None:
                    pass

            return _ProbeResp()
        return _FakeHangingResponse()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    render_outcome: dict[str, Any] = {}

    def _run_render() -> None:
        resp = client.post(
            f"/api/projects/{slug}/slots/s1/render",
            json={"engine_id": eng.id, "ensure_cast_sheets": False},
        )
        render_outcome["status_code"] = resp.status_code
        render_outcome["text"] = resp.text
        render_outcome["done_at"] = time.perf_counter()

    worker = threading.Thread(target=_run_render, daemon=True)
    try:
        worker.start()
        assert inflight_entered.wait(timeout=2.0)

        t_cancel = time.perf_counter()
        del_resp = client.delete(f"/api/engines/{eng.id}/approval")
        assert del_resp.status_code == 200

        worker.join(timeout=1.0)
        assert not worker.is_alive()
        assert render_outcome.get("status_code") == 409, render_outcome
        assert stream_closed.is_set()
        elapsed = render_outcome["done_at"] - t_cancel
        assert elapsed < 0.05, f"HTTP DELETE approval abort for {adapter_name} took {elapsed * 1000:.1f}ms"
    finally:
        release_stream.set()
        worker.join(timeout=0.5)


# ---------------------------------------------------------------------------
# 3. Human-Only Security Boundary (AGENTS.md §3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
def test_human_only_approval_boundary_rejects_agent_and_tool_signals_403(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
) -> None:
    """POST and DELETE /api/engines/{id}/approval reject all agent/tool signals with HTTP 403."""
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

    # Stub urlopen so legitimate human grant doesn't touch live network when probing
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **kw: type(
            "_R",
            (),
            {
                "status": 200,
                "headers": {},
                "read": lambda self: json.dumps(
                    {"models": [{"name": "models/gemini-2.5-flash-image"}], "data": [{"id": "gpt-image-1"}]}
                ).encode(),
                "close": lambda self: None,
                "__enter__": lambda self: self,
                "__exit__": lambda self, *args: None,
            },
        )(),
    )

    eng = _cloud_engine(adapter_name, require_approval=True)
    app, client, _, _ = _setup_test_app(tmp_path, [eng], with_rendered_slot=False)

    forbidden_posts: list[tuple[dict[str, Any], dict[str, str], str]] = [
        ({"from_tool": True}, {}, ""),
        ({}, {}, "?from_tool=true"),
        ({"human_confirmed": False}, {}, ""),
        ({}, {}, "?human_confirmed=false"),
        ({"source": "agent"}, {}, ""),
        ({"source": "showrunner"}, {}, ""),
        ({"granted_by": "mcp"}, {}, ""),
        ({}, {}, "?source=tool"),
        ({}, {"X-Agent-Caller": "1"}, ""),
        ({}, {"X-Tool-Caller": "true"}, ""),
        ({}, {"X-Showrunner-Tool": "yes"}, ""),
    ]
    for body, hdrs, qs in forbidden_posts:
        r = client.post(f"/api/engines/{eng.id}/approval{qs}", json=body, headers=hdrs)
        assert r.status_code == 403, f"POST {adapter_name} expected 403 for {body}/{hdrs}/{qs}, got {r.status_code}"
        assert not app.state.engine_registry.approval_gate.is_approved(eng)

    # Legitimate human grant succeeds
    ok_grant = client.post(f"/api/engines/{eng.id}/approval", json={"scope": "window", "human_confirmed": True})
    assert ok_grant.status_code == 200
    assert app.state.engine_registry.approval_gate.is_approved(eng)

    forbidden_deletes: list[tuple[dict[str, str], str]] = [
        ({}, "?from_tool=true"),
        ({}, "?human_confirmed=false"),
        ({}, "?source=agent"),
        ({}, "?source=autonomous"),
        ({"X-Agent-Caller": "showrunner"}, ""),
        ({"X-Tool-Caller": "1"}, ""),
        ({"X-Showrunner-Tool": "1"}, ""),
    ]
    for hdrs, qs in forbidden_deletes:
        r = client.delete(f"/api/engines/{eng.id}/approval{qs}", headers=hdrs)
        assert r.status_code == 403, f"DELETE {adapter_name} expected 403 for {hdrs}/{qs}, got {r.status_code}"
        assert app.state.engine_registry.approval_gate.is_approved(eng)


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
def test_protected_node_gate_fails_closed_without_human_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
) -> None:
    """
    When `headroom_url` is unset and no human approval exists:
    - `evaluate_node_eligibility` returns `power_source="cloud"` and `approval.approved=False`
    - `evaluate_node_eligibility` fails closed (`eligible=False`) when probe is offline
    - `EngineRegistry.probe()` reports `status="approval_needed"`
    - `RenderService.render_slot()` fails closed with `ApprovalRequiredError` without calling adapter
    """
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

    eng = _cloud_engine(adapter_name, require_approval=True)
    app, _, slug, _ = _setup_test_app(tmp_path, [eng], with_rendered_slot=False)
    gate: ProtectedNodeGate = app.state.engine_registry.approval_gate

    eval_unapproved = gate.evaluate_node_eligibility(eng)
    assert eval_unapproved.power_source == "cloud"
    assert eval_unapproved.approval is not None
    assert eval_unapproved.approval.approved is False
    assert gate.is_approved(eng) is False

    # Missing/offline probe must fail closed (eligible=False)
    offline_probe = app.state.engine_registry.cached_probe(eng).model_copy(update={"online": False})
    eval_offline = gate.evaluate_node_eligibility(eng, probe_result=offline_probe)
    assert eval_offline.eligible is False

    # Online probe without human approval -> status="approval_needed" and RenderService raises ApprovalRequiredError
    render_calls: list[str] = []

    class _SpyOnlineAdapter:
        adapter_type = adapter_name

        def probe(self, engine: EngineConfig) -> Any:
            from panelpress.adapters.base import EngineProbeResult

            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                url=engine.endpoint,
                active_model=engine.default_model,
                models=[engine.default_model or "m1"],
                secret_env=engine.api_key_env,
                secret_configured=True,
            )

        def render_panel(self, *args: Any, **kwargs: Any) -> Any:
            render_calls.append("render_panel")
            raise AssertionError("render_panel must not execute without human approval")

        def inpaint_panel(self, *args: Any, **kwargs: Any) -> Any:
            render_calls.append("inpaint_panel")
            raise AssertionError("inpaint_panel must not execute without human approval")

        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            return 0

    app.state.engine_registry.register_image_adapter(adapter_name, _SpyOnlineAdapter())
    probe_res = app.state.engine_registry.probe(eng)
    assert probe_res.status == "approval_needed"

    from panelpress.models import RenderRequest

    with pytest.raises(ApprovalRequiredError):
        app.state.render_service.render_slot(
            slug, "s1", RenderRequest(engine_id=eng.id, ensure_cast_sheets=False)
        )
    assert render_calls == []


# ---------------------------------------------------------------------------
# 4. Zero Secret Leakage & External CDN Auth Isolation
# ---------------------------------------------------------------------------


def test_zero_secret_leakage_across_errors_endpoints_and_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Canary secrets NEVER appear in exceptions, HTTP JSON payloads, or logs."""
    canaries = {
        "fal_ai": ("FAL_KEY", "fal-canary-key-xyz"),
        "gemini_image": ("GEMINI_API_KEY", "AIzaSyAdversarialCanary123"),
        "openai_image": ("OPENAI_API_KEY", "sk-adversarial-canary-999"),
    }
    for env_name, secret_val in canaries.values():
        monkeypatch.setenv(env_name, secret_val)

    engines = [
        _cloud_engine("fal_ai", engine_id="fal-sec", endpoint="https://fal.custom.invalid"),
        _cloud_engine("gemini_image", engine_id="gem-sec"),
        _cloud_engine("openai_image", engine_id="oai-sec"),
    ]
    app, client, _, _ = _setup_test_app(tmp_path, engines, with_rendered_slot=False)

    def _leak_error_urlopen(req: urllib.request.Request, timeout: float = 10.0) -> Any:
        del timeout
        url_l = req.full_url.lower()
        if "fal.custom.invalid" in url_l:
            secret = canaries["fal_ai"][1]
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                f"Invalid Authorization: Key {secret}",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(f'{{"error":"bad key {secret}"}}'.encode()),
            )
        if "generativelanguage.googleapis.com" in url_l:
            secret = canaries["gemini_image"][1]
            raise urllib.error.HTTPError(
                f"{req.full_url}?key={secret}",
                500,
                f"Server failed for ?key={secret} and x-goog-api-key: {secret}",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(f"upstream crash at {req.full_url}?key={secret}".encode()),
            )
        secret = canaries["openai_image"][1]
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(f"Incorrect API key provided: {secret}".encode()),
        )

    monkeypatch.setattr("urllib.request.urlopen", _leak_error_urlopen)

    with caplog.at_level(logging.DEBUG):
        # 1. Trigger probe errors via HTTP & directly
        for eng in engines:
            pr_resp = client.post(f"/api/engines/{eng.id}/probe")
            assert pr_resp.status_code == 200
            body_text = pr_resp.text
            for _, secret_val in canaries.values():
                assert secret_val not in body_text

        # 2. Check /api/engines, /api/health, and /api/engines/{id}/models
        for route in (
            "/api/engines",
            "/api/health",
            "/api/engines/fal-sec/models",
            "/api/engines/gem-sec/models",
            "/api/engines/oai-sec/models",
        ):
            r = client.get(route)
            assert r.status_code == 200
            for _, secret_val in canaries.values():
                assert secret_val not in r.text
            assert "Authorization" not in r.text
            assert "x-goog-api-key" not in r.text

        # 3. Trigger render errors directly on all 3 adapters with canary secrets
        for adp_name, (env_name, secret_val) in canaries.items():
            del env_name
            adp_cls = {
                "fal_ai": FalAIAdapter,
                "gemini_image": GeminiImageAdapter,
                "openai_image": OpenAIImageAdapter,
            }[adp_name]

            def _boom_transport(req: urllib.request.Request, timeout: float, sec: str = secret_val) -> CloudHttpResponse:
                del timeout
                return CloudHttpResponse(
                    status=401,
                    body=f"Rejected URL={req.full_url}?key={sec} Authorization: Bearer {sec} x-goog-api-key: {sec}".encode(),
                )

            adp = adp_cls(transport=_boom_transport)
            eng = _cloud_engine(adp_name, require_approval=False)
            with pytest.raises(RuntimeError) as exc_info:
                adp.render_panel(eng, _build_render_req(tmp_path))
            msg = str(exc_info.value)
            assert secret_val not in msg
            assert f"?key={secret_val}" not in msg

    for _, secret_val in canaries.values():
        assert secret_val not in caplog.text


def test_fal_cdn_download_isolates_auth_header_and_gemini_omits_query_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    `FalAIAdapter` MUST NOT send `Authorization: Key ...` to external CDN hosts (`fal.media` /
    `cdn.example.invalid`); `GeminiImageAdapter` MUST NOT put `?key=` in URLs.
    """
    monkeypatch.setenv("FAL_KEY", "fal-canary-key-xyz")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyAdversarialCanary123")

    png_bytes = _png_bytes(128, 128)
    cdn_urls = ("https://fal.media/files/out.png", "https://cdn.example.invalid/render.png")

    for cdn_url in cdn_urls:
        recorded: list[tuple[str, dict[str, str]]] = []

        def _fal_transport(
            req: urllib.request.Request,
            timeout: float,
            target_cdn: str = cdn_url,
            rec: list[tuple[str, dict[str, str]]] = recorded,
        ) -> CloudHttpResponse:
            del timeout
            hdrs = {k.lower(): v for k, v in req.header_items()}
            rec.append((req.full_url, hdrs))
            if req.get_method() == "POST":
                return CloudHttpResponse(status=200, body=json.dumps({"request_id": "r1"}).encode())
            if req.full_url.endswith("/status"):
                return CloudHttpResponse(status=200, body=json.dumps({"status": "COMPLETED"}).encode())
            if req.full_url.endswith("/requests/r1"):
                return CloudHttpResponse(status=200, body=json.dumps({"images": [{"url": target_cdn}]}).encode())
            return CloudHttpResponse(status=200, body=png_bytes)

        fal = FalAIAdapter(poll_interval=0.01, transport=_fal_transport)
        fal_eng = _cloud_engine("fal_ai", require_approval=False)
        fal.render_panel(fal_eng, _build_render_req(tmp_path))

        cdn_reqs = [(u, h) for u, h in recorded if u == cdn_url]
        assert len(cdn_reqs) == 1
        assert "authorization" not in cdn_reqs[0][1]
        assert "fal-canary-key-xyz" not in json.dumps(cdn_reqs[0][1])
        queue_reqs = [(u, h) for u, h in recorded if u.startswith("https://queue.fal.run")]
        assert all(h.get("authorization") == "Key fal-canary-key-xyz" for _, h in queue_reqs)

    gem_urls: list[str] = []
    gem_headers: list[dict[str, str]] = []
    b64 = base64.b64encode(png_bytes).decode("ascii")

    def _gem_transport(req: urllib.request.Request, timeout: float) -> CloudHttpResponse:
        del timeout
        gem_urls.append(req.full_url)
        gem_headers.append({k.lower(): v for k, v in req.header_items()})
        if req.get_method() == "GET":
            return CloudHttpResponse(status=200, body=json.dumps({"models": [{"name": "models/gemini-2.5-flash-image"}]}).encode())
        return CloudHttpResponse(
            status=200,
            body=json.dumps({"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64}}]}}]}).encode(),
        )

    gem = GeminiImageAdapter(transport=_gem_transport)
    gem_eng = _cloud_engine("gemini_image", require_approval=False)
    gem.probe(gem_eng)
    gem.render_panel(gem_eng, _build_render_req(tmp_path))
    assert all("key=" not in u and "AIzaSyAdversarialCanary123" not in u for u in gem_urls)
    assert all(h.get("x-goog-api-key") == "AIzaSyAdversarialCanary123" for h in gem_headers)


# ---------------------------------------------------------------------------
# 5. Non-Billable Probe Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adapter_name", ["fal_ai", "gemini_image", "openai_image"])
def test_probe_makes_zero_requests_when_key_missing_and_never_calls_billable_routes(
    monkeypatch: pytest.MonkeyPatch,
    adapter_name: str,
) -> None:
    """Missing key -> 0 HTTP calls; valid key -> strictly non-billable GET metadata only."""
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    calls: list[tuple[str, str]] = []

    def _spy_transport(req: urllib.request.Request, timeout: float) -> CloudHttpResponse:
        del timeout
        calls.append((req.get_method(), req.full_url))
        if adapter_name == "gemini_image":
            return CloudHttpResponse(status=200, body=json.dumps({"models": [{"name": "models/gemini-2.5-flash-image"}]}).encode())
        if adapter_name == "openai_image":
            return CloudHttpResponse(status=200, body=json.dumps({"data": [{"id": "gpt-image-1"}]}).encode())
        return CloudHttpResponse(status=404, body=b"not found")

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, *a, **kw: (calls.append((req.get_method(), req.full_url)), (_ for _ in ()).throw(AssertionError("unexpected urlopen")))[1],
    )

    adapter_cls = {
        "fal_ai": FalAIAdapter,
        "gemini_image": GeminiImageAdapter,
        "openai_image": OpenAIImageAdapter,
    }[adapter_name]
    adapter = adapter_cls(transport=_spy_transport)
    eng = _cloud_engine(adapter_name)

    # 1. Missing key -> 0 HTTP requests
    res_missing = adapter.probe(eng)
    assert res_missing.online is False
    assert res_missing.shared_secret_missing is True
    assert res_missing.secret_configured is False
    assert calls == []

    # 2. Valid key -> zero billable POST/inference routes
    monkeypatch.setenv(eng.api_key_env or "FAL_KEY", "test-valid-key")
    res_valid = adapter.probe(eng)
    assert res_valid.online is True
    assert res_valid.secret_configured is True

    # Also test default FalAIAdapter (transport=None) makes 0 requests on default endpoint
    if adapter_name == "fal_ai":
        default_fal = FalAIAdapter(transport=None)
        res_default = default_fal.probe(eng)
        assert res_default.online is True

    for method, url in calls:
        assert method == "GET", f"Billable/non-GET probe call: {method} {url}"
        assert ":generateContent" not in url
        assert "/images/generations" not in url
        assert "/images/edits" not in url
        assert "/requests" not in url


# ---------------------------------------------------------------------------
# 6. Multi-Ref Over-Cap Truncation, Geometry, Pattern Shadowing & Clean-Room
# ---------------------------------------------------------------------------


def _parse_multipart_image_filenames(body: bytes, content_type: str) -> list[tuple[str, str]]:
    match = re.search(r"boundary=([^\s;]+)", content_type)
    assert match, f"Missing boundary in {content_type}"
    boundary = match.group(1).encode("ascii")
    out: list[tuple[str, str]] = []
    for part in body.split(b"--" + boundary):
        if b"Content-Disposition:" not in part:
            continue
        header_blob = part.split(b"\r\n\r\n", 1)[0].decode("utf-8", errors="replace")
        name_m = re.search(r'name="([^"]+)"', header_blob)
        file_m = re.search(r'filename="([^"]+)"', header_blob)
        if name_m and file_m and name_m.group(1) in {"image", "image[]"}:
            out.append((name_m.group(1), file_m.group(1)))
    return out


def test_multi_ref_over_cap_truncation_and_priority_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """20 reference images truncate deterministically to exact adapter/model caps preserving priority order."""
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")

    refs: list[Path] = []
    b64_to_idx: dict[str, int] = {}
    for i in range(20):
        rp = _write_png(tmp_path / "refs" / f"ref_{i:02d}.png", 64, 64, ((i * 11) % 250, (i * 23) % 250, 120))
        refs.append(rp)
        raw_b64 = base64.b64encode(rp.read_bytes()).decode("ascii")
        # Record encoded PNG base64 produced by encode_image_png_bytes
        from panelpress.adapters.cloud_image import encode_image_png_bytes

        enc_b64 = base64.b64encode(encode_image_png_bytes(rp)).decode("ascii")
        b64_to_idx[enc_b64] = i
        del raw_b64

    # 1. fal_ai flux-kontext -> cap 4
    fal_kontext_calls: list[dict[str, Any]] = []
    fal_k = FalAIAdapter(poll_interval=0.01, transport=_success_transport_for("fal_ai", fal_kontext_calls))
    res_fk = fal_k.render_panel(
        _cloud_engine("fal_ai", default_model="fal-ai/flux-pro/kontext", require_approval=False),
        _build_render_req(tmp_path, model="fal-ai/flux-pro/kontext", reference_images=refs),
    )
    post_fk = json.loads(fal_kontext_calls[0]["data"].decode("utf-8"))
    sent_fk = [b64_to_idx[u.split("base64,", 1)[1]] for u in post_fk["image_urls"]]
    assert sent_fk == [0, 1, 2, 3]
    assert res_fk.metadata["reference_count"] == 4

    # 2. fal_ai flux-2 -> cap 10
    fal_2_calls: list[dict[str, Any]] = []
    fal_2 = FalAIAdapter(poll_interval=0.01, transport=_success_transport_for("fal_ai", fal_2_calls))
    res_f2 = fal_2.render_panel(
        _cloud_engine("fal_ai", default_model="fal-ai/flux-2-pro", require_approval=False),
        _build_render_req(tmp_path, model="fal-ai/flux-2-pro", reference_images=refs),
    )
    post_f2 = json.loads(fal_2_calls[0]["data"].decode("utf-8"))
    sent_f2 = [b64_to_idx[u.split("base64,", 1)[1]] for u in post_f2["image_urls"]]
    assert sent_f2 == list(range(10))
    assert res_f2.metadata["reference_count"] == 10

    # 3. gemini_image -> cap 14
    gem_calls: list[dict[str, Any]] = []
    gem = GeminiImageAdapter(transport=_success_transport_for("gemini_image", gem_calls))
    res_gem = gem.render_panel(
        _cloud_engine("gemini_image", require_approval=False),
        _build_render_req(tmp_path, model="gemini-2.5-flash-image", reference_images=refs),
    )
    post_gem = json.loads(gem_calls[0]["data"].decode("utf-8"))
    gem_parts = [p for p in post_gem["contents"][0]["parts"] if "inlineData" in p]
    sent_gem = [b64_to_idx[p["inlineData"]["data"]] for p in gem_parts]
    assert sent_gem == list(range(14))
    assert res_gem.metadata["reference_count"] == 14

    # 4. openai_image -> cap 16
    oai_calls: list[dict[str, Any]] = []
    oai = OpenAIImageAdapter(transport=_success_transport_for("openai_image", oai_calls))
    res_oai = oai.render_panel(
        _cloud_engine("openai_image", require_approval=False),
        _build_render_req(tmp_path, model="gpt-image-1", reference_images=refs),
    )
    mp_files = _parse_multipart_image_filenames(
        oai_calls[0]["data"],
        oai_calls[0]["headers"]["content-type"],
    )
    assert len(mp_files) == 16
    assert all(field == "image[]" for field, _ in mp_files)
    assert [fname for _, fname in mp_files] == [f"ref_{i}.png" for i in range(16)]
    assert res_oai.metadata["reference_count"] == 16

    # 5. Inpaint over-cap: init + mask + 20 refs -> Gemini caps at 14 total images (init + mask + 12 refs)
    init_path = _write_png(tmp_path / "init_cap.png", 128, 128)
    mask_path = _write_mask(tmp_path / "mask_cap.png", width=128, height=128, active_pixels=500)
    gem_inp_calls: list[dict[str, Any]] = []
    gem_inp = GeminiImageAdapter(transport=_success_transport_for("gemini_image", gem_inp_calls))
    gem_inp.inpaint_panel(
        _cloud_engine("gemini_image", require_approval=False),
        _build_inpaint_req(
            tmp_path,
            init_path=init_path,
            mask_path=mask_path,
            model="gemini-2.5-flash-image",
            reference_images=refs,
        ),
    )
    gem_inp_body = json.loads(gem_inp_calls[0]["data"].decode("utf-8"))
    gem_inp_imgs = [p for p in gem_inp_body["contents"][0]["parts"] if "inlineData" in p]
    assert len(gem_inp_imgs) == 14

    # 6. Inpaint over-cap: OpenAI caps at 16 total images (init + 15 refs) + 1 mask
    oai_inp_calls: list[dict[str, Any]] = []
    oai_inp = OpenAIImageAdapter(transport=_success_transport_for("openai_image", oai_inp_calls))
    oai_inp.inpaint_panel(
        _cloud_engine("openai_image", require_approval=False),
        _build_inpaint_req(
            tmp_path,
            init_path=init_path,
            mask_path=mask_path,
            model="gpt-image-1",
            reference_images=refs,
        ),
    )
    oai_inp_files = _parse_multipart_image_filenames(
        oai_inp_calls[0]["data"],
        oai_inp_calls[0]["headers"]["content-type"],
    )
    assert len(oai_inp_files) == 16
    assert oai_inp_files[0] == ("image[]", "init.png")
    assert [fn for _, fn in oai_inp_files[1:]] == [f"ref_{i}.png" for i in range(15)]

    # 7. Missing & duplicate ref paths are filtered/deduped cleanly before capping
    dedup_calls: list[dict[str, Any]] = []
    fal_dedup = FalAIAdapter(poll_interval=0.01, transport=_success_transport_for("fal_ai", dedup_calls))
    mixed_refs = [tmp_path / "does_not_exist.png", refs[2], refs[2], refs[0], refs[1]]
    fal_dedup.render_panel(
        _cloud_engine("fal_ai", default_model="fal-ai/flux-pro/kontext", require_approval=False),
        _build_render_req(tmp_path, model="fal-ai/flux-pro/kontext", reference_images=mixed_refs),
    )
    dedup_post = json.loads(dedup_calls[0]["data"].decode("utf-8"))
    assert [b64_to_idx[u.split("base64,", 1)[1]] for u in dedup_post["image_urls"]] == [2, 0, 1]


def test_gemini_google_api_key_fallback_and_unprobed_readiness_without_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`GEMINI_API_KEY` falls back to `GOOGLE_API_KEY`; `/api/engines` & `/api/health` report readiness without raw secret."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyFallbackCanary456")

    eng = _cloud_engine("gemini_image", engine_id="gem-fallback", api_key_env="")
    # EngineConfig with omitted api_key_env uses default GEMINI_API_KEY -> GOOGLE_API_KEY fallback
    eng_default = EngineConfig(
        id="gem-fallback",
        name="Gemini Fallback",
        role="image",
        adapter="gemini_image",
    )
    del eng
    _, client, _, _ = _setup_test_app(tmp_path, [eng_default], with_rendered_slot=False)

    r_eng = client.get("/api/engines")
    assert r_eng.status_code == 200
    assert "AIzaSyFallbackCanary456" not in r_eng.text
    item = r_eng.json()["engines"][0]
    assert item["secret_env"] == "GOOGLE_API_KEY"
    assert item["secret_configured"] is True

    r_hlth = client.get("/api/health")
    assert r_hlth.status_code == 200
    assert "AIzaSyFallbackCanary456" not in r_hlth.text
    h_item = r_hlth.json()["engines"][0]
    assert h_item["secret_env"] == "GOOGLE_API_KEY"
    assert h_item["secret_configured"] is True


@pytest.mark.parametrize("target_dims", [(1280, 1816), (768, 1344)])
def test_save_cloud_image_bytes_preserves_aspect_ratio_via_crop_center(
    tmp_path: Path,
    target_dims: tuple[int, int],
) -> None:
    """`save_cloud_image_bytes` crops 1024x1024 upstream images cleanly without stretching."""
    arr = np.zeros((1024, 1024, 3), dtype=np.uint8)
    # Paint far-left/far-right 140px strips bright red; center band pure blue
    arr[:, :140] = (255, 0, 0)
    arr[:, -140:] = (255, 0, 0)
    arr[:, 140:-140] = (0, 60, 220)
    buf = io.BytesIO()
    im = Image.fromarray(arr, mode="RGB")
    try:
        im.save(buf, format="PNG")
    finally:
        im.close()

    out = save_cloud_image_bytes(
        buf.getvalue(),
        tmp_path / f"fitted_{target_dims[0]}x{target_dims[1]}.png",
        target_dims[0],
        target_dims[1],
        crop_center=(0.5, 0.35),
    )
    with Image.open(out) as saved:
        assert saved.size == target_dims
        assert saved.mode == "RGB"
        saved_arr = np.asarray(saved)
        # Aspect ratio 1280/1816 ~ 0.705 -> crops ~151px off each side of 1024x1024.
        # If ImageOps.fit cropped rather than squashed, red side strips (x<140) are completely cropped away!
        red_pixels = int(np.count_nonzero((saved_arr[..., 0] > 180) & (saved_arr[..., 2] < 50)))
        assert red_pixels == 0, f"Expected crop_center fit to crop side margins, found {red_pixels} red pixels"


def test_model_registry_pattern_shadowing_safety() -> None:
    """Local checkpoints and text LLMs MUST NOT be misclassified as Wave 2 cloud image models."""
    reg = get_model_registry()
    cloud_ids = {"cloud_flux_kontext", "cloud_flux_2", "cloud_gemini_image", "cloud_gpt_image"}

    for non_cloud in ("my-kontext-local.safetensors", "flux-2-custom.gguf", "gemini-2.5-pro"):
        spec = reg.resolve(non_cloud)
        assert spec is None or spec.id not in cloud_ids, (
            f"{non_cloud!r} shadowed cloud spec {spec.id if spec else None}"
        )

    assert reg.resolve("fal-ai/flux-pro/kontext", adapter="fal_ai").id == "cloud_flux_kontext"  # type: ignore[union-attr]
    assert reg.resolve("fal-ai/flux-2-pro", adapter="fal_ai").id == "cloud_flux_2"  # type: ignore[union-attr]
    assert reg.resolve("gemini-2.5-flash-image", adapter="gemini_image").id == "cloud_gemini_image"  # type: ignore[union-attr]
    assert reg.resolve("gpt-image-1", adapter="openai_image").id == "cloud_gpt_image"  # type: ignore[union-attr]


def test_clean_room_studio_yaml_and_src_contain_no_tailscale_ips_or_real_keys() -> None:
    """`studio.yaml` and `src/panelpress/` contain zero raw Tailscale CGNAT IPs or real API keys."""
    tailscale_ip_re = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
    real_key_re = re.compile(
        r"(?:sk-proj-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|AIzaSy[A-Za-z0-9_-]{20,}|fal_[A-Za-z0-9_-]{20,})"
    )

    files_to_scan = [REPO_ROOT / "studio.yaml"]
    for ext in ("*.py", "*.yaml", "*.yml"):
        files_to_scan.extend(SRC_ROOT.rglob(ext))

    for fpath in files_to_scan:
        content = fpath.read_text(encoding="utf-8")
        ts_hits = tailscale_ip_re.findall(content)
        key_hits = real_key_re.findall(content)
        assert not ts_hits, f"Found raw Tailscale IP in {fpath}: {ts_hits}"
        assert not key_hits, f"Found real API key pattern in {fpath}"
