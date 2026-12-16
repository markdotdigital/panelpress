"""Milestone 4 tests: Centralized error handlers, OpenAPI response schemas, and Auth/CORS middleware."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from panelpress.app import create_app, parse_allowed_origins
from panelpress.models import ScriptLintReport, VlmQaReport
from panelpress.project_store import PendingPlansConflictError
from panelpress.render_service import EngineUnavailableError
from panelpress.script_lint import ScriptLintError

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"


def _make_client(tmp_path: Path) -> TestClient:
    base_cfg = tmp_path / "studio.yaml"
    base_cfg.write_text(BASE_STUDIO_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    app = create_app(
        config_path=base_cfg,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    return TestClient(app)


# ---------------------------------------------------------------------------
# OpenAPI response_model coverage & VlmQaReport alias preservation
# ---------------------------------------------------------------------------


def test_openapi_json_routes_have_typed_response_schemas(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    spec = resp.json()
    schemas = spec.get("components", {}).get("schemas", {})
    assert schemas, "OpenAPI components.schemas must not be empty"

    # Endpoints intentionally untyped / binary / streaming / 204 / variable JSON-RPC
    untyped_json_exempt = {
        ("GET", "/api/fonts/{filename}"),
        ("GET", "/api/projects/{slug}/stream"),
        ("GET", "/api/projects/{slug}/files/{rel_path}"),
        ("GET", "/api/projects/{slug}/export/pdf"),
        ("GET", "/api/projects/{slug}/export/cbz"),
        ("GET", "/api/projects/{slug}/export/webtoon"),
        ("GET", "/api/projects/{slug}/export/continuity"),
        ("GET", "/api/projects/{slug}/audio/playback"),
        ("POST", "/mcp"),
        ("DELETE", "/mcp"),
    }

    missing_or_untyped: list[str] = []
    for path, methods in spec.get("paths", {}).items():
        if not (path.startswith("/api/") or path == "/mcp"):
            continue
        for method_lower, op in methods.items():
            method = method_lower.upper()
            if (method, path) in untyped_json_exempt:
                continue
            responses = op.get("responses", {})
            ok_resp = responses.get("200") or responses.get("201")
            assert ok_resp is not None, f"Missing 200/201 response on {method} {path}"
            json_schema = ok_resp.get("content", {}).get("application/json", {}).get("schema")
            if not json_schema:
                missing_or_untyped.append(f"{method} {path} (no application/json schema)")
                continue
            ref = json_schema.get("$ref")
            if not ref:
                missing_or_untyped.append(f"{method} {path} (inline/untyped schema: {json_schema})")
                continue
            schema_name = ref.split("/")[-1]
            resolved = schemas.get(schema_name, {})
            if not resolved.get("properties"):
                missing_or_untyped.append(f"{method} {path} ({schema_name} has no properties)")

    assert not missing_or_untyped, f"Untyped JSON routes found: {missing_or_untyped}"

    # Verify 202 response documentation on approval/async routes
    for path in (
        "/api/projects/{slug}/slots/{slot_id}/render",
        "/api/projects/{slug}/slots/{slot_id}/inpaint",
        "/api/projects/{slug}/cast/{profile_id}/sheet",
        "/api/projects/{slug}/locations/{location_id}/sheet",
        "/api/projects/{slug}/plans/{plan_id}/approve",
        "/api/engines/{engine_id}/models/load",
    ):
        op_202 = spec["paths"][path]["post"]["responses"].get("202")
        assert op_202 is not None, f"Expected 202 OpenAPI response entry on POST {path}"


def test_vlm_qa_report_uses_passed_not_pass_on_wire(tmp_path: Path) -> None:
    """Routes using response_model= must serialize VlmQaReport.passed as 'passed', never 'pass'."""
    client = _make_client(tmp_path)
    create_resp = client.post(
        "/api/projects",
        json={"slug": "qa-wire-check", "title": "QA Wire Check", "page_count": 1},
    )
    assert create_resp.status_code == 201
    slot_id = next(iter(create_resp.json()["project"]["pages"][0]["slots"].values()))["slot_id"]

    # Render slot with blueprint-local so slot has an image
    render_resp = client.post(
        f"/api/projects/qa-wire-check/slots/{slot_id}/render",
        json={"prompt": "hero standing in alley", "engine_id": "blueprint-local"},
    )
    assert render_resp.status_code == 200
    render_payload = render_resp.json()
    slot_data = render_payload["slot"]
    assert slot_data["renders"][-1]["qa_report"] is None or "passed" in slot_data["renders"][-1]["qa_report"]

    # Inject a VlmQaReport into the project store and check GET /api/projects/{slug} & POST /qa
    store = client.app.state.project_store
    proj = store.get_project("qa-wire-check")
    proj.pages[0].slots[slot_id].renders[-1].qa_report = VlmQaReport(
        passed=True, score=95, vlm_mode="test"
    )
    store.save_project(proj)

    get_resp = client.get("/api/projects/qa-wire-check")
    assert get_resp.status_code == 200
    wire_qa = get_resp.json()["project"]["pages"][0]["slots"][slot_id]["renders"][-1]["qa_report"]
    assert wire_qa["passed"] is True
    assert "pass" not in wire_qa

    qa_resp = client.post(
        f"/api/projects/qa-wire-check/slots/{slot_id}/qa",
        json={"use_vlm": False},
    )
    assert qa_resp.status_code == 200
    qa_payload = qa_resp.json()
    assert "passed" in qa_payload["qa_report"]
    assert "pass" not in qa_payload["qa_report"]
    assert "passed" in qa_payload["slot"]["renders"][-1]["qa_report"]
    assert "pass" not in qa_payload["slot"]["renders"][-1]["qa_report"]


# ---------------------------------------------------------------------------
# Auth & CORS Middleware
# ---------------------------------------------------------------------------


def test_auth_and_cors_disabled_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PANELPRESS_API_TOKEN", raising=False)
    monkeypatch.delenv("PANELPRESS_ALLOWED_ORIGINS", raising=False)
    client = _make_client(tmp_path)

    r_projects = client.get("/api/projects", headers={"Origin": "http://localhost:5173"})
    assert r_projects.status_code == 200
    assert "access-control-allow-origin" not in {k.lower() for k in r_projects.headers}

    r_mcp = client.get("/mcp")
    assert r_mcp.status_code == 200


def test_bearer_auth_middleware_enforces_token_with_public_exemptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PANELPRESS_API_TOKEN", "secret-panel-token")
    monkeypatch.delenv("PANELPRESS_ALLOWED_ORIGINS", raising=False)
    client = _make_client(tmp_path)

    # Protected routes fail 401 when unauthenticated or wrong token
    for method, path in (
        ("GET", "/api/projects"),
        ("GET", "/api/engines"),
        ("GET", "/mcp"),
        ("POST", "/mcp"),
        ("GET", "/mcp/extra"),
    ):
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} should require bearer auth"
        assert resp.headers.get("www-authenticate") == "Bearer"

        bad = client.request(method, path, headers={"Authorization": "Bearer wrong-token"})
        assert bad.status_code == 401

    # Public paths stay accessible without token
    for pub_path in ("/api/health", "/llms.txt", "/openapi.json", "/docs", "/redoc", "/"):
        pub = client.get(pub_path)
        assert pub.status_code == 200, f"Public path {pub_path} returned {pub.status_code}"

    # Valid bearer token (case-insensitive scheme) succeeds
    ok_projects = client.get(
        "/api/projects",
        headers={"Authorization": "bearer secret-panel-token"},
    )
    assert ok_projects.status_code == 200

    ok_mcp = client.get(
        "/mcp",
        headers={"Authorization": "BEARER secret-panel-token"},
    )
    assert ok_mcp.status_code == 200


def test_cors_middleware_wraps_auth_and_exposes_mcp_session_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PANELPRESS_API_TOKEN", "cors-token")
    monkeypatch.setenv(
        "PANELPRESS_ALLOWED_ORIGINS",
        "http://localhost:5173, https://studio.example.com",
    )
    assert parse_allowed_origins("http://localhost:5173, https://studio.example.com") == [
        "http://localhost:5173",
        "https://studio.example.com",
    ]
    client = _make_client(tmp_path)

    # Preflight OPTIONS allowed without Bearer token and receives CORS headers
    preflight = client.options(
        "/mcp",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Mcp-Session-Id, Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "POST" in preflight.headers.get("access-control-allow-methods", "")

    # Even 401 from auth middleware gets CORS headers because CORS is outermost
    unauth = client.get("/api/projects", headers={"Origin": "https://studio.example.com"})
    assert unauth.status_code == 401
    assert unauth.headers.get("access-control-allow-origin") == "https://studio.example.com"
    assert "Mcp-Session-Id" in unauth.headers.get("access-control-expose-headers", "")

    # Authorized actual request also exposes Mcp-Session-Id
    authed = client.get(
        "/mcp",
        headers={"Origin": "http://localhost:5173", "Authorization": "Bearer cors-token"},
    )
    assert authed.status_code == 200
    assert authed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "Mcp-Session-Id" in authed.headers.get("access-control-expose-headers", "")

    # Disallowed origin does not receive Allow-Origin
    disallowed = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert disallowed.status_code == 200
    assert "access-control-allow-origin" not in {k.lower() for k in disallowed.headers}


# ---------------------------------------------------------------------------
# Centralized Exception Handlers & Preserved Route-Local Overrides
# ---------------------------------------------------------------------------


def test_centralized_handlers_and_local_overrides(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    create_resp = client.post(
        "/api/projects",
        json={"slug": "err-check", "title": "Error Check", "page_count": 1},
    )
    assert create_resp.status_code == 201
    slot_id = next(iter(create_resp.json()["project"]["pages"][0]["slots"].values()))["slot_id"]

    # Centralized ProjectNotFoundError -> 404
    r404 = client.get("/api/projects/does-not-exist-xyz")
    assert r404.status_code == 404

    # Centralized AgentBoundaryError -> 403
    r403 = client.post(
        "/api/engines",
        json={
            "id": "agent-created",
            "name": "Agent Created",
            "role": "image",
            "adapter": "blueprint",
            "endpoint": "http://127.0.0.1:8188",
            "from_tool": True,
        },
    )
    assert r403.status_code == 403

    # Centralized PendingPlansConflictError -> 409 with pending_plan_ids
    with patch.object(
        client.app.state.project_store,
        "delete_chat_thread",
        side_effect=PendingPlansConflictError(
            "Pending plans conflict",
            pending_plan_ids=["plan_a", "plan_b"],
        ),
    ):
        r409 = client.delete("/api/projects/err-check/chat/threads/main?expire_pending_plans=false")
        assert r409.status_code == 409
        assert r409.json()["pending_plan_ids"] == ["plan_a", "plan_b"]

    # Centralized ScriptLintError -> 422 with lint_report
    with patch(
        "panelpress.api.projects.approve_plan",
        side_effect=ScriptLintError(
            "blocking lint errors",
            report=ScriptLintReport(blocking_count=1, total_issues=1),
        ),
    ):
        r_lint = client.post("/api/projects/err-check/plans/p1/approve", json={})
        assert r_lint.status_code == 422
        assert r_lint.json()["detail"]["lint_report"]["blocking_count"] == 1

    # Local override: PermissionError -> 400 on cast sheet routes vs 403 on /files escape
    svc = client.app.state.render_service
    with patch.object(svc, "preview_cast_sheet", side_effect=PermissionError("bad cast sheet ref")):
        r_cast_perm = client.post(
            "/api/projects/err-check/cast/hero/sheet/preview",
            json={},
        )
        assert r_cast_perm.status_code == 400

    with patch(
        "panelpress.api.projects.approve_plan",
        side_effect=PermissionError("forbidden action"),
    ):
        r_plan_perm = client.post("/api/projects/err-check/plans/p1/approve", json={})
        assert r_plan_perm.status_code == 403

    r_files_perm = client.get("/api/projects/err-check/files/%2e%2e/%2e%2e/etc/passwd")
    assert r_files_perm.status_code == 403

    # Local override: EngineUnavailableError -> 503 on cast sheet vs 409 on slot render
    with patch.object(svc, "preview_cast_sheet", side_effect=EngineUnavailableError("offline")):
        r_cast_eng = client.post(
            "/api/projects/err-check/cast/hero/sheet/preview",
            json={},
        )
        assert r_cast_eng.status_code == 503

    with patch.object(svc, "render_slot", side_effect=EngineUnavailableError("offline")):
        r_slot_eng = client.post(
            f"/api/projects/err-check/slots/{slot_id}/render",
            json={"prompt": "test prompt"},
        )
        assert r_slot_eng.status_code == 409

    # Zero HTTP_422_UNPROCESSABLE_ENTITY references remain in src/panelpress
    src_root = REPO_ROOT / "src" / "panelpress"
    offenders: list[str] = []
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        if "HTTP_422_UNPROCESSABLE_ENTITY" in text:
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert not offenders, f"Deprecated HTTP_422_UNPROCESSABLE_ENTITY found in: {offenders}"

    # Triggering 422 validation errors emits no DeprecationWarning about HTTP_422_UNPROCESSABLE_ENTITY
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bad_req = client.post("/api/projects", json={"page_count": "not-an-int"})
        assert bad_req.status_code == 422
    dep_msgs = [
        str(w.message)
        for w in caught
        if "HTTP_422_UNPROCESSABLE_ENTITY" in str(w.message)
    ]
    assert not dep_msgs, f"Unexpected deprecation warnings: {dep_msgs}"


def test_playback_script_response_model_matches_dict_ambient_beds(tmp_path: Path) -> None:
    """Regression: PlaybackScriptResponse.ambient_beds must accept the dict returned by build_playback_script."""
    client = _make_client(tmp_path)
    create_resp = client.post(
        "/api/projects",
        json={"slug": "playback-wire", "title": "Playback Wire", "page_count": 1},
    )
    assert create_resp.status_code == 201
    patch_resp = client.patch(
        "/api/projects/playback-wire/pages/1",
        json={"slots": {"s1": {"balloons": [{"speaker": "Nova", "text": "Testing audio!"}]}}},
    )
    assert patch_resp.status_code == 200

    script_resp = client.get("/api/projects/playback-wire/playback/script")
    assert script_resp.status_code == 200
    payload = script_resp.json()
    assert payload["ok"] is True
    assert isinstance(payload["ambient_beds"], dict)
    assert payload["beat_count"] >= 1


def test_engine_model_download_response_model_accepts_sync_and_async_shapes(
    tmp_path: Path,
) -> None:
    """Regression: EngineModelDownloadResponse must accept sync payloads without 'status' and omit null fields."""
    client = _make_client(tmp_path)
    create_eng = client.post(
        "/api/engines",
        json={
            "id": "dt-dl-test",
            "name": "DT Download Test",
            "role": "image",
            "adapter": "draw_things_grpc",
            "endpoint": "127.0.0.1:7859",
        },
    )
    assert create_eng.status_code == 201

    sync_payload = {
        "ok": True,
        "job_id": "dl_sync123",
        "engine_id": "dt-dl-test",
        "model": "test_model.ckpt",
        "via": "grpc_upload",
        "bytes": 1024,
        "sha256": "abc123",
        "upload": {"ok": True, "filename": "test_model.ckpt", "bytes": 1024},
        "set_as_default": False,
        "companions_installed": [],
        "asset_kind": "checkpoint",
    }
    with patch("panelpress.api.engines.download_engine_model", return_value=sync_payload):
        r_sync = client.post(
            "/api/engines/dt-dl-test/models/download",
            json={"model": "test_model.ckpt", "download_url": "https://example.com/m.ckpt"},
        )
    assert r_sync.status_code == 200
    wire_sync = r_sync.json()
    assert wire_sync["via"] == "grpc_upload"
    assert "status" not in wire_sync
    assert "queued" not in wire_sync

    async_payload = {
        "ok": True,
        "queued": True,
        "job_id": "dl_async123",
        "engine_id": "dt-dl-test",
        "model": "test_model.ckpt",
        "asset_kind": "checkpoint",
        "status": "started",
        "companion_files": [],
    }
    with patch("panelpress.api.engines.download_engine_model", return_value=async_payload):
        r_async = client.post(
            "/api/engines/dt-dl-test/models/download",
            json={
                "model": "test_model.ckpt",
                "download_url": "https://example.com/m.ckpt",
                "async_download": True,
            },
        )
    assert r_async.status_code == 200
    wire_async = r_async.json()
    assert wire_async["status"] == "started"
    assert wire_async["queued"] is True

