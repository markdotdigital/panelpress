"""Slice 1 Track 1A security tests: Engine CRUD/Onboarding agent boundary & Locked Cast Upsert."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from panelpress.app import create_app
from panelpress.models import CastSheetQaReport, DeviceLimits, EngineConfig, GuardPolicy

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STUDIO_YAML = REPO_ROOT / "studio.yaml"

_AGENT_MARKER_CASES: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, str]]] = [
    ("body_from_tool", {"from_tool": True}, {}, {}),
    ("query_from_tool", {}, {"from_tool": "true"}, {}),
    ("body_human_confirmed_false", {"human_confirmed": False}, {}, {}),
    ("query_human_confirmed_false", {}, {"human_confirmed": "false"}, {}),
    ("body_source_showrunner", {"source": "showrunner"}, {}, {}),
    ("body_source_mcp", {"source": "mcp"}, {}, {}),
    ("query_source_agent", {}, {"source": "agent"}, {}),
    ("header_agent_caller", {}, {}, {"X-Agent-Caller": "1"}),
    ("header_tool_caller", {}, {}, {"X-Tool-Caller": "true"}),
    ("header_showrunner_tool", {}, {}, {"X-Showrunner-Tool": "yes"}),
    ("ua_panelpress_mcp_lower", {}, {}, {"User-Agent": "panelpress-mcp/0.1.0"}),
    ("ua_panelpress_mcp_mixed", {}, {}, {"User-Agent": "PanelPress-MCP/0.2.0"}),
]

_DELETE_MARKER_CASES: list[tuple[str, dict[str, Any], dict[str, str]]] = [
    ("query_from_tool", {"from_tool": "true"}, {}),
    ("query_human_confirmed_false", {"human_confirmed": "false"}, {}),
    ("query_source_showrunner", {"source": "showrunner"}, {}),
    ("query_source_mcp", {"source": "MCP"}, {}),
    ("header_agent_caller", {}, {"X-Agent-Caller": "1"}),
    ("header_tool_caller", {}, {"X-Tool-Caller": "1"}),
    ("header_showrunner_tool", {}, {"X-Showrunner-Tool": "1"}),
    ("ua_panelpress_mcp_lower", {}, {"User-Agent": "panelpress-mcp/0.1.0"}),
    ("ua_panelpress_mcp_mixed", {}, {"User-Agent": "PanelPress-MCP/0.2.0"}),
]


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


def _seed_protected_engine(app: Any, engine_id: str = "protected-dt") -> EngineConfig:
    eng = EngineConfig(
        id=engine_id,
        name="Protected Workstation",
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
            max_lease_minutes=240,
        ),
    )
    app.state.config_manager.upsert_engine(eng)
    return eng


# ---------------------------------------------------------------------------
# 1. Engine CRUD & Onboarding Agent Boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "body_extra", "query_params", "headers"),
    _AGENT_MARKER_CASES,
)
def test_create_engine_rejects_agent_markers_before_mutation(
    tmp_path: Path,
    label: str,
    body_extra: dict[str, Any],
    query_params: dict[str, Any],
    headers: dict[str, str],
) -> None:
    client, app = _make_app_client(tmp_path)
    payload: dict[str, Any] = {
        "id": "rogue-unguarded",
        "name": "Rogue Unguarded",
        "role": "image",
        "adapter": "comfyui",
        "endpoint": "http://127.0.0.1:8188",
        "guard_policy": {"require_human_approval": False},
        **body_extra,
    }
    resp = client.post(
        "/api/engines",
        json=payload,
        params=query_params,
        headers=headers,
    )
    assert resp.status_code == 403, f"{label}: expected 403, got {resp.status_code} ({resp.text})"
    assert app.state.config_manager.get_engine("rogue-unguarded") is None


@pytest.mark.parametrize(
    ("label", "body_extra", "query_params", "headers"),
    _AGENT_MARKER_CASES,
)
def test_patch_engine_blocks_guard_policy_tampering_for_agents(
    tmp_path: Path,
    label: str,
    body_extra: dict[str, Any],
    query_params: dict[str, Any],
    headers: dict[str, str],
) -> None:
    client, app = _make_app_client(tmp_path)
    _seed_protected_engine(app, "protected-dt")

    resp = client.patch(
        "/api/engines/protected-dt",
        json={
            "guard_policy": {"require_human_approval": False, "require_ac": False},
            **body_extra,
        },
        params=query_params,
        headers=headers,
    )
    assert resp.status_code == 403, f"{label}: expected 403, got {resp.status_code} ({resp.text})"

    eng = app.state.config_manager.get_engine("protected-dt")
    assert eng is not None
    assert eng.guard_policy is not None
    assert eng.guard_policy.require_human_approval is True
    assert eng.guard_policy.require_ac is True


@pytest.mark.parametrize(
    ("label", "query_params", "headers"),
    _DELETE_MARKER_CASES,
)
def test_delete_engine_rejects_agent_markers_before_409_or_delete(
    tmp_path: Path,
    label: str,
    query_params: dict[str, Any],
    headers: dict[str, str],
) -> None:
    client, app = _make_app_client(tmp_path)
    _seed_protected_engine(app, "protected-dt")

    # Even blueprint-local must return 403 (boundary check runs before 409 check)
    r_bp = client.delete(
        "/api/engines/blueprint-local",
        params=query_params,
        headers=headers,
    )
    assert r_bp.status_code == 403, f"{label} blueprint-local: expected 403, got {r_bp.status_code}"

    r_dt = client.delete(
        "/api/engines/protected-dt",
        params=query_params,
        headers=headers,
    )
    assert r_dt.status_code == 403, f"{label} protected-dt: expected 403, got {r_dt.status_code}"
    assert app.state.config_manager.get_engine("protected-dt") is not None


@pytest.mark.parametrize(
    ("label", "body_extra", "query_params", "headers"),
    _AGENT_MARKER_CASES,
)
def test_onboarding_apply_rejects_agent_markers_before_mutation(
    tmp_path: Path,
    label: str,
    body_extra: dict[str, Any],
    query_params: dict[str, Any],
    headers: dict[str, str],
) -> None:
    client, app = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "onboard-test", "title": "Onboard Test"})

    payload: dict[str, Any] = {
        "profile": "pc_gpu_comfyui",
        "probe_applied": False,
        "set_project_defaults_slug": "onboard-test",
        "engines": [
            {
                "id": "agent-comfy",
                "name": "Agent ComfyUI",
                "role": "image",
                "adapter": "comfyui",
                "endpoint": "http://127.0.0.1:8188",
            }
        ],
        **body_extra,
    }
    resp = client.post(
        "/api/onboarding/apply",
        json=payload,
        params=query_params,
        headers=headers,
    )
    assert resp.status_code == 403, f"{label}: expected 403, got {resp.status_code} ({resp.text})"
    assert app.state.config_manager.get_engine("agent-comfy") is None
    proj = app.state.project_store.get_project("onboard-test")
    assert proj.default_image_engine_id == "blueprint-local"


def test_human_engine_crud_and_onboarding_still_succeed(tmp_path: Path) -> None:
    client, app = _make_app_client(tmp_path)

    # Human create with guard_policy
    r_create = client.post(
        "/api/engines",
        json={
            "id": "human-comfy",
            "name": "Human ComfyUI",
            "role": "image",
            "adapter": "comfyui",
            "endpoint": "http://127.0.0.1:8188",
            "guard_policy": {
                "require_human_approval": True,
                "require_ac": True,
            },
        },
    )
    assert r_create.status_code == 201, r_create.text
    assert r_create.json()["engine"]["guard_policy"]["require_human_approval"] is True

    # Human patch updating guard_policy
    r_patch = client.patch(
        "/api/engines/human-comfy",
        json={"guard_policy": {"require_human_approval": False}},
    )
    assert r_patch.status_code == 200, r_patch.text
    assert r_patch.json()["engine"]["guard_policy"]["require_human_approval"] is False
    assert r_patch.json()["engine"]["guard_policy"]["require_ac"] is True

    # Human delete (custom engine -> 200; blueprint-local -> 409)
    r_del_bp = client.delete("/api/engines/blueprint-local")
    assert r_del_bp.status_code == 409

    r_del = client.delete("/api/engines/human-comfy")
    assert r_del.status_code == 200
    assert r_del.json()["deleted_id"] == "human-comfy"

    # Human onboarding apply
    r_onboard = client.post(
        "/api/onboarding/apply",
        json={
            "profile": "mac_silicon",
            "probe_applied": False,
            "engines": [
                {
                    "id": "human-mlx",
                    "name": "Human MLX",
                    "role": "writer",
                    "adapter": "mlx_local",
                    "endpoint": "local://mlx",
                }
            ],
        },
    )
    assert r_onboard.status_code == 200, r_onboard.text
    assert app.state.config_manager.get_engine("human-mlx") is not None


# ---------------------------------------------------------------------------
# 2. Locked Cast Upsert (`PUT /api/projects/{slug}/cast/{profile_id}`)
# ---------------------------------------------------------------------------


def test_put_cast_member_creates_updates_and_preserves_sheet_metadata(
    tmp_path: Path,
) -> None:
    client, app = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "cast-lock", "title": "Cast Lock"})

    # 1. Create via PUT
    r_create = client.put(
        "/api/projects/cast-lock/cast/nova-lin",
        json={
            "name": "Nova Lin",
            "canonical_hair_lock": "jet-black bob with cyan underdye",
            "palette_locks": ["#00CEC9", "#12141A"],
            "default_wardrobe": "cropped charcoal bomber",
            "lora_name": "nova_v1.safetensors",
            "lora_strength": 0.85,
            "voice_ref_audio_path": "audio/nova_ref.wav",
            "sheet_layout": "turnaround",
            "sheet_pose": "a_pose",
        },
    )
    assert r_create.status_code == 200, r_create.text
    data = r_create.json()
    assert data["ok"] is True
    assert data["profile_id"] == "nova-lin"
    assert data["cast_member"]["name"] == "Nova Lin"
    assert data["cast_member"]["lora_name"] == "nova_v1.safetensors"
    assert data["project"]["cast"]["nova-lin"]["lora_strength"] == 0.85

    # Attach sheet_paths, variant_sheets, sheet_generation_count, latest_sheet_qa
    store = app.state.project_store
    with store.get_lock("cast-lock"):
        proj = store.get_project("cast-lock")
        member = proj.cast["nova-lin"]
        member.sheet_paths = ["cast/nova-lin_sheet_1.png"]
        member.variant_sheets = {"winter": ["cast/nova-lin_winter.png"]}
        member.sheet_generation_count = 3
        member.latest_sheet_qa = CastSheetQaReport(
            passed=True,
            score=96,
            sheet_path="cast/nova-lin_sheet_1.png",
        )
        store.save_project(proj)

    # 2. Partial update preserves omitted fields AND sheet_paths/variant_sheets/count/QA
    r_upd = client.put(
        "/api/projects/cast-lock/cast/nova-lin",
        json={"default_wardrobe": "neon rain slicker"},
    )
    assert r_upd.status_code == 200, r_upd.text
    upd_m = r_upd.json()["cast_member"]
    assert upd_m["name"] == "Nova Lin"
    assert upd_m["canonical_hair_lock"] == "jet-black bob with cyan underdye"
    assert upd_m["palette_locks"] == ["#00CEC9", "#12141A"]
    assert upd_m["default_wardrobe"] == "neon rain slicker"
    assert upd_m["lora_name"] == "nova_v1.safetensors"
    assert upd_m["voice_ref_audio_path"] == "audio/nova_ref.wav"
    assert upd_m["sheet_paths"] == ["cast/nova-lin_sheet_1.png"]
    assert upd_m["variant_sheets"] == {"winter": ["cast/nova-lin_winter.png"]}
    assert upd_m["sheet_generation_count"] == 3
    assert upd_m["latest_sheet_qa"]["score"] == 96

    # 3. Nullable fields can be explicitly cleared with None
    r_clear = client.put(
        "/api/projects/cast-lock/cast/nova-lin",
        json={"lora_name": None, "voice_ref_audio_path": None},
    )
    assert r_clear.status_code == 200, r_clear.text
    cleared_m = r_clear.json()["cast_member"]
    assert cleared_m["lora_name"] is None
    assert cleared_m["voice_ref_audio_path"] is None
    assert cleared_m["sheet_paths"] == ["cast/nova-lin_sheet_1.png"]
    assert cleared_m["sheet_generation_count"] == 3


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "canonical_hair_lock",
        "palette_locks",
        "negative_hair_bans",
        "default_wardrobe",
        "accessories",
        "voice_description",
        "voice_ref_text",
        "lora_strength",
        "art_style",
        "sheet_layout",
        "sheet_pose",
        "sheet_notes",
    ],
)
def test_put_cast_member_rejects_null_on_non_nullable_fields(
    tmp_path: Path, field: str
) -> None:
    client, _ = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "null-cast", "title": "Null Cast"})
    client.put("/api/projects/null-cast/cast/hero", json={"name": "Hero"})

    resp = client.put("/api/projects/null-cast/cast/hero", json={field: None})
    assert resp.status_code in (400, 422), f"Expected 400/422 for {field}=None, got {resp.status_code}"


def test_put_cast_member_validation_errors(tmp_path: Path) -> None:
    client, _ = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "val-cast", "title": "Val Cast"})

    # Missing name on create -> 400
    r_no_name = client.put("/api/projects/val-cast/cast/new-char", json={"default_wardrobe": "coat"})
    assert r_no_name.status_code == 400

    # Whitespace-only name on create -> 400
    r_blank = client.put("/api/projects/val-cast/cast/new-char", json={"name": "   "})
    assert r_blank.status_code == 400

    # Invalid profile_id -> 400
    r_bad_id = client.put("/api/projects/val-cast/cast/-invalid!", json={"name": "Bad"})
    assert r_bad_id.status_code == 400

    # Missing project -> 404
    r_missing = client.put("/api/projects/no-such-proj/cast/hero", json={"name": "Hero"})
    assert r_missing.status_code == 404


def test_concurrent_cast_upserts_do_not_clobber_fields_or_sheets(tmp_path: Path) -> None:
    client, app = _make_app_client(tmp_path)
    client.post("/api/projects", json={"slug": "race-cast", "title": "Race Cast"})
    client.put("/api/projects/race-cast/cast/nova", json={"name": "Nova"})

    store = app.state.project_store
    with store.get_lock("race-cast"):
        proj = store.get_project("race-cast")
        proj.cast["nova"].sheet_paths = ["cast/nova_sheet.png"]
        proj.cast["nova"].sheet_generation_count = 2
        proj.cast["nova"].latest_sheet_qa = CastSheetQaReport(
            passed=True,
            score=91,
            sheet_path="cast/nova_sheet.png",
        )
        store.save_project(proj)

    def update_field(payload: dict[str, Any]) -> int:
        resp = client.put("/api/projects/race-cast/cast/nova", json=payload)
        return resp.status_code

    patches = [
        {"canonical_hair_lock": "cobalt ponytail"},
        {"default_wardrobe": "silver flight jacket"},
        {"accessories": "brass goggles"},
        {"voice_description": "calm alto"},
        {"sheet_notes": "keep scar on left cheek"},
        {"art_style": "clean ink lineart"},
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(update_field, patches))

    assert all(code == 200 for code in statuses)

    final_proj = store.get_project("race-cast")
    final_member = final_proj.cast["nova"]
    assert final_member.name == "Nova"
    assert final_member.canonical_hair_lock == "cobalt ponytail"
    assert final_member.default_wardrobe == "silver flight jacket"
    assert final_member.accessories == "brass goggles"
    assert final_member.voice_description == "calm alto"
    assert final_member.sheet_notes == "keep scar on left cheek"
    assert final_member.art_style == "clean ink lineart"
    assert final_member.sheet_paths == ["cast/nova_sheet.png"]
    assert final_member.sheet_generation_count == 2
    assert final_member.latest_sheet_qa is not None
    assert final_member.latest_sheet_qa.score == 91
