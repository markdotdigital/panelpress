"""Unit tests for M1: ActionPlan/Snapshot persistence, multimodal VLM adapters, QA service & auto-reroll."""

from __future__ import annotations

import ast
import base64
import json
import threading
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
)
from panelpress.adapters.blueprint import BlueprintAdapter, _synthesize_blueprint_image
from panelpress.adapters.tiiny import _ART_MODE_STATE, TiinyAdapter, TiinyBusyError
from panelpress.adapters.writer import (
    VLM_HEURISTIC_TOKENS,
    LMStudioAdapter,
    OllamaAdapter,
    OpenAICompatAdapter,
    _encode_image_to_b64_and_data_url,
    prepare_ollama_messages,
    prepare_openai_multimodal_messages,
)
from panelpress.app import create_app
from panelpress.models import (
    ActionPlan,
    ActionPlanApproveRequest,
    ActionPlanRejectRequest,
    CastMember,
    EngineConfig,
    GuardPolicy,
    PlannedAction,
    ProjectState,
    ShowrunnerTurnRequest,
    SlotQaRequest,
    VlmQaReport,
)
from panelpress.project_store import (
    ActionPlanNotFoundError,
    ActionPlanStateError,
    ProjectStore,
)
from panelpress.qa_service import (
    QaImageValidationError,
    _discover_vlm_candidates,
    audit_panel_image,
    run_slot_qa,
)
from panelpress.render_service import (
    RenderCancelledError,
    detect_face_and_eye_regions,
    extract_512_audit_crop,
)


def _make_structured_png(path: Path, size: tuple[int, int] = (768, 896)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (28, 36, 56))
    draw = ImageDraw.Draw(im)
    for x in range(0, size[0], 64):
        draw.line([(x, 0), (x, size[1])], fill=(90, 130, 190), width=2)
    for y in range(0, size[1], 64):
        draw.line([(0, y), (size[0], y)], fill=(180, 90, 120), width=2)
    draw.rectangle(
        [
            max(8, size[0] // 6),
            max(8, size[1] // 6),
            max(16, size[0] - max(8, size[0] // 6)),
            max(16, size[1] - max(8, size[1] // 6)),
        ],
        outline=(230, 210, 140),
        width=4,
    )
    im.save(path, format="PNG")
    return path


def _make_face_png_at(
    path: Path,
    x_range: tuple[float, float] = (0.16, 0.38),
    y_range: tuple[float, float] = (0.14, 0.36),
    size: tuple[int, int] = (768, 896),
) -> Path:
    """Create a synthetic character panel with a warm skin-tone face at the given normalized box."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (22, 28, 44))
    draw = ImageDraw.Draw(im)
    for x in range(0, size[0], 96):
        draw.line([(x, 0), (x, size[1])], fill=(42, 54, 80), width=2)
    fx0, fy0 = int(size[0] * x_range[0]), int(size[1] * y_range[0])
    fx1, fy1 = int(size[0] * x_range[1]), int(size[1] * y_range[1])
    draw.ellipse([fx0, fy0, fx1, fy1], fill=(232, 184, 152), outline=(40, 26, 20), width=3)
    ew = max(4, (fx1 - fx0) // 6)
    eh = max(4, (fy1 - fy0) // 8)
    ey = fy0 + (fy1 - fy0) // 3
    draw.ellipse([fx0 + ew, ey, fx0 + ew * 2, ey + eh], fill=(20, 24, 38))
    draw.ellipse([fx1 - ew * 2, ey, fx1 - ew, ey + eh], fill=(20, 24, 38))
    im.save(path, format="PNG")
    return path


def _make_face_png(path: Path, size: tuple[int, int] = (768, 896)) -> Path:
    """Create a synthetic character panel with a clearly off-center warm skin-tone face region."""
    return _make_face_png_at(path, (0.16, 0.38), (0.14, 0.36), size=size)


def _make_flat_png(path: Path, color: tuple[int, int, int] = (0, 0, 0), size: tuple[int, int] = (768, 896)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_test_client(tmp_path: Path) -> TestClient:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n"
        "    default_model: blueprint-grid-v1\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
    )
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Persistence, Schemas & ProjectStore ActionPlan / PageSnapshot CRUD
# ---------------------------------------------------------------------------


def test_schemas_backward_compat_and_clamping() -> None:
    # Legacy VlmQaReport without created_at deserializes cleanly
    rep = VlmQaReport.model_validate({"pass": True, "score": 91})
    assert rep.passed is True
    assert rep.created_at.endswith("Z")

    # Legacy ProjectState JSON without action_plans defaults to []
    legacy_project = ProjectState.model_validate(
        {
            "slug": "legacy-proj",
            "title": "Legacy",
            "pages": [{"page_number": 1, "template_id": "escalation_hero_insets"}],
        }
    )
    assert legacy_project.action_plans == []

    # ActionPlan cap at 40
    plans = [
        ActionPlan(plan_id=f"plan_{i}", summary=f"Plan {i}", autonomy_level=2)
        for i in range(55)
    ]
    capped_proj = ProjectState(
        slug="cap-proj",
        pages=[{"page_number": 1, "template_id": "escalation_hero_insets"}],
        action_plans=plans,
    )
    assert len(capped_proj.action_plans) == 40
    assert capped_proj.action_plans[0].plan_id == "plan_15"
    assert capped_proj.action_plans[-1].plan_id == "plan_54"

    # Request clamping
    assert ShowrunnerTurnRequest().max_steps == 14
    assert ShowrunnerTurnRequest(max_steps=0).max_steps == 1
    assert ShowrunnerTurnRequest(max_steps=99).max_steps == 18
    assert SlotQaRequest().max_rerolls == 2
    assert SlotQaRequest(max_rerolls=-5).max_rerolls == 0
    assert SlotQaRequest(max_rerolls=9).max_rerolls == 3
    assert ActionPlanApproveRequest().edited_actions == {}
    assert ActionPlanRejectRequest(reason="nope").reason == "nope"


def test_project_store_action_plan_crud_and_snapshots(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    store.create_project(slug="qa-store", title="QA Store")

    assert store.list_action_plans("qa-store") == []
    with pytest.raises(ActionPlanNotFoundError):
        store.get_action_plan("qa-store", "missing-plan")

    # Snapshot cap at 20 with reason="showrunner_apply"
    for _idx in range(25):
        snap, _ = store.record_page_snapshot("qa-store", 1, reason="showrunner_apply")
        assert snap.reason == "showrunner_apply"
    proj_after_snaps = store.get_project("qa-store")
    assert len(proj_after_snaps.pages[0].snapshots) == 20
    assert all(s.reason == "showrunner_apply" for s in proj_after_snaps.pages[0].snapshots)

    # Save 45 plans -> caps at 40, upsert preserves position
    for i in range(45):
        p = ActionPlan(
            plan_id=f"pl_{i:02d}",
            summary=f"Summary {i}",
            autonomy_level=3,
            actions=[
                PlannedAction(
                    action_id=f"act_{i}",
                    kind="edit_text_prompt",
                    target_page=1,
                    target_slot_id="s1",
                    summary="Update chunk",
                    tool_name="update_panel_slot",
                )
            ],
        )
        store.save_action_plan("qa-store", p)

    listed = store.list_action_plans("qa-store")
    assert len(listed) == 40
    assert listed[0].plan_id == "pl_05"

    # Upsert existing plan
    updated_p, _ = store.save_action_plan(
        "qa-store",
        ActionPlan(plan_id="pl_10", summary="Updated Summary 10", autonomy_level=4),
    )
    assert updated_p.summary == "Updated Summary 10"
    assert len(store.list_action_plans("qa-store")) == 40

    # Patch project preserves action_plans
    patched = store.patch_project("qa-store", {"title": "Renamed Title"})
    assert patched.title == "Renamed Title"
    assert len(patched.action_plans) == 40

    # Status transition + guard
    approved, _ = store.update_action_plan_status(
        "qa-store",
        "pl_10",
        "applied",
        allowed_from={"proposed", "approved"},
    )
    assert approved.status == "applied"
    with pytest.raises(ActionPlanStateError):
        store.update_action_plan_status(
            "qa-store",
            "pl_10",
            "rejected",
            allowed_from={"proposed"},
        )


# ---------------------------------------------------------------------------
# 2. Multimodal Adapter Support (LM Studio, Ollama, OpenAI-Compat, Tiiny)
# ---------------------------------------------------------------------------


def test_multimodal_message_normalization_and_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "gemma-3" in VLM_HEURISTIC_TOKENS
    img_path = _make_structured_png(tmp_path / "panel.png", (512, 512))
    raw_bytes = img_path.read_bytes()
    b64_str = base64.b64encode(raw_bytes).decode("ascii")

    base_msgs = [
        {"role": "system", "content": "Inspect image"},
        {"role": "user", "content": "Rate this panel"},
    ]

    # Long raw base64 string must NOT trigger OSError: File name too long
    huge_b64 = b64_str * 12
    oa_msgs = prepare_openai_multimodal_messages(base_msgs, images=[img_path, huge_b64])
    assert isinstance(oa_msgs[1]["content"], list)
    assert oa_msgs[1]["content"][0] == {"type": "text", "text": "Rate this panel"}
    assert oa_msgs[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert oa_msgs[1]["content"][2]["image_url"]["url"].startswith("data:image/png;base64,")
    # Original list not mutated
    assert isinstance(base_msgs[1]["content"], str)

    # Ollama translates both OpenAI image_url blocks and images kwarg to raw base64 + str content
    ol_from_oa = prepare_ollama_messages(oa_msgs)
    assert isinstance(ol_from_oa[1]["content"], str)
    assert ol_from_oa[1]["content"] == "Rate this panel"
    assert len(ol_from_oa[1]["images"]) == 2
    assert not ol_from_oa[1]["images"][0].startswith("data:")

    ol_from_kw = prepare_ollama_messages(base_msgs, images=[raw_bytes])
    assert ol_from_kw[1]["images"] == [b64_str]

    # LMStudioAdapter.chat never sends response_format and includes image_url parts
    lms_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._body = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        del timeout
        payload = json.loads(req.data.decode("utf-8"))
        lms_payloads.append(payload)
        return _FakeResp({"model": payload["model"], "choices": [{"message": {"content": '{"pass": true, "score": 95}'}}]})

    monkeypatch.setattr(
        LMStudioAdapter,
        "_discover_for_engine",
        lambda self, eng, timeout=1.5: {
            "up": True,
            "url": "http://127.0.0.1:1234",
            "models": ["qwen2.5-vl-7b"],
            "loaded_models": ["qwen2.5-vl-7b"],
            "vlm_models": ["qwen2.5-vl-7b"],
        },
    )
    monkeypatch.setattr("panelpress.adapters.writer.ensure_lmstudio_model_loaded", lambda *a, **kw: True)
    monkeypatch.setattr("panelpress.adapters.writer.urllib.request.urlopen", _fake_urlopen)

    lms_eng = EngineConfig(
        id="lms-1",
        name="LM Studio",
        role="writer",
        adapter="lm_studio",
        endpoint="http://127.0.0.1:1234",
    )
    lms_reply = LMStudioAdapter().chat(
        lms_eng,
        base_msgs,
        model="qwen2.5-vl-7b",
        images=[img_path],
        json_mode=True,
    )
    assert "response_format" not in lms_payloads[-1]
    assert isinstance(lms_payloads[-1]["messages"][1]["content"], list)
    assert lms_reply["mode"] == "lm_studio"

    # OllamaAdapter.chat sends string content + images list
    ol_payloads: list[dict[str, Any]] = []

    def _fake_ol_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        del timeout
        payload = json.loads(req.data.decode("utf-8"))
        ol_payloads.append(payload)
        return _FakeResp({"model": payload["model"], "message": {"content": '{"pass": true, "score": 90}'}})

    monkeypatch.setattr(
        OllamaAdapter,
        "probe",
        lambda self, eng: EngineProbeResult(
            engine_id=eng.id,
            adapter="ollama",
            status="online",
            online=True,
            url="http://127.0.0.1:11434",
            models=["gemma-3:12b"],
            vlm_models=["gemma-3:12b"],
        ),
    )
    monkeypatch.setattr("panelpress.adapters.writer.urllib.request.urlopen", _fake_ol_urlopen)
    ol_eng = EngineConfig(
        id="ol-1",
        name="Ollama",
        role="writer",
        adapter="ollama",
        endpoint="http://127.0.0.1:11434",
    )
    ol_reply = OllamaAdapter().chat(ol_eng, oa_msgs, model="gemma-3:12b", json_mode=True)
    assert ol_reply["mode"] == "ollama"
    assert ol_payloads[-1]["format"] == "json"
    assert isinstance(ol_payloads[-1]["messages"][1]["content"], str)
    assert len(ol_payloads[-1]["messages"][1]["images"]) == 2

    # OpenAICompatAdapter.chat
    oa_eng = EngineConfig(
        id="oa-1",
        name="OpenAI Compat",
        role="writer",
        adapter="openai_compat",
        endpoint="http://127.0.0.1:8000",
    )
    oa_reply = OpenAICompatAdapter().chat(oa_eng, base_msgs, model="gpt-4o", images=[img_path])
    assert oa_reply["mode"] == "openai_compat"

    # TiinyAdapter.chat: enable_thinking=False + TiinyBusyError when Art Mode active
    tiiny_eng = EngineConfig(
        id="tiiny-1",
        name="Tiiny NPU",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:8001",
    )
    tiiny_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "panelpress.adapters.tiiny.discover_tiiny",
        lambda **kw: {
            "up": True,
            "url": "http://127.0.0.1:8001",
            "chat_models": ["qwen3.5-4b"],
            "running_models": ["qwen3.5-4b"],
            "running_chat_models": ["qwen3.5-4b"],
            "model_npu_map": {},
        },
    )
    monkeypatch.setattr(
        "panelpress.adapters.tiiny.call_tiiny_chat",
        lambda **kw: tiiny_calls.append(kw) or {"model": kw["model"], "raw_content": "ok", "tool_calls": []},
    )
    tiiny_adapter = TiinyAdapter()
    t_reply = tiiny_adapter.chat(tiiny_eng, base_msgs, images=[img_path])
    assert t_reply["mode"] == "tiiny_ai"
    assert tiiny_calls[-1]["enable_thinking"] is False
    assert isinstance(tiiny_calls[-1]["messages"][1]["content"], list)

    prev_depth = _ART_MODE_STATE.get("depth", 0)
    _ART_MODE_STATE["depth"] = 1
    try:
        with pytest.raises(TiinyBusyError):
            tiiny_adapter.chat(tiiny_eng, base_msgs, images=[img_path])
    finally:
        _ART_MODE_STATE["depth"] = prev_depth


# ---------------------------------------------------------------------------
# 3. Deterministic CV, Face Auto-Center, 6-Point VLM Critic & Fallbacks
# ---------------------------------------------------------------------------


def test_deterministic_cv_and_crop_center_preservation(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    client.post("/api/projects", json={"slug": "cv-proj", "title": "CV Project"})

    # Render via blueprint so s1 has a valid 768x896 render
    r = client.post("/api/projects/cv-proj/slots/s1/render", json={})
    assert r.status_code == 200

    # Replace active render image with structured non-face image (offline writer -> local_fallback_offline)
    pdir = store.project_dir("cv-proj")
    proj = store.get_project("cv-proj")
    active_rel = proj.pages[0].slots["s1"].renders[0].image_path
    _make_structured_png(pdir / active_rel, (768, 896))

    qa_res = client.post("/api/projects/cv-proj/slots/s1/qa", json={"use_vlm": False})
    assert qa_res.status_code == 200
    body = qa_res.json()
    assert body["qa_report"]["passed"] is True
    assert body["qa_report"]["score"] == 92
    assert body["qa_report"]["latent_aligned_64px"] is True
    assert body["qa_report"]["vlm_mode"] == "deterministic_local"
    assert body["qa_report"]["std_luma"] > 3.5
    assert body["qa_report"]["edge_energy"] > 0.0

    # Non-64px panel -> fails deterministic check
    _make_structured_png(pdir / active_rel, (700, 700))
    qa_non64 = client.post("/api/projects/cv-proj/slots/s1/qa", json={"use_vlm": False})
    assert qa_non64.status_code == 200
    assert qa_non64.json()["qa_report"]["passed"] is False
    assert "non_64px_dimensions_700x700" in qa_non64.json()["qa_report"]["defects"]

    # Blank/flat canvas -> blank_or_flat_canvas
    _make_flat_png(pdir / active_rel, (0, 0, 0), (768, 896))
    qa_flat = client.post("/api/projects/cv-proj/slots/s1/qa", json={"use_vlm": False})
    assert qa_flat.status_code == 200
    assert qa_flat.json()["qa_report"]["passed"] is False
    assert "blank_or_flat_canvas" in qa_flat.json()["qa_report"]["defects"]
    assert qa_flat.json()["qa_report"]["reroll_recommended"] is True

    # <512x512 panel -> 422
    _make_structured_png(pdir / active_rel, (256, 256))
    # Remove cached crop so QA validates source size on crop extraction/metrics
    crop_rel = proj.pages[0].slots["s1"].renders[0].crop_512_path
    if crop_rel:
        (pdir / crop_rel).unlink(missing_ok=True)
    qa_small = client.post("/api/projects/cv-proj/slots/s1/qa", json={"use_vlm": False})
    assert qa_small.status_code == 422

    # Corrupt image -> 422
    (pdir / active_rel).write_bytes(b"not-a-png")
    qa_corrupt = client.post("/api/projects/cv-proj/slots/s1/qa", json={"use_vlm": False})
    assert qa_corrupt.status_code == 422

    # Face-centered crop auto-update vs user-set preservation
    face_img = _make_face_png(pdir / active_rel, (768, 896))
    det_res = detect_face_and_eye_regions(face_img)
    assert isinstance(det_res, dict)
    assert det_res.get("face_bbox") is not None
    assert det_res.get("recommended_crop_center") is not None

    qa_face = client.post("/api/projects/cv-proj/slots/s1/qa", json={"use_vlm": False})
    assert qa_face.status_code == 200
    new_cc = qa_face.json()["slot"]["crop_center"]
    assert tuple(round(x, 2) for x in new_cc) != (0.5, 0.35)

    # User explicitly sets crop_center -> QA preserves it
    crop_set = client.post(
        "/api/projects/cv-proj/slots/s1/crop",
        json={"crop_center": [0.2, 0.8]},
    )
    assert crop_set.status_code == 200
    qa_preserve = client.post("/api/projects/cv-proj/slots/s1/qa", json={"use_vlm": False})
    assert qa_preserve.status_code == 200
    assert tuple(round(x, 2) for x in qa_preserve.json()["slot"]["crop_center"]) == (0.2, 0.8)


def test_vlm_critic_6_point_invariants_and_fallbacks(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    client.post("/api/projects", json={"slug": "vlm-qa", "title": "VLM QA"})
    pdir = store.project_dir("vlm-qa")
    cast_img = _make_structured_png(pdir / "cast" / "hero.png", (512, 512))
    store.patch_project(
        "vlm-qa",
        {
            "cast": {
                "hero": CastMember(
                    id="hero",
                    name="Hero",
                    sheet_paths=["cast/hero.png"],
                )
            }
        },
    )
    assert cast_img.is_file()

    # Render s1 (character) and s2 (environment)
    with store.get_lock("vlm-qa"):
        proj = store.get_project("vlm-qa")
        proj.pages[0].slots["s1"].character_profile_ids = ["hero"]
        proj.pages[0].slots["s2"].panel_type = "environment"
        store.save_project(proj)

    client.post("/api/projects/vlm-qa/slots/s1/render", json={})
    client.post("/api/projects/vlm-qa/slots/s2/render", json={})

    # Replace images with structured panels
    proj = store.get_project("vlm-qa")
    _make_structured_png(pdir / proj.pages[0].slots["s1"].renders[0].image_path, (768, 896))
    _make_structured_png(pdir / proj.pages[0].slots["s2"].renders[0].image_path, (768, 896))

    # 1. No writer engine -> local_fallback_offline
    offline_res = client.post("/api/projects/vlm-qa/slots/s1/qa", json={"use_vlm": True})
    assert offline_res.status_code == 200
    assert offline_res.json()["qa_report"]["vlm_mode"] == "local_fallback_offline"

    # 2. Register writer engine with zero vlm_models -> local_fallback_no_vlm_model
    client.post(
        "/api/engines",
        json={
            "id": "writer-novlm",
            "name": "Text Only Writer",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )

    class _FakeVlmAdapter:
        adapter_type: ClassVar[str] = "ollama"

        def __init__(self) -> None:
            self.vlm_models: list[str] = []
            self.calls: list[dict[str, Any]] = []
            self.next_reply: Any = {}

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["llama3.1:8b", *self.vlm_models],
                vlm_models=list(self.vlm_models),
                loaded_models=list(self.vlm_models),
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.calls.append({"engine": engine.id, "messages": messages, "kwargs": kwargs})
            if isinstance(self.next_reply, Exception):
                raise self.next_reply
            content = self.next_reply if isinstance(self.next_reply, str) else json.dumps(self.next_reply)
            return {"model": kwargs.get("model") or "gemma-3:12b", "content": content, "mode": engine.adapter}

    fake_vlm = _FakeVlmAdapter()
    registry.register_writer_adapter("ollama", fake_vlm)

    no_vlm_res = client.post("/api/projects/vlm-qa/slots/s1/qa", json={"use_vlm": True})
    assert no_vlm_res.status_code == 200
    assert no_vlm_res.json()["qa_report"]["vlm_mode"] == "local_fallback_no_vlm_model"

    # 3. Enable VLM model and verify attachments + enforce_qa_invariants
    fake_vlm.vlm_models = ["gemma-3:12b"]
    fake_vlm.next_reply = {
        "pass": True,
        "score": 88,
        "finger_anatomy_ok": True,
        "facial_coherence_ok": True,
        "prompt_adherence_ok": False,
        "identity_match_ok": True,
        "face_bbox": [float("nan"), 0.1, 0.5, 0.5],  # malformed NaN ignored gracefully
        "defects": [],
        "notes": "wrong action",
    }
    res_char = client.post(
        "/api/projects/vlm-qa/slots/s1/qa",
        json={"use_vlm": True, "vlm_model": "llama3.1:8b"},
    )
    assert res_char.status_code == 200
    rep_char = res_char.json()["qa_report"]
    assert rep_char["vlm_mode"] == "ollama_vlm"
    assert rep_char["vlm_warning"] is not None
    assert rep_char["passed"] is False
    assert rep_char["score"] <= 45
    assert "prompt_adherence_mismatch" in rep_char["defects"]
    # Character panel received 3 image_url attachments: panel, crop, cast_sheet
    char_user_content = fake_vlm.calls[-1]["messages"][-1]["content"]
    char_imgs = [p for p in char_user_content if p.get("type") == "image_url"]
    assert len(char_imgs) == 3

    # Environment panel omits cast_sheet -> only 2 image_url attachments
    fake_vlm.next_reply = {
        "pass": True,
        "score": 90,
        "finger_anatomy_ok": False,
        "facial_coherence_ok": True,
        "prompt_adherence_ok": True,
        "identity_match_ok": False,
        "defects": [],
    }
    res_env = client.post("/api/projects/vlm-qa/slots/s2/qa", json={"use_vlm": True})
    assert res_env.status_code == 200
    rep_env = res_env.json()["qa_report"]
    assert rep_env["passed"] is False
    assert rep_env["score"] <= 55
    assert "finger_anatomy_defect" in rep_env["defects"]
    assert "character_identity_drift" in rep_env["defects"]
    env_user_content = fake_vlm.calls[-1]["messages"][-1]["content"]
    env_imgs = [p for p in env_user_content if p.get("type") == "image_url"]
    assert len(env_imgs) == 2

    # 4. VLM valid face_bbox refines face detection & auto-centers crop when at default
    client.post("/api/projects/vlm-qa/slots/s1/crop", json={"crop_center": [0.5, 0.35]})
    fake_vlm.next_reply = {
        "pass": True,
        "score": 95,
        "finger_anatomy_ok": True,
        "facial_coherence_ok": True,
        "prompt_adherence_ok": True,
        "identity_match_ok": True,
        "face_bbox": [0.16, 0.14, 0.36, 0.34],
        "defects": [],
    }
    res_vlm_face = client.post("/api/projects/vlm-qa/slots/s1/qa", json={"use_vlm": True})
    assert res_vlm_face.status_code == 200
    assert res_vlm_face.json()["qa_report"]["face_detection_method"] == "vlm_critic"
    assert res_vlm_face.json()["qa_report"]["face_confidence"] == 0.96
    assert tuple(round(x, 2) for x in res_vlm_face.json()["qa_report"]["recommended_crop_center"]) == (0.26, 0.24)
    assert tuple(round(x, 2) for x in res_vlm_face.json()["slot"]["crop_center"]) == (0.26, 0.24)

    # 5. VLM error / non-JSON -> local_fallback_after_vlm_error
    fake_vlm.next_reply = "not valid json at all"
    res_err = client.post("/api/projects/vlm-qa/slots/s1/qa", json={"use_vlm": True})
    assert res_err.status_code == 200
    assert res_err.json()["qa_report"]["vlm_mode"] == "local_fallback_after_vlm_error"
    assert res_err.json()["qa_report"]["vlm_warning"]


def test_tiiny_art_mode_deferral_and_non_tiiny_routing(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    client.post("/api/projects", json={"slug": "art-defer", "title": "Art Defer"})
    client.post("/api/projects/art-defer/slots/s1/render", json={})
    pdir = store.project_dir("art-defer")
    proj = store.get_project("art-defer")
    _make_structured_png(pdir / proj.pages[0].slots["s1"].renders[0].image_path, (768, 896))

    client.post(
        "/api/engines",
        json={
            "id": "tiiny-npu",
            "name": "Tiiny NPU",
            "role": "both",
            "adapter": "tiiny_ai",
            "endpoint": "http://127.0.0.1:8001",
        },
    )

    tiiny_chat_calls: list[Any] = []

    class _FakeTiiny:
        adapter_type: ClassVar[str] = "tiiny_ai"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="tiiny_ai",
                status="online",
                online=True,
                models=["qwen3.5-4b"],
                vlm_models=["qwen3.5-4b"],
                loaded_models=["qwen3.5-4b"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            tiiny_chat_calls.append(messages)
            return {"model": "qwen3.5-4b", "content": '{"pass": true, "score": 93}', "mode": "tiiny_ai"}

    registry.register_writer_adapter("tiiny_ai", _FakeTiiny())

    prev_depth = _ART_MODE_STATE.get("depth", 0)
    _ART_MODE_STATE["depth"] = 1
    try:
        # Only Tiiny enabled while Art Mode active -> deferred_tiiny_art_mode, Tiiny never called
        res_def = client.post("/api/projects/art-defer/slots/s1/qa", json={"use_vlm": True})
        assert res_def.status_code == 200
        assert res_def.json()["qa_report"]["vlm_mode"] == "deferred_tiiny_art_mode"
        assert len(tiiny_chat_calls) == 0

        # Add independent non-Tiiny LM Studio VLM -> routes to LM Studio without calling Tiiny
        client.post(
            "/api/engines",
            json={
                "id": "lms-indep",
                "name": "Independent LM Studio",
                "role": "writer",
                "adapter": "lm_studio",
                "endpoint": "http://127.0.0.1:1234",
            },
        )

        class _FakeLms:
            adapter_type: ClassVar[str] = "lm_studio"

            def probe(self, engine: EngineConfig) -> EngineProbeResult:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter="lm_studio",
                    status="online",
                    online=True,
                    models=["qwen2.5-vl-7b"],
                    vlm_models=["qwen2.5-vl-7b"],
                    loaded_models=["qwen2.5-vl-7b"],
                )

            def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
                return {"model": "qwen2.5-vl-7b", "content": '{"pass": true, "score": 94}', "mode": "lm_studio"}

        registry.register_writer_adapter("lm_studio", _FakeLms())
        res_indep = client.post("/api/projects/art-defer/slots/s1/qa", json={"use_vlm": True})
        assert res_indep.status_code == 200
        assert res_indep.json()["qa_report"]["vlm_mode"] == "lmstudio_vlm"
        assert len(tiiny_chat_calls) == 0
    finally:
        _ART_MODE_STATE["depth"] = prev_depth


# ---------------------------------------------------------------------------
# 4. Bounded Auto-Reroll, Qwen 2.1 Cap, Best-Score, Cleanup, Lock & Gate
# ---------------------------------------------------------------------------


def test_auto_reroll_seed_progression_best_score_qwen_cap_and_cleanup(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    seeds_seen: list[int] = []
    attempt_images: list[tuple[bool, int]] = []  # (is_flat, expected_score)

    class _CountingBlueprintAdapter:
        adapter_type: ClassVar[str] = "blueprint"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="blueprint",
                status="online",
                online=True,
                models=["blueprint-grid-v1"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event: Any = None
        ) -> AdapterRenderResult:
            del emit_event
            seeds_seen.append(req.seed)
            idx = len(seeds_seen) - 1
            if idx < len(attempt_images) and attempt_images[idx][0]:
                _make_flat_png(req.out_path, (0, 0, 0), (req.width, req.height))
            else:
                _make_structured_png(req.out_path, (req.width, req.height))
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or "blueprint-grid-v1",
            )

        def inpaint_panel(
            self, engine: EngineConfig, req: AdapterInpaintRequest, emit_event: Any = None
        ) -> AdapterRenderResult:
            raise NotImplementedError

        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            del engine_id, job_id
            return 0

    registry.register_image_adapter("blueprint", _CountingBlueprintAdapter())

    # Register VLM returning scripted scores: 40 (initial), 78 (reroll 1, fail), 60 (reroll 2, fail), 65 (reroll 3, fail)
    client.post(
        "/api/engines",
        json={
            "id": "vlm-mock",
            "name": "VLM Mock",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    scripted_scores = [40, 78, 60, 65]

    class _ScriptedVlm:
        adapter_type: ClassVar[str] = "ollama"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="ollama",
                status="online",
                online=True,
                models=["qwen2.5-vl"],
                vlm_models=["qwen2.5-vl"],
                loaded_models=["qwen2.5-vl"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del engine, messages, kwargs
            sc = scripted_scores.pop(0) if scripted_scores else 90
            return {
                "model": "qwen2.5-vl",
                "content": json.dumps(
                    {
                        "pass": sc >= 80,
                        "score": sc,
                        "finger_anatomy_ok": True,
                        "facial_coherence_ok": True,
                        "prompt_adherence_ok": True,
                        "identity_match_ok": True,
                        "reroll_recommended": sc < 80,
                    }
                ),
                "mode": "ollama",
            }

    registry.register_writer_adapter("ollama", _ScriptedVlm())

    client.post("/api/projects", json={"slug": "reroll-proj", "title": "Reroll"})
    r = client.post(
        "/api/projects/reroll-proj/slots/s1/render",
        json={"seed": 1000, "run_qa": False},
    )
    assert r.status_code == 200

    # Request max_rerolls=9 -> clamped to 3 -> 4 total attempts (initial + 3 rerolls)
    qa_res = client.post(
        "/api/projects/reroll-proj/slots/s1/qa",
        json={"auto_reroll": True, "max_rerolls": 9, "seed_bump": 17},
    )
    assert qa_res.status_code == 200
    data = qa_res.json()
    assert data["rerolled"] is True
    assert data["attempts"] == 4
    assert data["qa_report"]["score"] == 78  # Best candidate (reroll 1, seed 1017) won!
    assert seeds_seen == [1000, 1017, 1034, 1051]
    assert data["slot"]["renders"][-1]["seed"] == 1017

    # All _try_* temp files cleaned up
    pdir = store.project_dir("reroll-proj")
    assert list((pdir / "panels").glob("*_try_*")) == []
    assert list((pdir / "crops").glob("*_try_*")) == []

    # Qwen 2.1 caps total attempts at 2 (initial + 1 reroll)
    seeds_seen.clear()
    scripted_scores.extend([40, 55, 95])
    with store.get_lock("reroll-proj"):
        proj = store.get_project("reroll-proj")
        proj.pages[0].slots["s2"].model = "qwen_image_2.1_turbo_q8p.ckpt"
        store.save_project(proj)

    r2 = client.post("/api/projects/reroll-proj/slots/s2/render", json={"seed": 2000})
    assert r2.status_code == 200
    qa_qwen = client.post(
        "/api/projects/reroll-proj/slots/s2/qa",
        json={"auto_reroll": True, "max_rerolls": 3},
    )
    assert qa_qwen.status_code == 200
    assert qa_qwen.json()["attempts"] == 2
    assert seeds_seen == [2000, 2017]


def test_auto_reroll_locks_protected_node_and_cancel_cleanup(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    client.post("/api/projects", json={"slug": "guard-qa", "title": "Guard QA"})
    client.post("/api/projects/guard-qa/slots/s1/render", json={"seed": 500})
    pdir = store.project_dir("guard-qa")
    proj = store.get_project("guard-qa")
    # Make s1 flat so QA recommends reroll
    _make_flat_png(pdir / proj.pages[0].slots["s1"].renders[0].image_path, (0, 0, 0), (768, 896))

    # Lock slot -> auto_reroll=False succeeds without mutating crop_center; auto_reroll=True returns 409
    client.post("/api/projects/guard-qa/slots/s1/lock", json={"locked": True})
    ro_res = client.post(
        "/api/projects/guard-qa/slots/s1/qa",
        json={"use_vlm": False, "auto_reroll": False},
    )
    assert ro_res.status_code == 200
    locked_reroll = client.post(
        "/api/projects/guard-qa/slots/s1/qa",
        json={"use_vlm": False, "auto_reroll": True},
    )
    assert locked_reroll.status_code == 409

    # Unlock s1 and configure a Protected Node image engine (without human lease -> 202)
    client.post("/api/projects/guard-qa/slots/s1/lock", json={"locked": False})
    client.post(
        "/api/engines",
        json={
            "id": "protected-bp",
            "name": "Protected Blueprint",
            "role": "image",
            "adapter": "blueprint",
            "enabled": True,
            "guard_policy": GuardPolicy(
                headroom_url="http://127.0.0.1:9",
                require_human_approval=True,
            ).model_dump(),
        },
    )
    # Bypass headroom HTTP check by mocking evaluate_node_eligibility as eligible=True, approved=False
    orig_eval = registry.approval_gate.evaluate_node_eligibility
    from panelpress.models import HeadroomEvaluation

    def _eligible_unapproved(engine: EngineConfig, **kwargs: Any) -> HeadroomEvaluation:
        if engine.id == "protected-bp":
            return HeadroomEvaluation(
                eligible=True,
                online=True,
                approval=registry.approval_gate.get_approval_state(engine),
            )
        return orig_eval(engine, **kwargs)

    registry.approval_gate.evaluate_node_eligibility = _eligible_unapproved  # type: ignore[method-assign]

    gate_res = client.post(
        "/api/projects/guard-qa/slots/s1/qa",
        json={"use_vlm": False, "auto_reroll": True, "engine_id": "protected-bp"},
    )
    assert gate_res.status_code == 202
    assert gate_res.json()["approval_needed"] is True

    # Cancel mid-reroll raises RenderCancelledError and cleans up temp files
    ev = threading.Event()
    ev.set()
    with pytest.raises(RenderCancelledError):
        run_slot_qa(
            slug="guard-qa",
            slot_id_or_panel_id="s1",
            req=SlotQaRequest(use_vlm=False, auto_reroll=True, max_rerolls=2),
            config_manager=client.app.state.config_manager,
            project_store=store,
            engine_registry=registry,
            render_service=client.app.state.render_service if hasattr(client.app.state, "render_service") else __import__("panelpress.api.slots_render", fromlist=["get_render_service"]).RenderService(
                config_manager=client.app.state.config_manager,
                project_store=store,
                sse_bus=client.app.state.sse_bus,
                engine_registry=registry,
            ),
            cancel_event=ev,
        )
    assert list((pdir / "panels").glob("*_try_*")) == []


# ---------------------------------------------------------------------------
# 5. RenderRequest.run_qa=True Wiring, 404/400 Mapping & python -O Safety
# ---------------------------------------------------------------------------


def test_render_with_run_qa_and_python_o_safety(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    client.post("/api/projects", json={"slug": "render-qa", "title": "Render QA"})

    # Missing project/slot/render -> 404
    assert client.post("/api/projects/nope/slots/s1/qa", json={}).status_code == 404
    assert client.post("/api/projects/render-qa/slots/s9/qa", json={}).status_code == 404
    assert client.post("/api/projects/render-qa/slots/s1/qa", json={}).status_code == 404

    # Render with run_qa=False -> Wave 1 stub report (vlm_mode="deterministic_local")
    r_fast = client.post(
        "/api/projects/render-qa/slots/s1/render",
        json={"run_qa": False},
    )
    assert r_fast.status_code == 200
    assert r_fast.json()["render"]["qa_report"]["vlm_mode"] == "deterministic_local"

    # Render with run_qa=True -> runs qa_service.audit_panel_image (offline writer -> local_fallback_offline)
    r_qa = client.post(
        "/api/projects/render-qa/slots/s2/render",
        json={"run_qa": True},
    )
    assert r_qa.status_code == 200
    qa_rep = r_qa.json()["render"]["qa_report"]
    assert qa_rep["vlm_mode"] == "local_fallback_offline"
    assert qa_rep["std_luma"] > 0.0
    assert qa_rep["edge_energy"] > 0.0

    # extract_512_audit_crop fails with ValueError (never AssertionError) even under python -O
    small_png = _make_structured_png(tmp_path / "small.png", (256, 256))
    with pytest.raises(ValueError):
        extract_512_audit_crop(small_png, (0.5, 0.5), tmp_path / "out_crop.png")

    # QaImageValidationError is a ValueError subclass
    assert issubclass(QaImageValidationError, ValueError)

    # _synthesize_blueprint_image fails with ValueError (never AssertionError) even under python -O
    for bad_w, bad_h in ((32, 64), (64, 32), (64, 100), (100, 64), (0, 64), (-64, 64), (64, -64)):
        with pytest.raises(ValueError, match="64px aligned"):
            _synthesize_blueprint_image(
                bad_w, bad_h, "p1", 1, ("a", "b", "c", "d")
            )

    # Valid 64px-aligned dimensions >= 64x64 (including compact HUD sizes and cover splash) render cleanly
    bp_adapter = BlueprintAdapter()
    bp_eng = EngineConfig(
        id="blueprint-unit",
        name="Blueprint Unit",
        role="image",
        adapter="blueprint",
        enabled=True,
    )
    for idx, (good_w, good_h) in enumerate(
        ((64, 64), (128, 64), (64, 128), (128, 128), (192, 192), (512, 512), (896, 1280))
    ):
        for is_inpaint in (False, True):
            synth_img = _synthesize_blueprint_image(
                good_w,
                good_h,
                f"s{idx + 1}",
                42 + idx,
                ("c1", "c2", "c3", "c4"),
                is_inpaint=is_inpaint,
            )
            assert synth_img.mode == "RGB"
            assert synth_img.size == (good_w, good_h)
            synth_img.close()

        out_png = tmp_path / f"bp_{good_w}x{good_h}.png"
        bp_res = bp_adapter.render_panel(
            bp_eng,
            AdapterRenderRequest(
                job_id=f"job_{idx}",
                render_id=f"ren_{idx}",
                project_slug="render-qa",
                page_number=1,
                slot_id="s1",
                panel_id=f"p{idx + 1}",
                out_path=out_png,
                width=good_w,
                height=good_h,
                seed=100 + idx,
                chunks=("c1", "c2", "c3", "c4"),
            ),
        )
        assert bp_res.width == good_w
        assert bp_res.height == good_h
        with Image.open(out_png) as rendered_img:
            assert rendered_img.mode == "RGB"
            assert rendered_img.size == (good_w, good_h)

    # Verify zero AST Assert statements across all src/panelpress/**/*.py files
    repo_root = Path(__file__).resolve().parent.parent
    src_pkg = repo_root / "src" / "panelpress"
    assert_hits = [
        f"{p.relative_to(repo_root)}:{n.lineno}"
        for p in sorted(src_pkg.rglob("*.py"))
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
        if isinstance(n, ast.Assert)
    ]
    assert assert_hits == [], f"Found assert statements in src/panelpress: {assert_hits}"

    # Verify direct audit_panel_image works standalone
    valid_png = _make_structured_png(tmp_path / "valid.png", (768, 896))
    rep = audit_panel_image(image_path=valid_png, use_vlm=False)
    assert rep.passed is True
    assert rep.score == 92


# ---------------------------------------------------------------------------
# 6. Iteration 2 Regression Tests (Stale BBox, Non-Finite VLM/Schema, Ties, Data URL)
# ---------------------------------------------------------------------------


def test_stale_face_bbox_not_inherited_across_reqa_reroll_and_rerender(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    face_sequence = [
        ((0.14, 0.34), (0.14, 0.34)),  # Left face
        ((0.68, 0.88), (0.14, 0.34)),  # Right face
    ]

    class _SequenceFaceBlueprint:
        adapter_type: ClassVar[str] = "blueprint"

        def __init__(self) -> None:
            self.idx = 0

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="blueprint",
                status="online",
                online=True,
                models=["blueprint-grid-v1"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event: Any = None
        ) -> AdapterRenderResult:
            del emit_event
            xr, yr = face_sequence[min(self.idx, len(face_sequence) - 1)]
            self.idx += 1
            _make_face_png_at(req.out_path, xr, yr, (req.width, req.height))
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or "blueprint-grid-v1",
            )

        def inpaint_panel(
            self, engine: EngineConfig, req: AdapterInpaintRequest, emit_event: Any = None
        ) -> AdapterRenderResult:
            raise NotImplementedError

        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            del engine_id, job_id
            return 0

    seq_bp = _SequenceFaceBlueprint()
    registry.register_image_adapter("blueprint", seq_bp)
    client.post("/api/projects", json={"slug": "stale-fb", "title": "Stale Face BBox"})
    pdir = store.project_dir("stale-fb")

    # 1. Re-QA on replaced image must detect right face instead of inheriting left explicit face_bbox
    r1 = client.post("/api/projects/stale-fb/slots/s1/render", json={"run_qa": False})
    assert r1.status_code == 200
    qa_left = client.post("/api/projects/stale-fb/slots/s1/qa", json={"use_vlm": False})
    assert qa_left.status_code == 200
    assert qa_left.json()["qa_report"]["face_bbox"][0] < 0.4

    proj = store.get_project("stale-fb")
    _make_face_png_at(
        pdir / proj.pages[0].slots["s1"].renders[-1].image_path,
        (0.68, 0.88),
        (0.14, 0.34),
        (768, 896),
    )
    qa_right = client.post("/api/projects/stale-fb/slots/s1/qa", json={"use_vlm": False})
    assert qa_right.status_code == 200
    rep_right = qa_right.json()["qa_report"]
    assert rep_right["face_bbox"][0] > 0.5
    assert rep_right["face_detection_method"] != "explicit"

    # 2. Re-render with run_qa=True must detect new face on render 2 rather than inheriting render 1's face_bbox
    seq_bp.idx = 0
    ren_left = client.post("/api/projects/stale-fb/slots/s2/render", json={"run_qa": True})
    assert ren_left.status_code == 200
    assert ren_left.json()["render"]["qa_report"]["face_bbox"][0] < 0.4

    ren_right = client.post("/api/projects/stale-fb/slots/s2/render", json={"run_qa": True})
    assert ren_right.status_code == 200
    rep_rerender = ren_right.json()["render"]["qa_report"]
    assert rep_rerender["face_bbox"][0] > 0.5
    assert rep_rerender["face_detection_method"] != "explicit"

    # 3. Auto-reroll candidate must detect face on candidate image instead of inheriting initial face_bbox
    client.post(
        "/api/engines",
        json={
            "id": "vlm-stale-test",
            "name": "VLM Stale Test",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    vlm_replies = [
        json.dumps({"pass": False, "score": 40, "reroll_recommended": True}),
        json.dumps({"pass": False, "score": 40, "reroll_recommended": True}),
        json.dumps({"pass": True, "score": 95, "reroll_recommended": False}),
    ]

    class _NoBboxVlm:
        adapter_type: ClassVar[str] = "ollama"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="ollama",
                status="online",
                online=True,
                models=["qwen2.5-vl"],
                vlm_models=["qwen2.5-vl"],
                loaded_models=["qwen2.5-vl"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del engine, messages, kwargs
            content = vlm_replies.pop(0) if vlm_replies else '{"pass": true, "score": 90}'
            return {"model": "qwen2.5-vl", "content": content, "mode": "ollama"}

    registry.register_writer_adapter("ollama", _NoBboxVlm())

    seq_bp.idx = 0
    r_s3 = client.post("/api/projects/stale-fb/slots/s3/render", json={"run_qa": True})
    assert r_s3.status_code == 200
    assert r_s3.json()["render"]["qa_report"]["face_bbox"][0] < 0.4

    reroll_res = client.post(
        "/api/projects/stale-fb/slots/s3/qa",
        json={"use_vlm": True, "auto_reroll": True, "max_rerolls": 1},
    )
    assert reroll_res.status_code == 200
    reroll_data = reroll_res.json()
    assert reroll_data["rerolled"] is True
    assert reroll_data["qa_report"]["face_bbox"][0] > 0.5
    assert reroll_data["qa_report"]["face_detection_method"] != "explicit"


def test_vlm_non_finite_scores_string_booleans_and_notes_coercion(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    client.post("/api/projects", json={"slug": "vlm-inf", "title": "VLM Inf"})
    client.post("/api/projects/vlm-inf/slots/s1/render", json={})
    pdir = store.project_dir("vlm-inf")
    proj = store.get_project("vlm-inf")
    _make_structured_png(pdir / proj.pages[0].slots["s1"].renders[0].image_path, (768, 896))

    client.post(
        "/api/engines",
        json={
            "id": "vlm-raw",
            "name": "VLM Raw",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    raw_responses: list[str] = []

    class _RawTextVlm:
        adapter_type: ClassVar[str] = "ollama"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="ollama",
                status="online",
                online=True,
                models=["qwen2.5-vl"],
                vlm_models=["qwen2.5-vl"],
                loaded_models=["qwen2.5-vl"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del engine, messages, kwargs
            return {"model": "qwen2.5-vl", "content": raw_responses.pop(0), "mode": "ollama"}

    registry.register_writer_adapter("ollama", _RawTextVlm())

    # 1. Infinity, 1e309, "inf", and non-str notes must yield HTTP 200 (never OverflowError 500)
    raw_responses.extend(
        [
            '{"pass": true, "score": Infinity, "notes": 123}',
            '{"pass": true, "score": 1e309, "notes": {"nested": 1}}',
            '{"pass": true, "score": "inf", "notes": null}',
        ]
    )
    for expected_notes in ("123", "{'nested': 1}", ""):
        res = client.post("/api/projects/vlm-inf/slots/s1/qa", json={"use_vlm": True})
        assert res.status_code == 200
        rep = res.json()["qa_report"]
        assert rep["score"] == 92
        assert rep["passed"] is True
        assert rep["notes"] == expected_notes

    # 2. String booleans ("false", "0", "no", "off", "yes") normalize properly
    raw_responses.append(
        json.dumps(
            {
                "pass": "false",
                "score": 95,
                "finger_anatomy_ok": "0",
                "facial_coherence_ok": "no",
                "prompt_adherence_ok": "off",
                "identity_match_ok": "1",
                "reroll_recommended": "yes",
                "notes": "string bool test",
            }
        )
    )
    res_false = client.post("/api/projects/vlm-inf/slots/s1/qa", json={"use_vlm": True})
    assert res_false.status_code == 200
    rep_false = res_false.json()["qa_report"]
    assert rep_false["passed"] is False
    assert rep_false["finger_anatomy_ok"] is False
    assert rep_false["facial_coherence_ok"] is False
    assert rep_false["prompt_adherence_ok"] is False
    assert rep_false["identity_match_ok"] is True
    assert rep_false["reroll_recommended"] is True
    assert rep_false["score"] <= 45
    assert "finger_anatomy_defect" in rep_false["defects"]
    assert "facial_coherence_defect" in rep_false["defects"]
    assert "prompt_adherence_mismatch" in rep_false["defects"]

    raw_responses.append(
        json.dumps(
            {
                "pass": "true",
                "score": 88,
                "finger_anatomy_ok": "on",
                "facial_coherence_ok": "yes",
                "prompt_adherence_ok": "true",
                "identity_match_ok": "1",
                "reroll_recommended": "off",
            }
        )
    )
    res_true = client.post("/api/projects/vlm-inf/slots/s1/qa", json={"use_vlm": True})
    assert res_true.status_code == 200
    rep_true = res_true.json()["qa_report"]
    assert rep_true["passed"] is True
    assert rep_true["score"] == 88
    assert rep_true["reroll_recommended"] is False


def test_request_validators_reject_non_finite_non_numeric_and_bool(tmp_path: Path) -> None:
    invalid_values: list[Any] = [
        float("inf"),
        float("-inf"),
        float("nan"),
        {"a": 1},
        [1],
        "abc",
        True,
        False,
    ]
    for bad in invalid_values:
        with pytest.raises(ValidationError):
            ShowrunnerTurnRequest(max_steps=bad)
        with pytest.raises(ValidationError):
            SlotQaRequest(max_rerolls=bad)

    client = _make_test_client(tmp_path)
    client.post("/api/projects", json={"slug": "val-edge", "title": "Validator Edge"})
    client.post("/api/projects/val-edge/slots/s1/render", json={})

    res_1e309 = client.post(
        "/api/projects/val-edge/slots/s1/qa",
        content=b'{"max_rerolls": 1e309}',
        headers={"Content-Type": "application/json"},
    )
    assert res_1e309.status_code == 422

    res_bool = client.post(
        "/api/projects/val-edge/slots/s1/qa",
        json={"max_rerolls": True},
    )
    assert res_bool.status_code == 422


def test_auto_reroll_tie_breaking_prefers_passing_candidate(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    class _StructuredBp:
        adapter_type: ClassVar[str] = "blueprint"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="blueprint",
                status="online",
                online=True,
                models=["blueprint-grid-v1"],
            )

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event: Any = None
        ) -> AdapterRenderResult:
            del emit_event
            _make_structured_png(req.out_path, (req.width, req.height))
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or "blueprint-grid-v1",
            )

        def inpaint_panel(
            self, engine: EngineConfig, req: AdapterInpaintRequest, emit_event: Any = None
        ) -> AdapterRenderResult:
            raise NotImplementedError

        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            del engine_id, job_id
            return 0

    registry.register_image_adapter("blueprint", _StructuredBp())
    client.post(
        "/api/engines",
        json={
            "id": "vlm-tie",
            "name": "VLM Tie",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    # Initial render passes with score=65 (reroll_recommended=True because <70);
    # reroll candidate ties on score=65 but has passed=False. Initial passing render must win.
    tie_replies = [
        {"pass": True, "score": 65, "finger_anatomy_ok": True, "facial_coherence_ok": True},
        {"pass": False, "score": 65, "finger_anatomy_ok": False, "facial_coherence_ok": True},
    ]

    class _TieVlm:
        adapter_type: ClassVar[str] = "ollama"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="ollama",
                status="online",
                online=True,
                models=["qwen2.5-vl"],
                vlm_models=["qwen2.5-vl"],
                loaded_models=["qwen2.5-vl"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del engine, messages, kwargs
            payload = tie_replies.pop(0) if tie_replies else {"pass": False, "score": 65}
            return {"model": "qwen2.5-vl", "content": json.dumps(payload), "mode": "ollama"}

    registry.register_writer_adapter("ollama", _TieVlm())
    client.post("/api/projects", json={"slug": "tie-proj", "title": "Tie Proj"})
    client.post("/api/projects/tie-proj/slots/s1/render", json={"seed": 300})
    pdir = store.project_dir("tie-proj")
    assert pdir.is_dir()

    res = client.post(
        "/api/projects/tie-proj/slots/s1/qa",
        json={"use_vlm": True, "auto_reroll": True, "max_rerolls": 1},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["attempts"] == 2
    assert data["rerolled"] is False
    assert data["qa_report"]["passed"] is True
    assert data["qa_report"]["score"] == 65


def test_uppercase_data_url_not_double_wrapped(tmp_path: Path) -> None:
    img_path = _make_structured_png(tmp_path / "upper.png", (512, 512))
    b64_str = base64.b64encode(img_path.read_bytes()).decode("ascii")
    upper_url = f"DATA:IMAGE/PNG;BASE64,{b64_str}"

    b64_out, data_url_out = _encode_image_to_b64_and_data_url(upper_url)
    assert b64_out == b64_str
    assert data_url_out == f"data:image/png;base64,{b64_str}"

    oa_msgs = prepare_openai_multimodal_messages(
        [{"role": "user", "content": "Inspect"}],
        images=[f"DATA:IMAGE/JPEG;BASE64,{b64_str}"],
    )
    out_url = oa_msgs[0]["content"][1]["image_url"]["url"]
    assert out_url == f"data:image/jpeg;base64,{b64_str}"
    assert "DATA:" not in out_url

    ol_msgs = prepare_ollama_messages(oa_msgs)
    assert ol_msgs[0]["images"] == [b64_str]


def test_vlm_discovery_prioritizes_requested_engine_without_model(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    registry = client.app.state.engine_registry
    cfg_mgr = client.app.state.config_manager

    # Register two writer engines:
    # - w-other (ollama) has a currently loaded VLM model
    # - w-req (openai_compat) has an unloaded VLM model
    client.post(
        "/api/engines",
        json={
            "id": "w-other",
            "name": "Other Loaded VLM",
            "role": "writer",
            "adapter": "ollama",
            "endpoint": "http://127.0.0.1:11434",
        },
    )
    client.post(
        "/api/engines",
        json={
            "id": "w-req",
            "name": "Requested Unloaded VLM",
            "role": "writer",
            "adapter": "openai_compat",
            "endpoint": "http://127.0.0.1:8080/v1",
        },
    )

    called_engines: list[str] = []

    class _LoadedOtherVlm:
        adapter_type: ClassVar[str] = "ollama"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="ollama",
                status="online",
                online=True,
                models=["other-vl"],
                vlm_models=["other-vl"],
                loaded_models=["other-vl"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del messages, kwargs
            called_engines.append(engine.id)
            return {
                "model": "other-vl",
                "content": json.dumps({"pass": True, "score": 88}),
                "mode": "ollama",
            }

    class _UnloadedRequestedVlm:
        adapter_type: ClassVar[str] = "openai_compat"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="openai_compat",
                status="online",
                online=True,
                models=["req-vl"],
                vlm_models=["req-vl"],
                loaded_models=[],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del messages, kwargs
            called_engines.append(engine.id)
            return {
                "model": "req-vl",
                "content": json.dumps({"pass": True, "score": 91}),
                "mode": "openai_compat",
            }

    registry.register_writer_adapter("ollama", _LoadedOtherVlm())
    registry.register_writer_adapter("openai_compat", _UnloadedRequestedVlm())

    candidates, warning, mode = _discover_vlm_candidates(
        cfg_mgr,
        registry,
        requested_engine_id="w-req",
        vlm_model=None,
    )
    assert warning is None
    assert mode == "ok"
    assert [(eng.id, mid) for eng, mid in candidates] == [
        ("w-req", "req-vl"),
        ("w-other", "other-vl"),
    ]

    # End-to-end /qa call with engine_id="w-req" and no vlm_model routes to w-req
    client.post("/api/projects", json={"slug": "eng-prio", "title": "Engine Prio"})
    client.post("/api/projects/eng-prio/slots/s1/render", json={"run_qa": False})
    res = client.post(
        "/api/projects/eng-prio/slots/s1/qa",
        json={"use_vlm": True, "engine_id": "w-req"},
    )
    assert res.status_code == 200
    assert called_engines == ["w-req"]
    assert res.json()["qa_report"]["vlm_model"] == "req-vl"
    assert res.json()["qa_report"]["vlm_mode"] == "openai_compat_vlm"


def test_qa_readonly_ignores_disabled_image_engine_preserves_crop_on_202_and_422_small_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B12 + B13 + B18 regressions."""
    from panelpress.approval_gate import clear_headroom_cache

    clear_headroom_cache()
    client = _make_test_client(tmp_path)
    registry = client.app.state.engine_registry
    store = client.app.state.project_store

    monkeypatch.setattr(
        "panelpress.approval_gate.probe_node_headroom",
        lambda url, **_kw: {
            "reachable": True,
            "url": url or "http://127.0.0.1:7862/status",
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

    # Register disabled image engine (B12) and Protected Node (B13/B18)
    assert (
        client.post(
            "/api/engines",
            json={
                "id": "img-off",
                "name": "Disabled Image",
                "role": "image",
                "adapter": "blueprint",
                "enabled": False,
            },
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/engines",
            json={
                "id": "pnode",
                "name": "Protected Node",
                "role": "image",
                "adapter": "draw_things_grpc",
                "endpoint": "127.0.0.1:7859",
                "default_model": "nova_anime_xl.ckpt",
                "guard_policy": {
                    "require_human_approval": True,
                    "headroom_url": "http://127.0.0.1:7862/status",
                },
            },
        ).status_code
        == 201
    )

    assert (
        client.post(
            "/api/projects",
            json={"slug": "qa-hardening", "title": "QA Hardening"},
        ).status_code
        == 201
    )

    # Seed s1 with an off-center face image so QA detects face_bbox and proposes crop_center != (0.5, 0.35),
    # while initial render fails CV/VLM (or use flat dark? No: face image with dark background + tiny face
    # still needs reroll_recommended=True -> use scripted VLM or low-luma off-center face!).
    # Make a low-luma (dark) panel with a small off-center warm skin-tone face so BOTH:
    # - detect_face_and_eye_regions finds face_bbox off-center from (0.5, 0.35)
    # - mean_luma < 12 triggers reroll_recommended=True -> enters auto_reroll!
    face_state: dict[str, Any] = {"mode": "initial_face"}

    class _FaceAndSmallGrpc:
        adapter_type: ClassVar[str] = "draw_things_grpc"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                active_model="nova_anime_xl.ckpt",
                models=["nova_anime_xl.ckpt"],
            )

        def cancel(self, engine_id: str) -> int:
            del engine_id
            return 0

        def render_panel(
            self, engine: EngineConfig, req: AdapterRenderRequest, emit_event=None
        ) -> AdapterRenderResult:
            del engine, emit_event
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            if face_state["mode"] == "small_256":
                Image.new("RGB", (256, 256), (80, 90, 100)).save(req.out_path, format="PNG")
                return AdapterRenderResult(
                    render_id=req.render_id,
                    image_path=req.out_path,
                    width=256,
                    height=256,
                    seed=req.seed,
                    engine_id="pnode",
                    model="nova_anime_xl.ckpt",
                    sampler=req.sampler,
                    steps=req.steps,
                    cfg_scale=req.cfg_scale,
                )
            # Dark background (0, 0, 0) with off-center face -> mean_luma < 12 AND face_bbox detected!
            im = Image.new("RGB", (768, 896), (0, 0, 0))
            draw = ImageDraw.Draw(im)
            fx0, fy0 = int(768 * 0.16), int(896 * 0.14)
            fx1, fy1 = int(768 * 0.32), int(896 * 0.30)
            draw.ellipse([fx0, fy0, fx1, fy1], fill=(232, 184, 152))
            ew = max(4, (fx1 - fx0) // 6)
            eh = max(4, (fy1 - fy0) // 8)
            ey = fy0 + (fy1 - fy0) // 3
            draw.ellipse([fx0 + ew, ey, fx0 + ew * 2, ey + eh], fill=(20, 24, 38))
            draw.ellipse([fx1 - ew * 2, ey, fx1 - ew, ey + eh], fill=(20, 24, 38))
            im.save(req.out_path, format="PNG")
            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=768,
                height=896,
                seed=req.seed,
                engine_id="pnode",
                model="nova_anime_xl.ckpt",
                sampler=req.sampler,
                steps=req.steps,
                cfg_scale=req.cfg_scale,
            )

    orig_grpc = registry.get_image_adapter("draw_things_grpc")
    orig_lms = registry.get_writer_adapter("lm_studio")

    class _FailingVlm:
        adapter_type: ClassVar[str] = "lm_studio"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["qwen-vl"],
                vlm_models=["qwen-vl"],
                loaded_models=["qwen-vl"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            del engine, messages, kwargs
            return {
                "model": "qwen-vl",
                "content": json.dumps(
                    {
                        "pass": False,
                        "score": 35,
                        "finger_anatomy_ok": False,
                        "reroll_recommended": True,
                    }
                ),
                "mode": "lm_studio",
            }

    registry.register_image_adapter("draw_things_grpc", _FaceAndSmallGrpc())
    registry.register_writer_adapter("lm_studio", _FailingVlm())
    try:
        assert (
            client.post(
                "/api/engines",
                json={
                    "id": "vlm-qa",
                    "name": "VLM QA",
                    "role": "writer",
                    "adapter": "lm_studio",
                    "endpoint": "http://127.0.0.1:1234/v1",
                    "default_model": "qwen-vl",
                },
            ).status_code
            == 201
        )
        # Grant temporary window approval just to render initial s1 on pnode, then revoke it
        assert (
            client.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "duration_minutes": 10},
            ).status_code
            == 200
        )
        # Lock crop_center at default (0.5, 0.35) by keeping run_qa=False on initial render
        r_init = client.post(
            "/api/projects/qa-hardening/slots/s1/render",
            json={"engine_id": "pnode", "run_qa": False},
        )
        assert r_init.status_code == 200, r_init.text
        # Reset crop_center back to default (0.5, 0.35) and re-extract default crop if auto-centered
        pdir = store.project_dir("qa-hardening")
        with store.get_lock("qa-hardening"):
            proj = store.get_project("qa-hardening")
            s1 = proj.pages[0].slots["s1"]
            s1.crop_center = (0.5, 0.35)
            ren = s1.renders[-1]
            extract_512_audit_crop(pdir / ren.image_path, (0.5, 0.35), pdir / ren.crop_512_path)
            store.save_project(proj)

        orig_crop_bytes = (pdir / ren.crop_512_path).read_bytes()
        assert client.delete("/api/engines/pnode/approval").status_code == 200

        # B12: Read-only QA (use_vlm=False, auto_reroll=False) with disabled image engine -> 200 (not 409)
        r_b12_ro = client.post(
            "/api/projects/qa-hardening/slots/s1/qa",
            json={"use_vlm": False, "auto_reroll": False, "engine_id": "img-off"},
        )
        assert r_b12_ro.status_code == 200, r_b12_ro.text

        # Disabled image engine with auto_reroll=True -> 409
        r_b12_reroll = client.post(
            "/api/projects/qa-hardening/slots/s1/qa",
            json={"use_vlm": True, "auto_reroll": True, "engine_id": "img-off"},
        )
        assert r_b12_reroll.status_code == 409

        # Reset crop_center back to (0.5, 0.35) & original crop bytes before B13 test
        with store.get_lock("qa-hardening"):
            proj = store.get_project("qa-hardening")
            s1 = proj.pages[0].slots["s1"]
            s1.crop_center = (0.5, 0.35)
            extract_512_audit_crop(pdir / ren.image_path, (0.5, 0.35), pdir / ren.crop_512_path)
            store.save_project(proj)
        orig_crop_bytes = (pdir / ren.crop_512_path).read_bytes()

        # B13: auto_reroll=True hitting 202 ApprovalRequiredError MUST preserve crop_512_path bytes on disk
        r_b13 = client.post(
            "/api/projects/qa-hardening/slots/s1/qa",
            json={"use_vlm": True, "auto_reroll": True, "engine_id": "pnode"},
        )
        assert r_b13.status_code == 202, r_b13.text
        proj_after_202 = store.get_project("qa-hardening")
        assert tuple(proj_after_202.pages[0].slots["s1"].crop_center) == (0.5, 0.35)
        assert (pdir / ren.crop_512_path).read_bytes() == orig_crop_bytes

        # B18: auto_reroll=True where candidate image is 256x256 -> HTTP 422 (not 400)
        assert (
            client.post(
                "/api/engines/pnode/approval",
                json={"scope": "window", "duration_minutes": 10},
            ).status_code
            == 200
        )
        face_state["mode"] = "small_256"
        r_b18 = client.post(
            "/api/projects/qa-hardening/slots/s1/qa",
            json={"use_vlm": True, "auto_reroll": True, "engine_id": "pnode", "max_rerolls": 1},
        )
        assert r_b18.status_code == 422, r_b18.text
    finally:
        if orig_grpc is not None:
            registry.register_image_adapter("draw_things_grpc", orig_grpc)
        if orig_lms is not None:
            registry.register_writer_adapter("lm_studio", orig_lms)


def test_qa_concurrent_renders_cleared_during_vlm_returns_404_not_500(tmp_path: Path) -> None:
    """B21: Clearing slot.renders concurrently while VLM chat() runs must return 404 (not 500 IndexError)."""
    client = _make_test_client(tmp_path)
    no_raise_client = TestClient(client.app, raise_server_exceptions=False)
    store: ProjectStore = client.app.state.project_store
    registry = client.app.state.engine_registry

    assert (
        client.post(
            "/api/projects",
            json={"slug": "qa-cleared", "title": "QA Cleared"},
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/projects/qa-cleared/slots/s1/render",
            json={"run_qa": False},
        ).status_code
        == 200
    )

    pdir = store.project_dir("qa-cleared")
    proj_init = store.get_project("qa-cleared")
    _make_structured_png(
        pdir / proj_init.pages[0].slots["s1"].renders[0].image_path,
        (768, 896),
    )

    assert (
        client.post(
            "/api/engines",
            json={
                "id": "vlm-clearing",
                "name": "VLM Clearing",
                "role": "writer",
                "adapter": "ollama",
                "endpoint": "http://127.0.0.1:11434",
            },
        ).status_code
        == 201
    )

    class _ConcurrentClearingVlm:
        adapter_type: ClassVar[str] = "ollama"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter="ollama",
                status="online",
                online=True,
                models=["qwen2.5-vl"],
                vlm_models=["qwen2.5-vl"],
                loaded_models=["qwen2.5-vl"],
            )

        def chat(
            self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any
        ) -> dict[str, Any]:
            del engine, messages, kwargs
            # Simulate concurrent workspace reset / render deletion while VLM audit is in flight
            with store.get_lock("qa-cleared"):
                cur = store.get_project("qa-cleared")
                cur.pages[0].slots["s1"].renders.clear()
                cur.pages[0].slots["s1"].active_render_id = None
                store.save_project(cur)
            return {
                "model": "qwen2.5-vl",
                "content": json.dumps({"pass": True, "score": 90}),
                "mode": "ollama",
            }

    orig_ollama = registry.get_writer_adapter("ollama")
    registry.register_writer_adapter("ollama", _ConcurrentClearingVlm())
    try:
        res = no_raise_client.post(
            "/api/projects/qa-cleared/slots/s1/qa",
            json={"use_vlm": True, "auto_reroll": False},
        )
        assert res.status_code == 404, f"Expected 404, got {res.status_code}: {res.text}"
    finally:
        if orig_ollama is not None:
            registry.register_writer_adapter("ollama", orig_ollama)


def test_vlm_critic_prompt_enforces_subject_species_count_and_cast_ids(tmp_path: Path) -> None:
    """Track 2: VLM critic checks character/species/count adherence and includes Expected cast IDs."""
    from panelpress.models import Slot
    from panelpress.qa_service import build_vlm_critic_messages

    panel_p = tmp_path / "panel.png"
    _make_structured_png(panel_p, (640, 640))
    slot = Slot(
        slot_id="s1",
        panel_id="p4_s1",
        panel_type="character",
        shot_scale="medium_shot",
        character_profile_ids=["goldilocks", "papa_bear", "mama_bear", "baby_bear"],
        chunks=[
            "Goldilocks bowing before three brown bears",
            "blue dress and bear vests",
            "apologetic pose",
            "cottage interior",
        ],
    )
    messages, attached_count = build_vlm_critic_messages(panel_p, None, slot, None)
    assert attached_count == 1
    sys_msg = str(messages[0]["content"])
    user_msg = str(messages[1]["content"][0]["text"])
    assert "species" in sys_msg.lower()
    assert "reroll_recommended=true" in sys_msg
    assert "Expected cast IDs in frame: goldilocks, papa_bear, mama_bear, baby_bear" in user_msg
