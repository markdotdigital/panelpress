"""Tests for M4: OpenRouter & OpenAI-Compat Brain + Multimodal VLM Critic."""

from __future__ import annotations

import ast
import http.server
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult
from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.writer import (
    OpenAICompatAdapter,
    OpenRouterAdapter,
    _v1_base_url,
    _v1_url,
    prepare_openai_multimodal_messages,
)
from panelpress.app import create_app
from panelpress.compositor.koma import render_koma_page
from panelpress.config import ConfigManager
from panelpress.models import (
    Balloon,
    CastMember,
    EngineConfig,
    Page,
    PanelRender,
    ProjectState,
    Slot,
)
from panelpress.page_critic import audit_composited_page
from panelpress.qa_service import audit_cast_sheet_image, audit_panel_image
from panelpress.showrunner import _engine_probably_supports_vision


def _make_panel_png(path: Path, size: tuple[int, int] = (768, 896)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (32, 42, 64))
    draw = ImageDraw.Draw(im)
    draw.ellipse([220, 140, 520, 480], fill=(235, 195, 175), outline=(25, 20, 20), width=3)
    draw.ellipse([300, 260, 345, 295], fill=(20, 24, 38))
    draw.ellipse([415, 260, 460, 295], fill=(20, 24, 38))
    im.save(path, format="PNG")
    im.close()
    return path


def _make_cast_sheet_png(path: Path, size: tuple[int, int] = (768, 768)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (250, 250, 250))
    draw = ImageDraw.Draw(im)
    draw.rectangle([280, 110, 488, 690], fill=(40, 70, 140), outline=(20, 20, 20), width=4)
    draw.ellipse([325, 55, 443, 165], fill=(235, 195, 175), outline=(20, 20, 20), width=3)
    im.save(path, format="PNG")
    im.close()
    return path


class _MockOpenRouterServer:
    """Ephemeral 127.0.0.1 HTTP server simulating OpenRouter / OpenAI-compatible APIs."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.models_payload: dict[str, Any] = {
            "data": [
                {
                    "id": "anthropic/claude-3.5-sonnet",
                    "architecture": {
                        "modality": "text+image->text",
                        "input_modalities": ["text", "image"],
                    },
                },
                {
                    "id": "deepseek/deepseek-r1",
                    "architecture": {
                        "modality": "text->text",
                        "input_modalities": ["text"],
                    },
                },
                {"id": "openai/gpt-4o"},
                {"id": "qwen/qwen3-vl-32b-instruct"},
                {"id": "mistralai/pixtral-12b"},
                {"id": "meta-llama/llama-4-maverick"},
                {"id": "meta-llama/llama-3.2-11b-vision-instruct"},
                {"id": "opengvlab/internvl2_5-78b"},
                {"id": "google/gemini-2.5-flash"},
                {"id": "openai/text-embedding-3-large"},
            ]
        }
        self.chat_handler: Any = None
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                headers = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append({"method": "GET", "path": self.path, "headers": headers})
                if self.path.endswith("/models"):
                    self._send_json(200, parent.models_payload)
                else:
                    self._send_json(404, {"error": {"message": "Not found", "code": 404}})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw)
                headers = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append(
                    {"method": "POST", "path": self.path, "headers": headers, "payload": payload}
                )
                if parent.chat_handler is not None:
                    status, body = parent.chat_handler(payload, headers, parent.requests)
                    self._send_json(status, body)
                    return
                self._send_json(
                    200,
                    {
                        "id": "gen-default",
                        "model": payload.get("model", "openai/gpt-4o"),
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                    },
                )

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@pytest.fixture()
def mock_openrouter_server() -> Any:
    srv = _MockOpenRouterServer()
    try:
        yield srv
    finally:
        srv.close()


def test_m4_modules_have_no_asserts_and_registry_wires_openrouter() -> None:
    root = Path(__file__).resolve().parent.parent / "src" / "panelpress"
    for rel in ("adapters/writer.py", "qa_service.py", "page_critic.py", "showrunner.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert asserts == [], f"Unexpected assert in {rel}: {asserts}"

    reg = EngineRegistry()
    assert isinstance(reg.get_writer_adapter("openrouter"), OpenRouterAdapter)
    assert isinstance(reg.get_writer_adapter("openai_compat"), OpenAICompatAdapter)

    or_eng = EngineConfig(id="or-default", name="OpenRouter", role="writer", adapter="openrouter")
    assert or_eng.endpoint == "https://openrouter.ai/api/v1"


def test_v1_url_normalization_never_doubles_v1() -> None:
    assert _v1_base_url("http://host:8000") == "http://host:8000/v1"
    assert _v1_base_url("http://host:8000/v1") == "http://host:8000/v1"
    assert _v1_base_url("http://host:8000/v1/") == "http://host:8000/v1"
    assert _v1_base_url("https://openrouter.ai/api") == "https://openrouter.ai/api/v1"
    assert _v1_base_url("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1"
    assert _v1_url("https://openrouter.ai/api/v1", "/models") == "https://openrouter.ai/api/v1/models"
    assert _v1_url("https://openrouter.ai/api", "/chat/completions") == "https://openrouter.ai/api/v1/chat/completions"


def test_openrouter_probe_missing_secret_and_models_vision_tagging(
    mock_openrouter_server: _MockOpenRouterServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_OR_KEY", raising=False)
    monkeypatch.delenv("LEGACY_SECRET_KEY", raising=False)

    adapter = OpenRouterAdapter()
    eng_missing = EngineConfig(
        id="or-missing",
        name="OpenRouter",
        role="writer",
        adapter="openrouter",
        endpoint=f"{mock_openrouter_server.base_url}/api/v1",
    )
    pr_missing = adapter.probe(eng_missing)
    assert pr_missing.online is False
    assert pr_missing.status == "offline"
    assert pr_missing.shared_secret_missing is True
    assert "OPENROUTER_API_KEY" in (pr_missing.error or "")
    assert len(mock_openrouter_server.requests) == 0

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        adapter.chat(eng_missing, [{"role": "user", "content": "hi"}], model="openai/gpt-4o")

    # Configured api_key_env missing on openai_compat also sets shared_secret_missing=True
    oa_missing = EngineConfig(
        id="oa-missing",
        name="OpenAI Missing Key",
        role="writer",
        adapter="openai_compat",
        endpoint=mock_openrouter_server.base_url,
        api_key_env="CUSTOM_OR_KEY",
    )
    pr_oa_missing = OpenAICompatAdapter().probe(oa_missing)
    assert pr_oa_missing.online is False
    assert pr_oa_missing.shared_secret_missing is True
    assert "CUSTOM_OR_KEY" in (pr_oa_missing.error or "")

    # Key precedence: api_key_env > secret_env > OPENROUTER_API_KEY
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fallback-secret")
    monkeypatch.setenv("LEGACY_SECRET_KEY", "sk-or-legacy-secret")
    monkeypatch.setenv("CUSTOM_OR_KEY", "sk-or-custom-primary")

    eng_ok = EngineConfig(
        id="or-main",
        name="OpenRouter Main",
        role="writer",
        adapter="openrouter",
        endpoint=f"{mock_openrouter_server.base_url}/api",
        api_key_env="CUSTOM_OR_KEY",
        secret_env="LEGACY_SECRET_KEY",
        default_model="anthropic/claude-3.5-sonnet",
        extra={
            "http_referer": "https://studio.example",
            "x_title": "PanelPress Studio",
            "extra_headers": {
                "X-Custom-Header": "wave1",
                "Bad Header\r\n": "drop-me",
                "X-Bad-Val": "bad\nval",
            },
        },
    )
    pr_ok = adapter.probe(eng_ok)
    assert pr_ok.online is True
    assert pr_ok.status == "online"
    assert pr_ok.shared_secret_missing is False
    assert pr_ok.details["supports_vision"] is True
    assert "openai/text-embedding-3-large" not in pr_ok.models
    assert "deepseek/deepseek-r1" in pr_ok.models
    assert "deepseek/deepseek-r1" not in pr_ok.vlm_models
    for expected_vlm in (
        "anthropic/claude-3.5-sonnet",
        "openai/gpt-4o",
        "qwen/qwen3-vl-32b-instruct",
        "mistralai/pixtral-12b",
        "meta-llama/llama-4-maverick",
        "meta-llama/llama-3.2-11b-vision-instruct",
        "opengvlab/internvl2_5-78b",
        "google/gemini-2.5-flash",
    ):
        assert expected_vlm in pr_ok.vlm_models

    last_req = mock_openrouter_server.requests[-1]
    assert last_req["path"] == "/api/v1/models"
    assert last_req["headers"]["authorization"] == "Bearer sk-or-custom-primary"
    assert last_req["headers"]["http-referer"] == "https://studio.example"
    assert last_req["headers"]["x-title"] == "PanelPress Studio"
    assert last_req["headers"]["x-custom-header"] == "wave1"
    assert "bad header" not in last_req["headers"]

    # secret_env fallback when api_key_env is unset
    eng_legacy = EngineConfig(
        id="or-legacy",
        name="OR Legacy",
        role="writer",
        adapter="openrouter",
        endpoint=f"{mock_openrouter_server.base_url}/api/v1",
        secret_env="LEGACY_SECRET_KEY",
    )
    adapter.probe(eng_legacy)
    hdrs_legacy = mock_openrouter_server.requests[-1]["headers"]
    assert hdrs_legacy["authorization"] == "Bearer sk-or-legacy-secret"
    assert hdrs_legacy["http-referer"] == "https://panelpress.dev"
    assert hdrs_legacy["x-title"] == "PanelPress"

    # OPENROUTER_API_KEY fallback when neither api_key_env nor secret_env is set
    eng_env_fb = EngineConfig(
        id="or-env",
        name="OR Env Fallback",
        role="writer",
        adapter="openrouter",
        endpoint=f"{mock_openrouter_server.base_url}/api/v1",
    )
    adapter.probe(eng_env_fb)
    assert mock_openrouter_server.requests[-1]["headers"]["authorization"] == "Bearer sk-or-fallback-secret"


def test_openrouter_json_mode_retry_http200_error_and_multimodal_preservation(
    mock_openrouter_server: _MockOpenRouterServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    adapter = OpenRouterAdapter()
    eng = EngineConfig(
        id="or-chat",
        name="OpenRouter Chat",
        role="writer",
        adapter="openrouter",
        endpoint=f"{mock_openrouter_server.base_url}/api/v1",
        default_model="anthropic/claude-3.5-sonnet",
    )

    # 1. Existing image_url parts preserved when images kwarg is also passed
    img_path = _make_panel_png(tmp_path / "extra.png", (512, 512))
    existing_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare both images"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}},
            ],
        }
    ]
    prepared = prepare_openai_multimodal_messages(existing_msgs, images=[img_path])
    assert len(prepared[0]["content"]) == 3
    assert prepared[0]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUFB"
    assert prepared[0]["content"][2]["image_url"]["url"].startswith("data:image/png;base64,")

    # 2. json_mode 400 fallback retry + <think> stripping + usage
    attempts = {"n": 0}

    def _retry_400_handler(
        payload: dict[str, Any], headers: dict[str, str], reqs: list[dict[str, Any]]
    ) -> tuple[int, dict[str, Any]]:
        del headers, reqs
        attempts["n"] += 1
        if attempts["n"] == 1:
            assert payload.get("response_format") == {"type": "json_object"}
            return 400, {"error": {"message": "response_format json_object is not supported for this model", "code": 400}}
        assert "response_format" not in payload
        return 200, {
            "model": payload["model"],
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "<think>checking panel</think>{\"ok\": true}",
                    }
                }
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23},
        }

    mock_openrouter_server.chat_handler = _retry_400_handler
    res = adapter.chat(
        eng,
        existing_msgs,
        images=[img_path],
        json_mode=True,
    )
    assert attempts["n"] == 2
    assert res["mode"] == "openrouter"
    assert res["content"] == '{"ok": true}'
    assert res["reasoning"] == "checking panel"
    assert res["usage"]["total_tokens"] == 23

    # Also verify HTTP 422 response_format retry
    attempts["n"] = 0

    def _retry_422_handler(
        payload: dict[str, Any], headers: dict[str, str], reqs: list[dict[str, Any]]
    ) -> tuple[int, dict[str, Any]]:
        del headers, reqs
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 422, {"error": {"message": "Unsupported parameter: response_format"}}
        return 200, {
            "model": payload["model"],
            "choices": [{"message": {"content": '{"pass": true}'}}],
        }

    mock_openrouter_server.chat_handler = _retry_422_handler
    res_422 = adapter.chat(eng, [{"role": "user", "content": "hi"}], json_mode=True)
    assert attempts["n"] == 2
    assert res_422["content"] == '{"pass": true}'

    # 3. HTTP 200 error envelope without choices -> explicit RuntimeError (no IndexError)
    mock_openrouter_server.chat_handler = lambda p, h, r: (
        200,
        {"error": {"message": "Upstream provider timed out", "code": 502}},
    )
    with pytest.raises(RuntimeError, match="502.*Upstream provider timed out"):
        adapter.chat(eng, [{"role": "user", "content": "hi"}])

    # 4. HTTP 402 insufficient credits -> explicit RuntimeError without secret leakage
    mock_openrouter_server.chat_handler = lambda p, h, r: (
        402,
        {"error": {"message": "Insufficient credits", "code": "insufficient_credits"}},
    )
    with pytest.raises(RuntimeError, match="402.*Insufficient credits") as exc_info:
        adapter.chat(eng, [{"role": "user", "content": "hi"}])
    assert "sk-or-test-key" not in str(exc_info.value)


def test_openrouter_showrunner_nested_tool_calls_and_genre_hints(
    mock_openrouter_server: _MockOpenRouterServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-showrunner")
    monkeypatch.setenv("PANELPRESS_DISABLE_REMOTE_CATALOG", "1")

    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"
    cfg_path.write_text(
        json.dumps(
            {
                "server": {"host": "127.0.0.1", "port": 8090, "projects_dir": str(projects_dir)},
                "engines": [
                    {
                        "id": "blueprint-local",
                        "name": "Blueprint Local",
                        "role": "image",
                        "adapter": "blueprint",
                        "enabled": True,
                    },
                    {
                        "id": "dt-studio",
                        "name": "DrawThings",
                        "role": "image",
                        "adapter": "draw_things_grpc",
                        "endpoint": "127.0.0.1:7859",
                        "default_model": "flux_3_klein_q8p.ckpt",
                        "enabled": True,
                    },
                    {
                        "id": "openrouter-brain",
                        "name": "OpenRouter Brain",
                        "role": "writer",
                        "adapter": "openrouter",
                        "endpoint": f"{mock_openrouter_server.base_url}/api/v1",
                        "default_model": "anthropic/claude-3.5-sonnet",
                        "enabled": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    local_cfg.write_text("{}", encoding="utf-8")

    app = create_app(
        config_path=cfg_path,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    client = TestClient(app)

    # Verify _engine_probably_supports_vision recognizes openrouter + modern vision tokens
    or_eng = app.state.config_manager.get_engine("openrouter-brain")
    assert or_eng is not None
    assert _engine_probably_supports_vision(or_eng, "anthropic/claude-3.5-sonnet") is True
    assert _engine_probably_supports_vision(or_eng, "meta-llama/llama-4-scout") is True
    assert _engine_probably_supports_vision(or_eng, "qwen/qwen3-vl-32b") is True

    # Seed cached probe on dt-studio so genre-ranked model hints appear in system prompt
    reg: EngineRegistry = app.state.engine_registry
    with reg._lock:
        reg._probe_cache["dt-studio"] = EngineProbeResult(
            engine_id="dt-studio",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            protocol="grpc",
            active_model="flux_3_klein_q8p.ckpt",
            models=["flux_3_klein_q8p.ckpt", "wai_shuffle_noob_f16.ckpt"],
        )

    assert (
        client.post(
            "/api/projects",
            json={
                "slug": "or-comic",
                "title": "Neon Rain",
                "style_preset": "cyberpunk_hyperreal",
                "autonomy_level": 2,
                "default_writer_engine_id": "openrouter-brain",
            },
        ).status_code
        == 201
    )

    step_counter = {"n": 0}
    seen_payloads: list[dict[str, Any]] = []

    def _showrunner_handler(
        payload: dict[str, Any], headers: dict[str, str], reqs: list[dict[str, Any]]
    ) -> tuple[int, dict[str, Any]]:
        del headers, reqs
        seen_payloads.append(payload)
        step_counter["n"] += 1
        if step_counter["n"] == 1:
            assert payload.get("tools")
            assert payload.get("tool_choice") == "auto"
            return 200, {
                "model": "anthropic/claude-3.5-sonnet",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_or_1",
                                    "type": "function",
                                    "function": {
                                        "name": "update_project_metadata",
                                        "arguments": json.dumps(
                                            {"subtitle": "Cyberpunk Noir", "synopsis": "Rain on neon rooftops."}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            }
        return 200, {
            "model": "anthropic/claude-3.5-sonnet",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "<think>Done</think>Updated subtitle and synopsis via OpenRouter.",
                    }
                }
            ],
        }

    mock_openrouter_server.chat_handler = _showrunner_handler

    res = client.post(
        "/api/projects/or-comic/showrunner/turn",
        json={"prompt": "Set subtitle to Cyberpunk Noir and synopsis."},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["mode"] == "openrouter"
    assert body["auto_applied"] is True
    assert body["project"]["subtitle"] == "Cyberpunk Noir"
    assert "Updated subtitle and synopsis via OpenRouter." in body["content"]
    assert "<think>" not in body["content"]
    assert len(seen_payloads) == 2

    sys_prompt = seen_payloads[0]["messages"][0]["content"]
    assert "Genre-Ranked Installed Checkpoints (cyberpunk_hyperreal):" in sys_prompt
    assert "flux_3_klein_q8p.ckpt" in sys_prompt


def test_openrouter_vlm_critic_panel_cast_sheet_and_page_critic(
    mock_openrouter_server: _MockOpenRouterServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-vlm-secret")

    cfg_mgr = ConfigManager(tmp_path / "studio.yaml", tmp_path / "studio.local.yaml")
    or_eng = EngineConfig(
        id="or-vlm",
        name="OpenRouter VLM",
        role="writer",
        adapter="openrouter",
        endpoint=f"{mock_openrouter_server.base_url}/api/v1",
        default_model="anthropic/claude-3.5-sonnet",
        enabled=True,
    )
    cfg_mgr.upsert_engine(or_eng)
    reg = EngineRegistry()

    panel_path = _make_panel_png(tmp_path / "panel.png", (768, 896))
    crop_path = _make_panel_png(tmp_path / "crop.png", (512, 512))
    sheet_path = _make_cast_sheet_png(tmp_path / "hero_sheet.png", (768, 768))

    slot = Slot(
        slot_id="s1",
        panel_id="p1_s1",
        character_profile_ids=["hero"],
        chunks=["Hero", "navy coat", "smirk", "alley"],
        balloons=[Balloon(speaker="Hero", text="Hold it!", position="top_left")],
        renders=[
            PanelRender(
                render_id="ren1",
                image_path=str(panel_path),
                width=768,
                height=896,
                seed=42,
                engine_id="blueprint-local",
            )
        ],
    )
    member = CastMember(
        id="hero",
        name="Hero",
        canonical_hair_lock="short black hair",
        palette_locks=["navy coat"],
        default_wardrobe="navy coat",
    )
    proj = ProjectState(
        slug="or-vlm-proj",
        title="VLM Test",
        cast={"hero": member},
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": slot,
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                    "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )

    recorded_vlm_payloads: list[dict[str, Any]] = []

    def _vlm_handler(
        payload: dict[str, Any], headers: dict[str, str], reqs: list[dict[str, Any]]
    ) -> tuple[int, dict[str, Any]]:
        del headers, reqs
        recorded_vlm_payloads.append(payload)
        assert payload.get("response_format") == {"type": "json_object"}
        sys_txt = str(payload["messages"][0]["content"])
        if "Cast Sheet" in sys_txt or "Character Model Sheet Critic" in sys_txt:
            return 200, {
                "model": payload["model"],
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "pass": True,
                                    "score": 94,
                                    "figure_count": 1,
                                    "row_count": 1,
                                    "layout_ok": True,
                                    "studio_background_ok": True,
                                    "full_body_ok": True,
                                    "trait_adherence_ok": True,
                                    "hair_color_streak_ok": True,
                                    "costume_palette_ok": True,
                                    "artifact_blotches_free_ok": True,
                                    "view_consistency_ok": True,
                                    "art_quality_ok": True,
                                    "defects": [],
                                    "reroll_recommended": False,
                                    "notes": "Clean cast sheet.",
                                }
                            )
                        }
                    }
                ],
            }
        if "Post-Composite Comic Page Critic" in sys_txt:
            return 200, {
                "model": payload["model"],
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "cross_panel_consistency_ok": True,
                                    "notes": "Consistent across panels.",
                                    "issues": [],
                                }
                            )
                        }
                    }
                ],
            }
        return 200, {
            "model": payload["model"],
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "pass": True,
                                "score": 93,
                                "subject_count": 1,
                                "twin_clone_detected": False,
                                "finger_anatomy_ok": True,
                                "facial_coherence_ok": True,
                                "prompt_adherence_ok": True,
                                "identity_match_ok": True,
                                "face_bbox": [0.28, 0.15, 0.68, 0.54],
                                "face_bboxes": [[0.28, 0.15, 0.68, 0.54]],
                                "speaker_faces": {"Hero": [0.28, 0.15, 0.68, 0.54]},
                                "defects": [],
                                "reroll_recommended": False,
                                "notes": "Sharp openrouter panel audit.",
                            }
                        )
                    }
                }
            ],
        }

    mock_openrouter_server.chat_handler = _vlm_handler

    # 1. qa_service.audit_panel_image
    panel_rep = audit_panel_image(
        image_path=panel_path,
        crop_path=crop_path,
        slot=slot,
        project=proj,
        config_manager=cfg_mgr,
        engine_registry=reg,
        use_vlm=True,
        vlm_model="openrouter:anthropic/claude-3.5-sonnet",
    )
    assert panel_rep.vlm_mode == "openrouter_vlm"
    assert panel_rep.vlm_model == "anthropic/claude-3.5-sonnet"
    assert panel_rep.passed is True
    assert panel_rep.score == 93
    user_parts = recorded_vlm_payloads[-1]["messages"][1]["content"]
    assert len([p for p in user_parts if p.get("type") == "image_url"]) == 2

    # 2. qa_service.audit_cast_sheet_image
    sheet_rep = audit_cast_sheet_image(
        sheet_path=sheet_path,
        member=member,
        config_manager=cfg_mgr,
        engine_registry=reg,
        use_vlm=True,
        vlm_engine_id="or-vlm",
        expected_layout="portrait",
    )
    assert sheet_rep["vlm_mode"] == "openrouter_vlm"
    assert sheet_rep["passed"] is True
    assert sheet_rep["score"] == 94
    sheet_parts = recorded_vlm_payloads[-1]["messages"][1]["content"]
    assert len([p for p in sheet_parts if p.get("type") == "image_url"]) == 1

    # 3. page_critic.audit_composited_page
    comp_png = tmp_path / "page_001.png"
    meta_out: dict[str, Any] = {}
    render_koma_page(proj.pages[0], comp_png, comic_title="VLM Test", metadata_out=meta_out)
    page_rep = audit_composited_page(
        proj.pages[0],
        comp_png,
        meta_out,
        project=proj,
        config_manager=cfg_mgr,
        engine_registry=reg,
        use_vlm=True,
    )
    assert page_rep.mode == "vlm_hybrid"
    assert page_rep.vlm_model == "anthropic/claude-3.5-sonnet"
    assert page_rep.cross_panel_consistency_ok is True
    assert page_rep.passed is True
