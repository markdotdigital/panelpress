from __future__ import annotations

import base64
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from panelpress.adapters import tiiny, writer
from panelpress.models import EngineConfig


def _make_tiiny_engine(
    endpoint: str = "http://npu-box.local:8848",
    **extra,
) -> EngineConfig:
    return EngineConfig(
        id="tiiny-npu",
        name="Tiiny NPU Box",
        role="both",
        adapter="tiiny_ai",
        endpoint=endpoint,
        enabled=True,
        npu_cap_pct=88,
        extra=extra,
    )


@pytest.fixture(autouse=True)
def _reset_tiiny_state():
    tiiny.reset_tiiny_circuit()
    with tiiny._ART_MODE_STATE_LOCK:
        tiiny._ART_MODE_STATE["depth"] = 0
        tiiny._ART_MODE_STATE["owner_ident"] = None
        tiiny._ART_MODE_STATE["base_url"] = ""
        tiiny._ART_MODE_STATE["target_model"] = ""
        tiiny._ART_MODE_STATE["just_launched"] = False
    yield
    tiiny.reset_tiiny_circuit()
    with tiiny._ART_MODE_STATE_LOCK:
        tiiny._ART_MODE_STATE["depth"] = 0
        tiiny._ART_MODE_STATE["owner_ident"] = None
        tiiny._ART_MODE_STATE["base_url"] = ""
        tiiny._ART_MODE_STATE["target_model"] = ""
        tiiny._ART_MODE_STATE["just_launched"] = False


# ---------------------------------------------------------------------------
# 1. Direct Running Probe + 30s 502 Circuit Breaker
# ---------------------------------------------------------------------------


def test_discover_tiiny_502_circuit_breaker_and_direct_probe(monkeypatch):
    calls = []

    def fake_http(method, url, payload=None, headers=None, timeout=1.0):
        calls.append((method, url))
        if url.endswith("/api/v1/models/running"):
            raise urllib.error.HTTPError(url, 502, "Bad Gateway", hdrs={}, fp=None)
        return {}

    monkeypatch.setattr(tiiny, "_http_json", fake_http)
    res1 = tiiny.discover_tiiny(urls=["http://npu-box.local:8848"], timeout=1.0)
    assert res1["up"] is False
    assert "502" in res1["reason"]
    assert len(calls) == 1

    # Immediate retry hits open circuit breaker without issuing HTTP request
    res2 = tiiny.discover_tiiny(urls=["http://npu-box.local:8848"], timeout=1.0)
    assert res2["up"] is False
    assert "circuit open" in res2["reason"]
    assert len(calls) == 1

    # Reset circuit -> direct running probe succeeds
    tiiny.reset_tiiny_circuit("http://npu-box.local:8848")

    def fake_http_ok(method, url, payload=None, headers=None, timeout=1.0):
        calls.append((method, url))
        if url.endswith("/api/v1/models/running"):
            return {
                "instances": {
                    "running": [
                        {
                            "model_id": "Qwen/Qwen3-30B-A3B",
                            "npu_usage": 42,
                            "type": "llm",
                            "output": "text",
                        }
                    ]
                }
            }
        if "/api/v1/models/" in url:
            return {
                "data": [
                    {
                        "id": "Tongyi-MAI/Z-Image-Turbo",
                        "type": "text-to-image",
                        "output": "image",
                        "npu_usage": 23,
                    }
                ]
            }
        return {}

    monkeypatch.setattr(tiiny, "_http_json", fake_http_ok)
    res3 = tiiny.discover_tiiny(urls=["http://npu-box.local:8848"], timeout=1.0)
    assert res3["up"] is True
    assert res3["npu_used"] == 42
    assert "Qwen/Qwen3-30B-A3B" in res3["running_chat_models"]
    assert "Tongyi-MAI/Z-Image-Turbo" in res3["image_models"]


# ---------------------------------------------------------------------------
# 2. Lane Routing, Priority Header, enable_thinking=False
# ---------------------------------------------------------------------------


def test_lane_routing_and_chat_payload(monkeypatch):
    assert (
        tiiny.tiiny_lane_url(
            "http://npu-box.local:8848", "v1/chat/completions", caller="panelpress"
        )
        == "http://npu-box.local:8848/caller/panelpress/v1/chat/completions"
    )
    assert (
        tiiny.tiiny_lane_url(
            "http://npu-box.local:8848",
            "v1/chat/completions",
            caller="panelpress",
            priority="background",
        )
        == "http://npu-box.local:8848/bg/caller/panelpress/v1/chat/completions"
    )

    bg_hdrs = tiiny.tiiny_headers(caller="panelpress", priority="background")
    assert bg_hdrs["X-Tiiny-Caller"] == "panelpress"
    assert bg_hdrs["X-Tiiny-Priority"] == "background"

    captured = []

    def fake_http(method, url, payload=None, headers=None, timeout=10.0):
        captured.append((url, payload, headers))
        return {"choices": [{"message": {"content": "hello world"}}]}

    monkeypatch.setattr(tiiny, "_http_json", fake_http)
    out = tiiny.call_tiiny_chat(
        "http://npu-box.local:8848",
        messages=[{"role": "user", "content": "hi"}],
        model="Qwen/Qwen3-30B-A3B",
        priority="background",
        enable_thinking=False,
    )
    assert out["raw_content"] == "hello world"
    req_url, req_payload, req_hdrs = captured[0]
    assert "/bg/caller/panelpress/v1/chat/completions" in req_url
    assert req_hdrs["X-Tiiny-Priority"] == "background"
    assert req_payload["chat_template_kwargs"]["enable_thinking"] is False


# ---------------------------------------------------------------------------
# 3. Protected Model Swap Guard & TiinyBusyError (409)
# ---------------------------------------------------------------------------


def test_protected_service_guard_and_busy_swap(monkeypatch):
    # Attempting to stop a protected token model raises RuntimeError immediately
    with pytest.raises(RuntimeError, match="protected"):
        tiiny.stop_tiiny_model("http://npu-box.local:8848", "bge-m3-embed-service")

    # Active Art Mode blocks chat model swaps with TiinyBusyError
    with tiiny._ART_MODE_LOCK:
        tiiny._ART_MODE_STATE["depth"] = 1
        tiiny._ART_MODE_STATE["base_url"] = "http://npu-box.local:8848"
        tiiny._ART_MODE_STATE["target_model"] = tiiny.TIINY_QWEN_IMAGE_MODEL

    with pytest.raises(tiiny.TiinyBusyError):
        tiiny.swap_tiiny_chat_model("http://npu-box.local:8848", "chat-b")

    with tiiny._ART_MODE_LOCK:
        tiiny._ART_MODE_STATE["depth"] = 0

    # When swap target fails to launch, previously stopped non-protected model is restored,
    # and /unload_all is NEVER called
    seen_urls = []
    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **kw: {
            "up": True,
            "url": "http://npu-box.local:8848",
            "running_models": ["chat-a"],
            "running_chat_models": ["chat-a"],
            "running_image_models": [],
            "chat_models": ["chat-a", "chat-b"],
            "npu_used": 50,
            "model_npu_map": {"chat-a": 50, "chat-b": 50},
        },
    )
    monkeypatch.setattr(
        tiiny,
        "stop_tiiny_model",
        lambda base_url, mid, **kw: {"status": "stopped", "npu_used": 10},
    )
    restored = []

    def fake_ensure(base_url, mid, **kw):
        seen_urls.append((base_url, mid))
        if mid == "chat-b":
            raise RuntimeError("launch failure")
        restored.append(mid)
        return {"status": "running", "model_id": mid, "npu_used": 50}

    monkeypatch.setattr(tiiny, "ensure_tiiny_model_loaded", fake_ensure)
    with pytest.raises(RuntimeError, match="launch failure"):
        tiiny.swap_tiiny_chat_model("http://npu-box.local:8848", "chat-b")
    assert restored == ["chat-a"]
    assert all("unload_all" not in str(u) for u in seen_urls)


# ---------------------------------------------------------------------------
# 4. Re-entrant tiiny_art_mode & Rollback Restore
# ---------------------------------------------------------------------------


def test_reentrant_tiiny_art_mode_restores_chat_on_exception(monkeypatch):
    actions = []
    running = ["Qwen/Qwen3-30B-A3B", "bge-embed"]

    def fake_discover(**kw):
        used = 0
        if "Qwen/Qwen3-30B-A3B" in running:
            used += 45
        if "bge-embed" in running:
            used += 15
        if tiiny.TIINY_QWEN_IMAGE_MODEL in running:
            used += 62
        return {
            "up": True,
            "url": "http://npu-box.local:8848",
            "running_models": list(running),
            "running_chat_models": [m for m in running if "Qwen3" in m],
            "running_image_models": [m for m in running if "Image" in m],
            "chat_models": ["Qwen/Qwen3-30B-A3B"],
            "image_models": [tiiny.TIINY_QWEN_IMAGE_MODEL],
            "catalog_models": ["Qwen/Qwen3-30B-A3B", tiiny.TIINY_QWEN_IMAGE_MODEL],
            "npu_used": used,
            "model_npu_map": {
                "Qwen/Qwen3-30B-A3B": 45,
                "bge-embed": 15,
                tiiny.TIINY_QWEN_IMAGE_MODEL: 62,
            },
        }

    def fake_stop(base_url, model_id, **kw):
        actions.append(("stop", model_id))
        if model_id in running:
            running.remove(model_id)
        return {"status": "stopped", "npu_used": 15}

    def fake_ensure(base_url, model_id, **kw):
        actions.append(("load", model_id))
        if model_id not in running:
            running.append(model_id)
        return {"status": "running", "model_id": model_id, "npu_used": 77}

    monkeypatch.setattr(tiiny, "discover_tiiny", fake_discover)
    monkeypatch.setattr(tiiny, "stop_tiiny_model", fake_stop)
    monkeypatch.setattr(tiiny, "ensure_tiiny_model_loaded", fake_ensure)

    with pytest.raises(RuntimeError, match="boom"):
        with tiiny.tiiny_art_mode(
            "http://npu-box.local:8848", target_model=tiiny.TIINY_QWEN_IMAGE_MODEL
        ):
            with tiiny.tiiny_art_mode(
                "http://npu-box.local:8848", target_model=tiiny.TIINY_QWEN_IMAGE_MODEL
            ) as inner:
                assert inner["status"] == "reused"
            raise RuntimeError("boom")

    assert ("stop", "bge-embed") not in actions
    assert ("stop", "Qwen/Qwen3-30B-A3B") in actions
    assert ("load", tiiny.TIINY_QWEN_IMAGE_MODEL) in actions
    assert ("stop", tiiny.TIINY_QWEN_IMAGE_MODEL) in actions
    assert ("load", "Qwen/Qwen3-30B-A3B") in actions


def test_tiiny_art_mode_concurrent_busy_swap_and_active_check(monkeypatch):
    """
    Regression for Challenger Reject #1:
    `tiiny_art_mode` MUST NOT hold `_ART_MODE_STATE_LOCK` across `yield`, so
    concurrent worker threads see `is_tiiny_art_mode_active() == True` and
    `swap_tiiny_chat_model()` raises `TiinyBusyError` in <50ms, while nested
    same-thread `tiiny_art_mode` still launches once and restores once.
    """
    actions = []
    running = ["Qwen/Qwen3-30B-A3B"]

    def fake_discover(**kw):
        used = 45 if "Qwen/Qwen3-30B-A3B" in running else 0
        if tiiny.TIINY_QWEN_IMAGE_MODEL in running:
            used += 62
        return {
            "up": True,
            "url": "http://npu-box.local:8848",
            "running_models": list(running),
            "running_chat_models": [m for m in running if "Qwen3" in m],
            "running_image_models": [m for m in running if "Image" in m],
            "chat_models": ["Qwen/Qwen3-30B-A3B"],
            "image_models": [tiiny.TIINY_QWEN_IMAGE_MODEL],
            "catalog_models": ["Qwen/Qwen3-30B-A3B", tiiny.TIINY_QWEN_IMAGE_MODEL],
            "npu_used": used,
            "model_npu_map": {
                "Qwen/Qwen3-30B-A3B": 45,
                tiiny.TIINY_QWEN_IMAGE_MODEL: 62,
            },
        }

    def fake_stop(base_url, model_id, **kw):
        actions.append(("stop", model_id))
        if model_id in running:
            running.remove(model_id)
        return {"status": "stopped", "npu_used": 0}

    def fake_ensure(base_url, model_id, **kw):
        actions.append(("load", model_id))
        if model_id not in running:
            running.append(model_id)
        return {"status": "running", "model_id": model_id, "npu_used": 62}

    monkeypatch.setattr(tiiny, "discover_tiiny", fake_discover)
    monkeypatch.setattr(tiiny, "stop_tiiny_model", fake_stop)
    monkeypatch.setattr(tiiny, "ensure_tiiny_model_loaded", fake_ensure)

    entered_ev = threading.Event()
    release_ev = threading.Event()
    thread_b_results: dict[str, object] = {}

    def thread_a():
        with tiiny.tiiny_art_mode(
            "http://npu-box.local:8848", target_model=tiiny.TIINY_QWEN_IMAGE_MODEL
        ) as outer:
            assert outer["status"] == "entered"
            # Verify same-thread re-entrancy launches once and reuses
            with tiiny.tiiny_art_mode(
                "http://npu-box.local:8848", target_model=tiiny.TIINY_QWEN_IMAGE_MODEL
            ) as inner:
                assert inner["status"] == "reused"
                entered_ev.set()
                assert release_ev.wait(timeout=2.0)

    def thread_b():
        assert entered_ev.wait(timeout=2.0)
        t0 = time.monotonic()
        active = tiiny.is_tiiny_art_mode_active()
        active_elapsed = time.monotonic() - t0
        thread_b_results["active"] = active
        thread_b_results["active_elapsed"] = active_elapsed

        t1 = time.monotonic()
        try:
            tiiny.swap_tiiny_chat_model("http://npu-box.local:8848", "Qwen/Qwen3-30B-A3B")
            thread_b_results["swap_error"] = None
        except tiiny.TiinyBusyError as exc:
            thread_b_results["swap_error"] = type(exc).__name__
        thread_b_results["swap_elapsed"] = time.monotonic() - t1

    ta = threading.Thread(target=thread_a)
    tb = threading.Thread(target=thread_b)
    ta.start()
    tb.start()
    tb.join(timeout=2.0)
    time.sleep(0.25)
    release_ev.set()
    ta.join(timeout=2.0)

    assert thread_b_results["active"] is True
    assert float(thread_b_results["active_elapsed"]) < 0.05
    assert thread_b_results["swap_error"] == "TiinyBusyError"
    assert float(thread_b_results["swap_elapsed"]) < 0.05
    assert tiiny.is_tiiny_art_mode_active() is False
    # Launched once & restored once across nested same-thread session
    assert actions.count(("load", tiiny.TIINY_QWEN_IMAGE_MODEL)) == 1
    assert actions.count(("stop", tiiny.TIINY_QWEN_IMAGE_MODEL)) == 1
    assert actions.count(("load", "Qwen/Qwen3-30B-A3B")) == 1


# ---------------------------------------------------------------------------
# 5. Warmup Retry & Prompt Adaptations (Z-Image, CharacterDesignIZT, Qwen)
# ---------------------------------------------------------------------------


def test_warmup_retry_and_prompt_adaptation(monkeypatch, tmp_path):
    z_prompt = tiiny.adapt_chunks_to_zimage_prompt(
        "(masterpiece:1.4), neon rooftop rain, no humans",
        mode="environment",
    )
    assert "masterpiece" not in z_prompt
    assert "zero people" in z_prompt.lower()

    cs_prompt = tiiny.adapt_chunks_to_zimage_prompt(
        "1girl, green jacket, amber eyes",
        mode="character_sheet",
        character_name="Mina",
    )
    assert "CharacterDesignIZT" in cs_prompt
    assert "Mina" in cs_prompt

    qw_prompt = tiiny.adapt_chunks_to_qwen_image_prompt(
        "1girl, holding flashlight in dark corridor",
        reference_labels=["Mina"],
    )
    assert "Mina" in qw_prompt
    assert "no speech bubbles" in qw_prompt.lower()

    img_buf = io.BytesIO()
    Image.new("RGB", (128, 128), (100, 150, 200)).save(img_buf, format="PNG")
    b64 = base64.b64encode(img_buf.getvalue()).decode()

    attempts = [0]

    def fake_http(method, url, payload=None, headers=None, timeout=10.0):
        attempts[0] += 1
        if attempts[0] < 3:
            raise urllib.error.HTTPError(url, 503, "warming up", hdrs={}, fp=None)
        return {"data": [{"b64_json": b64}]}

    monkeypatch.setattr(tiiny, "_http_json", fake_http)
    monkeypatch.setattr(tiiny.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        tiiny,
        "ensure_tiiny_model_loaded",
        lambda *a, **k: {"status": "launched", "model_id": tiiny.TIINY_ZIMAGE_MODEL},
    )

    out = tiiny.generate_tiiny_image(
        "http://npu-box.local:8848",
        "rainy rooftop",
        tmp_path / "z.png",
        width=128,
        height=128,
    )
    assert out["ok"] is True
    assert attempts[0] == 3


# ---------------------------------------------------------------------------
# 6. ceil32 Dimension Clamp & Reference Geometry Check
# ---------------------------------------------------------------------------


def test_dimension_clamp_and_ref_geometry_guard(tmp_path):
    with pytest.raises(ValueError, match="64px"):
        tiiny._clamp_zimage_dimensions(100, 100)

    big_w, big_h = tiiny._clamp_zimage_dimensions(2048, 2048, max_ceil32_tokens=9216)
    assert big_w % 64 == 0 and big_h % 64 == 0
    assert (big_w // 16) * (big_h // 16) <= 9216

    tiny_ref = tmp_path / "tiny_ref.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(tiny_ref)
    with pytest.raises(ValueError, match="Directive 5"):
        tiiny._encode_reference_image_data_uri(tiny_ref)


# ---------------------------------------------------------------------------
# 7. TiinyAdapter Dual Protocol + LMStudio / Ollama / OpenAICompat Writers
# ---------------------------------------------------------------------------


def test_tiiny_and_writer_adapters(monkeypatch):
    # Strip <think> & extract JSON
    raw_txt = "<think>reasoning step\nhidden</think>\n```json\n{\"beat\": \"reveal\"}\n```"
    clean, thinking = writer.strip_llm_thinking(raw_txt)
    assert clean.startswith("```json")
    assert thinking == "reasoning step\nhidden"
    assert writer.extract_json_object(raw_txt) == {"beat": "reveal"}

    # TiinyAdapter implements both ImageEngineAdapter and WriterEngineAdapter
    eng_tiiny = _make_tiiny_engine()
    t_adapter = tiiny.TiinyAdapter()
    monkeypatch.setattr(
        tiiny,
        "discover_tiiny",
        lambda **kw: {
            "up": True,
            "url": "http://npu-box.local:8848",
            "chat_models": ["Qwen/Qwen3-30B-A3B"],
            "image_models": [tiiny.TIINY_ZIMAGE_MODEL],
            "vlm_models": [],
            "running_models": ["Qwen/Qwen3-30B-A3B"],
            "running_chat_models": ["Qwen/Qwen3-30B-A3B"],
            "npu_used": 40,
        },
    )
    pr = t_adapter.probe(eng_tiiny)
    assert pr.status == "online"
    assert pr.npu_headroom == 48

    monkeypatch.setattr(
        tiiny,
        "call_tiiny_chat",
        lambda *a, **kw: {
            "raw_content": "script beat",
            "reasoning_field": "",
            "model": "Qwen/Qwen3-30B-A3B",
            "tool_calls": [],
        },
    )
    chat_res = t_adapter.chat(eng_tiiny, [{"role": "user", "content": "hi"}])
    assert chat_res["content"] == "script beat"

    # LMStudioAdapter verifies loaded_models after load AND never emits response_format
    eng_lms = EngineConfig(
        id="lms-1",
        name="LM Studio",
        role="writer",
        adapter="lm_studio",
        endpoint="http://workstation.local:1234",
        default_model="qwen2.5-coder",
        enabled=True,
    )
    lms_adapter = writer.LMStudioAdapter()
    discover_seq = [
        {
            "up": True,
            "url": "http://workstation.local:1234",
            "loaded_models": [],
            "models": ["qwen2.5-coder"],
            "vlm_models": [],
            "loaded_instance_ids": {},
        },
        {
            "up": True,
            "url": "http://workstation.local:1234",
            "loaded_models": ["qwen2.5-coder"],
            "models": ["qwen2.5-coder"],
            "vlm_models": [],
            "loaded_instance_ids": {},
        },
    ]
    monkeypatch.setattr(
        writer,
        "discover_lmstudio",
        lambda *a, **k: (
            discover_seq.pop(0)
            if discover_seq
            else {
                "up": True,
                "url": "http://workstation.local:1234",
                "loaded_models": ["qwen2.5-coder"],
                "models": ["qwen2.5-coder"],
                "vlm_models": [],
                "loaded_instance_ids": {},
            }
        ),
    )

    seen_lms_payloads = []

    class _FakeHttpResp:
        def __init__(self, obj):
            self._obj = obj

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self._obj).encode("utf-8")

    def fake_urlopen(req, timeout=10.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
        seen_lms_payloads.append((url, body))
        if "/model/load" in url:
            return _FakeHttpResp({"status": "loaded"})
        if url.endswith("/api/tags"):
            return _FakeHttpResp({"models": [{"name": "llama3.2"}]})
        if url.endswith("/api/chat"):
            return _FakeHttpResp({"model": "llama3.2", "message": {"content": "ollama reply"}})
        if url.endswith("/v1/models"):
            return _FakeHttpResp({"data": [{"id": "gpt-4o-mini"}]})
        if "chat/completions" in url and "8000" in url:
            return _FakeHttpResp({"choices": [{"message": {"content": "oai reply"}}]})
        return _FakeHttpResp(
            {"choices": [{"message": {"content": "<think>plan</think>{\"scene\": 1}"}}]}
        )

    monkeypatch.setattr(writer.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(writer, "_probe_url_port", lambda *a, **k: True)

    lms_out = lms_adapter.chat(eng_lms, [{"role": "user", "content": "write scene"}])
    assert lms_out["content"] == '{"scene": 1}'
    assert lms_out["reasoning"] == "plan"
    chat_payload = [p for u, p in seen_lms_payloads if "chat/completions" in u and "1234" in u][0]
    assert "response_format" not in chat_payload

    # OllamaAdapter & OpenAICompatAdapter checks
    eng_ollama = EngineConfig(
        id="ollama-1",
        name="Ollama",
        role="writer",
        adapter="ollama",
        endpoint="http://localhost:11434",
        default_model="llama3.2",
        enabled=True,
    )
    ol_adapter = writer.OllamaAdapter()
    assert ol_adapter.probe(eng_ollama).online is True
    assert ol_adapter.chat(eng_ollama, [{"role": "user", "content": "hi"}])["content"] == "ollama reply"

    eng_oai = EngineConfig(
        id="oai-1",
        name="OpenAI Compat",
        role="writer",
        adapter="openai_compat",
        endpoint="http://localhost:8000",
        default_model="gpt-4o-mini",
        enabled=True,
    )
    oai_adapter = writer.OpenAICompatAdapter()
    assert oai_adapter.probe(eng_oai).online is True
    assert oai_adapter.chat(eng_oai, [{"role": "user", "content": "hi"}])["content"] == "oai reply"


def test_lmstudio_chat_raises_when_model_load_verification_fails(monkeypatch):
    eng_lms = EngineConfig(
        id="lms-fail-load",
        name="LM Studio",
        role="writer",
        adapter="lm_studio",
        endpoint="http://workstation.local:1234",
        default_model="qwen2.5-coder",
        enabled=True,
    )
    lms_adapter = writer.LMStudioAdapter()
    monkeypatch.setattr(
        writer,
        "discover_lmstudio",
        lambda *a, **k: {
            "up": True,
            "url": "http://workstation.local:1234",
            "loaded_models": [],
            "models": ["qwen2.5-coder"],
            "vlm_models": [],
            "loaded_instance_ids": {},
        },
    )
    monkeypatch.setattr(writer, "ensure_lmstudio_model_loaded", lambda *a, **k: False)
    monkeypatch.setattr(
        writer.urllib.request,
        "urlopen",
        lambda *a, **k: pytest.fail("/v1/chat/completions must not be called when model load fails"),
    )
    with pytest.raises(RuntimeError, match="failed to load/verify model qwen2.5-coder"):
        lms_adapter.chat(eng_lms, [{"role": "user", "content": "hello"}])
