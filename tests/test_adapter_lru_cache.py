from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest

from panelpress.adapters.base import resolve_max_cached_models
from panelpress.adapters.mlx_local import MLXLocalAdapter
from panelpress.adapters.qwen3_tts import Qwen3TTSAdapter
from panelpress.models import EngineConfig


def _install_fake_mlx_modules(
    monkeypatch: pytest.MonkeyPatch,
    load_events: list[tuple[str, str, int]],
    adapter: MLXLocalAdapter,
) -> tuple[list[str], list[str]]:
    lm_calls: list[str] = []
    vlm_calls: list[str] = []

    fake_lm = types.ModuleType("mlx_lm")

    def fake_lm_load(model_id: str) -> tuple[Any, Any]:
        resident = len(adapter._lm_cache) + len(adapter._vlm_cache)
        load_events.append(("lm", model_id, resident))
        lm_calls.append(model_id)
        return (f"lm:{model_id}", f"tok:{model_id}")

    def fake_lm_generate(model: Any, tokenizer: Any, **kwargs: Any) -> str:
        return f"ok:{model}"

    fake_lm.load = fake_lm_load  # type: ignore[attr-defined]
    fake_lm.generate = fake_lm_generate  # type: ignore[attr-defined]

    fake_vlm = types.ModuleType("mlx_vlm")

    def fake_vlm_load(model_id: str) -> tuple[Any, Any]:
        resident = len(adapter._lm_cache) + len(adapter._vlm_cache)
        load_events.append(("vlm", model_id, resident))
        vlm_calls.append(model_id)
        return (f"vlm:{model_id}", f"proc:{model_id}")

    def fake_vlm_generate(model: Any, processor: Any, prompt: str, **kwargs: Any) -> str:
        return f"vlm_ok:{model}"

    fake_vlm.load = fake_vlm_load  # type: ignore[attr-defined]
    fake_vlm.generate = fake_vlm_generate  # type: ignore[attr-defined]
    fake_vlm.prompt_utils = types.SimpleNamespace(  # type: ignore[attr-defined]
        apply_chat_template=lambda proc, cfg, prompt, num_images=0: prompt
    )

    monkeypatch.setitem(sys.modules, "mlx_lm", fake_lm)
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm)
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_mlx_lm_available", lambda: True)
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_mlx_vlm_available", lambda: True)
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_apple_silicon", lambda: True)
    return lm_calls, vlm_calls


def test_resolve_max_cached_models_precedence_and_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PANELPRESS_MLX_MAX_CACHED_MODELS", raising=False)
    assert resolve_max_cached_models(1, None, env_var="PANELPRESS_MLX_MAX_CACHED_MODELS") == 1

    monkeypatch.setenv("PANELPRESS_MLX_MAX_CACHED_MODELS", "3")
    assert resolve_max_cached_models(1, None, env_var="PANELPRESS_MLX_MAX_CACHED_MODELS") == 3

    monkeypatch.setenv("PANELPRESS_MLX_MAX_CACHED_MODELS", "0")
    assert resolve_max_cached_models(1, None, env_var="PANELPRESS_MLX_MAX_CACHED_MODELS") == 1

    monkeypatch.setenv("PANELPRESS_MLX_MAX_CACHED_MODELS", "not-a-number")
    assert resolve_max_cached_models(2, None, env_var="PANELPRESS_MLX_MAX_CACHED_MODELS") == 2

    eng = EngineConfig(
        id="mlx-test",
        name="MLX",
        adapter="mlx_local",
        role="writer",
        extra={"max_cached_models": 4},
    )
    assert resolve_max_cached_models(1, eng, env_var="PANELPRESS_MLX_MAX_CACHED_MODELS") == 4

    eng_invalid = EngineConfig(
        id="mlx-test",
        name="MLX",
        adapter="mlx_local",
        role="writer",
        extra={"max_cached_models": True},
    )
    assert resolve_max_cached_models(1, eng_invalid, env_var="PANELPRESS_MLX_MAX_CACHED_MODELS") == 1


def test_mlx_adapter_evicts_prior_lm_and_vlm_when_limit_is_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = MLXLocalAdapter()
    events: list[tuple[str, str, int]] = []
    release_calls: list[int] = []
    monkeypatch.setattr(
        "panelpress.adapters.mlx_local.release_accelerator_cache",
        lambda: release_calls.append(1),
    )
    _install_fake_mlx_modules(monkeypatch, events, adapter)

    adapter._load_lm("lm-a")
    assert list(adapter._lm_cache.keys()) == ["lm-a"]
    assert list(adapter._vlm_cache.keys()) == []

    # Loading second LM must evict lm-a BEFORE calling mlx_lm.load (resident == 0 during load).
    adapter._load_lm("lm-b")
    assert events[-1] == ("lm", "lm-b", 0)
    assert list(adapter._lm_cache.keys()) == ["lm-b"]
    assert len(release_calls) == 1

    # Switching from LM to VLM under limit=1 must evict lm-b BEFORE loading vlm-c.
    adapter._load_vlm("vlm-c")
    assert events[-1] == ("vlm", "vlm-c", 0)
    assert list(adapter._lm_cache.keys()) == []
    assert list(adapter._vlm_cache.keys()) == ["vlm-c"]
    assert len(release_calls) == 2

    adapter.clear_cache()
    assert len(adapter._lm_cache) == 0
    assert len(adapter._vlm_cache) == 0
    assert len(release_calls) == 3


def test_mlx_adapter_lru_promotion_and_engine_override(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = MLXLocalAdapter(max_cached_models=2)
    events: list[tuple[str, str, int]] = []
    _install_fake_mlx_modules(monkeypatch, events, adapter)

    adapter._load_lm("lm-1")
    adapter._load_lm("lm-2")
    assert list(adapter._lm_cache.keys()) == ["lm-1", "lm-2"]

    # Touch lm-1 so lm-2 becomes the LRU victim.
    adapter._load_lm("lm-1")
    assert list(adapter._lm_cache.keys()) == ["lm-2", "lm-1"]

    # Loading lm-3 must evict lm-2, retaining lm-1 + lm-3.
    adapter._load_lm("lm-3")
    assert list(adapter._lm_cache.keys()) == ["lm-1", "lm-3"]

    # Cross-cache via chat() with engine.extra override back down to 1 evicts remaining LMs.
    eng = EngineConfig(
        id="mlx-local",
        name="MLX Local",
        adapter="mlx_local",
        role="writer",
        endpoint="local://mlx",
        default_model="lm-3",
        extra={"max_cached_models": 1},
    )
    res = adapter.chat(
        eng,
        [{"role": "user", "content": "describe scene"}],
        model="mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
    )
    assert res["model"] == "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
    assert list(adapter._lm_cache.keys()) == []
    assert list(adapter._vlm_cache.keys()) == ["mlx-community/Qwen2.5-VL-7B-Instruct-4bit"]


def test_qwen3_tts_adapter_bounded_lru_cache_and_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = Qwen3TTSAdapter()
    load_events: list[tuple[str, int]] = []
    release_calls: list[int] = []

    class _FakeTTSModel:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def generate_voice_design(self, **kwargs: Any) -> tuple[np.ndarray, int]:
            return (np.zeros(240, dtype=np.float32), 24000)

        def generate_voice_clone(self, **kwargs: Any) -> tuple[np.ndarray, int]:
            return (np.zeros(240, dtype=np.float32), 24000)

    fake_mod = types.ModuleType("qwen_tts")

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(model_id: str) -> _FakeTTSModel:
            load_events.append((model_id, len(adapter._model_cache)))
            return _FakeTTSModel(model_id)

    fake_mod.Qwen3TTSModel = _FakeModelCls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_mod)
    monkeypatch.setattr("panelpress.adapters.qwen3_tts.is_qwen_tts_python_available", lambda: True)
    monkeypatch.setattr(
        "panelpress.adapters.qwen3_tts.release_accelerator_cache",
        lambda: release_calls.append(1),
    )

    eng_one = EngineConfig(
        id="qwen3-tts",
        name="Qwen3-TTS",
        adapter="qwen3_tts",
        role="tts",
        endpoint="local://qwen3-tts",
    )
    adapter.synthesize_speech(
        eng_one,
        "Line one",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    )
    assert list(adapter._model_cache.keys()) == ["Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"]

    # Loading Base model under limit=1 must evict VoiceDesign before loading Base.
    adapter._load_qwen_tts_model("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    assert load_events[-1] == ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", 0)
    assert list(adapter._model_cache.keys()) == ["Qwen/Qwen3-TTS-12Hz-1.7B-Base"]
    assert len(release_calls) == 1

    # With engine override max_cached_models=2, retain two and respect LRU order.
    eng_two = EngineConfig(
        id="qwen3-tts",
        name="Qwen3-TTS",
        adapter="qwen3_tts",
        role="tts",
        endpoint="local://qwen3-tts",
        extra={"max_cached_models": 2},
    )
    adapter.synthesize_speech(
        eng_two,
        "Line two",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    )
    assert list(adapter._model_cache.keys()) == [
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    ]
    # Hit Base -> moves Base to MRU; VoiceDesign becomes LRU victim.
    adapter._load_qwen_tts_model("Qwen/Qwen3-TTS-12Hz-1.7B-Base", max_cached_models=2)
    assert list(adapter._model_cache.keys()) == [
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    ]
    adapter._load_qwen_tts_model("Qwen/Qwen3-TTS-12Hz-0.6B-Base", max_cached_models=2)
    assert list(adapter._model_cache.keys()) == [
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    ]

    adapter.clear_cache()
    assert len(adapter._model_cache) == 0
