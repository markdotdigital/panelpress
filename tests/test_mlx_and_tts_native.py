"""Tests for native Apple Silicon MLX tool-calling, modern sampler/VLM fallbacks, and Kokoro/mlx_audio TTS."""

from __future__ import annotations

import io
import json
import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from panelpress.adapters.kokoro_tts import KokoroTTSAdapter
from panelpress.adapters.mlx_local import (
    MLX_DEFAULT_BRAIN_MODEL,
    MLXLocalAdapter,
    _extract_inline_tool_calls,
)
from panelpress.adapters.qwen3_tts import Qwen3TTSAdapter
from panelpress.models import EngineConfig


def _make_wav_bytes(duration_sec: float = 0.1, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n = max(1, int(duration_sec * sample_rate))
    pcm = (np.ones(n, dtype=np.int16) * 500).tobytes()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_mlx_local_tool_calling_and_modern_sampler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_apple_silicon", lambda: True)

    seen: dict[str, Any] = {}

    class _TokenizerWithTools:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tools: list[dict[str, Any]] | None = None,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            del tokenize, add_generation_prompt
            seen["tpl_tools"] = tools
            seen["tpl_msgs"] = messages
            return "PROMPT_WITH_TOOLS"

    fake_lm = types.ModuleType("mlx_lm")
    fake_lm.load = lambda mid: ({"m": mid}, _TokenizerWithTools())  # type: ignore[attr-defined]

    def _fake_lm_generate(_m: Any, _t: Any, *, prompt: str, sampler: Any = None, **kw: Any) -> str:
        seen["lm_prompt"] = prompt
        seen["lm_sampler"] = sampler
        seen["lm_kw"] = kw
        return (
            "Checking page 1 now.\n"
            '<tool_call>{"name": "composite_page", "arguments": {"page_number": 1}}</tool_call>'
        )

    fake_lm.generate = _fake_lm_generate  # type: ignore[attr-defined]

    fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")
    fake_sample_utils.make_sampler = lambda *, temp=0.0: ("SAMPLER", temp)  # type: ignore[attr-defined]

    fake_vlm = types.ModuleType("mlx_vlm")
    fake_vlm.load = lambda mid: (types.SimpleNamespace(config={}), object())  # type: ignore[attr-defined]

    def _fake_vlm_generate(
        _m: Any, _p: Any, prompt: str, *, temperature: float | None = None, **kw: Any
    ) -> types.SimpleNamespace:
        seen["vlm_prompt"] = prompt
        seen["vlm_temperature"] = temperature
        seen["vlm_kw"] = kw
        return types.SimpleNamespace(
            text='```json\n{"name": "audit_slot", "arguments": {"slot_id": "s1"}}\n```'
        )

    fake_vlm.generate = _fake_vlm_generate  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_lm", fake_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample_utils)
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm)

    adapter = MLXLocalAdapter()
    eng = EngineConfig(
        id="mac-mlx",
        name="Apple MLX",
        role="writer",
        adapter="mlx_local",
        endpoint="local://mlx",
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "composite_page",
                "description": "Composite a B5 page",
                "parameters": {"type": "object", "properties": {"page_number": {"type": "integer"}}},
            },
        }
    ]

    lm_res = adapter.chat(
        eng,
        [{"role": "user", "content": "Composite page 1"}],
        model=MLX_DEFAULT_BRAIN_MODEL,
        tools=tools,
        temperature=0.35,
    )
    assert seen["tpl_tools"] == tools
    assert seen["lm_sampler"] == ("SAMPLER", 0.35)
    assert lm_res["content"] == "Checking page 1 now."
    assert len(lm_res["tool_calls"]) == 1
    assert lm_res["tool_calls"][0]["function"]["name"] == "composite_page"
    assert json.loads(lm_res["tool_calls"][0]["function"]["arguments"]) == {"page_number": 1}

    # VLM path receives temperature= (not ignored temp=) and extracts fenced tool call
    panel_img = tmp_path / "p.png"
    Image.new("RGB", (64, 64), (20, 40, 80)).save(panel_img)
    vlm_res = adapter.chat(
        eng,
        [{"role": "user", "content": "Inspect panel"}],
        images=[panel_img],
        tools=tools,
        temperature=0.2,
    )
    assert seen["vlm_temperature"] == 0.2
    assert len(vlm_res["tool_calls"]) == 1
    assert vlm_res["tool_calls"][0]["function"]["name"] == "audit_slot"
    assert vlm_res["content"] == ""


def test_mlx_local_tool_template_fallback_when_apply_chat_template_rejects_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("panelpress.adapters.mlx_local.is_apple_silicon", lambda: True)
    captured_msgs: list[list[dict[str, Any]]] = []

    class _LegacyTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            del tokenize, add_generation_prompt
            captured_msgs.append(messages)
            return "FALLBACK_PROMPT"

    fake_lm = types.ModuleType("mlx_lm")
    fake_lm.load = lambda mid: ({"m": mid}, _LegacyTokenizer())  # type: ignore[attr-defined]
    fake_lm.generate = lambda _m, _t, **_kw: "Done"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", None)

    adapter = MLXLocalAdapter()
    eng = EngineConfig(
        id="mac-mlx",
        name="Apple MLX",
        role="writer",
        adapter="mlx_local",
        endpoint="local://mlx",
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_page_panels",
                "description": "Write panels",
                "parameters": {"type": "object"},
            },
        }
    ]
    res = adapter.chat(eng, [{"role": "user", "content": "Go"}], tools=tools)
    assert res["content"] == "Done"
    assert captured_msgs
    assert captured_msgs[0][0]["role"] == "system"
    assert "write_page_panels" in captured_msgs[0][0]["content"]

    cleaned, calls = _extract_inline_tool_calls("plain text only")
    assert cleaned == "plain text only"
    assert calls == []


def test_qwen3_tts_mlx_audio_file_and_generator_and_kokoro_result_dataclass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Modern mlx_audio.tts.generate.generate_audio writing WAV file to output_path and returning True
    captured_kw: dict[str, Any] = {}

    def _modern_generate_audio(
        *,
        text: str,
        model: Any = None,
        instruct: str | None = None,
        lang_code: str = "en",
        output_path: str | None = None,
        file_prefix: str = "audio",
        audio_format: str = "wav",
        join_audio: bool = False,
        play: bool = False,
        verbose: bool = True,
    ) -> bool:
        del text, model, instruct, lang_code, play, verbose
        captured_kw["output_path"] = output_path
        captured_kw["file_prefix"] = file_prefix
        captured_kw["join_audio"] = join_audio
        assert output_path is not None
        out_file = Path(output_path) / f"{file_prefix}.{audio_format}"
        out_file.write_bytes(_make_wav_bytes(0.15))
        return True

    fake_gen_mod = types.ModuleType("mlx_audio.tts.generate")
    fake_gen_mod.generate_audio = _modern_generate_audio  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.ModuleType("mlx_audio.tts"))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.generate", fake_gen_mod)
    monkeypatch.setattr("panelpress.adapters.qwen3_tts.is_qwen_tts_python_available", lambda: False)
    monkeypatch.setattr("panelpress.adapters.qwen3_tts.is_mlx_audio_available", lambda: True)

    q_adp = Qwen3TTSAdapter()
    q_eng = EngineConfig(
        id="qwen3-mlx",
        name="Qwen3 MLX",
        role="tts",
        adapter="qwen3_tts",
        endpoint="local://qwen3-tts",
    )
    res = q_adp.synthesize_speech(q_eng, "Hold the line!", instruct="dramatic")
    assert res["audio_bytes"][:4] == b"RIFF"
    assert res["mode"] == "qwen3_tts_mlx_audio"
    assert captured_kw["join_audio"] is True
    assert not Path(captured_kw["output_path"]).exists()

    # 2. Kokoro KPipeline Result-like dataclass (NOT isinstance tuple) with .audio attribute
    class _FakeResult:
        def __init__(self, audio: np.ndarray) -> None:
            self.graphemes = "hi"
            self.phonemes = "haɪ"
            self.audio = audio

        def __len__(self) -> int:
            return 3

        def __getitem__(self, idx: int) -> Any:
            return [self.graphemes, self.phonemes, self.audio][idx]

    class _FakeKPipeline:
        def __init__(self, lang_code: str, repo_id: str | None = None, device: str | None = None) -> None:
            self.lang_code = lang_code
            self.repo_id = repo_id
            self.device = device

        def __call__(self, text: str, voice: str = "af_heart", speed: float = 1.0):
            del text, voice, speed
            yield _FakeResult(np.ones(2400, dtype=np.float32) * 0.2)

    fake_kokoro = types.ModuleType("kokoro")
    fake_kokoro.KPipeline = _FakeKPipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro", fake_kokoro)
    monkeypatch.delitem(sys.modules, "kokoro_onnx", raising=False)
    monkeypatch.setattr("panelpress.adapters.kokoro_tts._is_module_available", lambda m: m == "kokoro")

    k_adp = KokoroTTSAdapter()
    k_eng = EngineConfig(
        id="kokoro-local",
        name="Kokoro",
        role="tts",
        adapter="kokoro_tts",
        endpoint="local://kokoro-82m",
    )
    k_res = k_adp.synthesize_speech(k_eng, "City lights flicker.", instruct="noir detective")
    assert k_res["audio_bytes"][:4] == b"RIFF"
    assert k_res["voice"] == "am_adam"
    assert k_res["duration_sec"] == 0.1
