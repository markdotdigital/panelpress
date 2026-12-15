# 03 — Kokoro-82M TTS & OpenRouter / OpenAI-Compatible Brain + VLM Critic

**Navigation:** [00 — Overview & Market Matrix](00-overview-and-market-matrix.md) | [01 — Declarative Model Registry](01-declarative-model-registry.md) | [02 — ComfyUI Adapter & Workflows](02-comfyui-adapter-and-workflows.md)  
**Milestone Ownership:** `M3: Kokoro-82M Local CPU/GPU TTS` & `M4: OpenRouter & OpenAI-Compat Brain + Multimodal VLM Critic`  
**Depends On:** M1 (`AdapterType`, `EngineRole`, `EngineRegistry`)

---

## 1. Track 3A — Kokoro-82M Local CPU/GPU TTS Adapter (`M3`)

**Deliverables:**
- `src/panelpress/adapters/kokoro_tts.py` *(new)*
- `src/panelpress/audio_service.py`
- `src/panelpress/api/audio.py`
- `tests/test_kokoro_tts.py` *(new)*

### 1.1 License & Clean-Room Guarantee
- Apache-2.0 **Kokoro-82M** ONLY. Zero references to CC-BY-NC F5-TTS anywhere in code, defaults, or docs.
- Optional runtime dependency handling (`kokoro_onnx` or `kokoro` Python package, OR local OpenAI-compatible Kokoro HTTP server such as Kokoro-FastAPI `/v1/audio/speech`). Zero network fetches in tests; never fails import if `kokoro` / `kokoro_onnx` / `onnxruntime` are absent from core `.venv`.

### 1.2 Model & Engine Contract
- Extend `EngineRole = Literal["image", "writer", "both", "tts"]` and `AdapterType` with `"kokoro_tts"` in `models.py` (`_validate_adapter_constraints`: `"kokoro_tts"` requires `role == "tts"`, `endpoint` defaults to `"local://kokoro-82m"` if omitted or may be an `http(s)://...` sidecar URL).
- `KokoroTTSAdapter` (`src/panelpress/adapters/kokoro_tts.py`):
  - `adapter_type: ClassVar[str] = "kokoro_tts"`
  - `probe(engine) -> EngineProbeResult`:
    - If `endpoint` starts with `http://` or `https://`: `GET /health` or `GET /v1/audio/voices` (or `/models`) -> online/offline + available voices.
    - If `endpoint` is `local://...`: checks whether `kokoro_onnx` / `kokoro` is importable AND local weights exist (from `engine.extra.get("model_path")` / `PANELPRESS_KOKORO_MODEL_PATH` / default cache), reporting `online=True` when ready or `online=False` with clear setup hint when optional local runtime/weights aren't installed.
  - `is_local_runtime_available() -> bool`: fast cached check (overridable/mockable in tests) verifying whether in-process `kokoro_onnx` / `kokoro` + weights are ready without downloading anything automatically in offline mode.
  - `select_voice(instruct: str, *, speaker: str = "", voice_override: str | None = None) -> str`:
    - Maps cast voice description / speaker cues deterministically to canonical Kokoro-82M voices:
      - Female default / warm / young: `af_heart`, `af_bella`, `af_nicole`, `af_sky`
      - Female British / crisp / narrator: `bf_emma`, `bf_isabella`
      - Male default / gravelly / deep / detective: `am_adam`, `am_michael`, `am_onyx`
      - Male British / aristocratic / dry: `bm_george`, `bm_lewis`
      - Explicit Kokoro voice ID in `instruct` (e.g. `voice:am_adam` or exact `af_heart`) is honored directly.
  - `synthesize_speech(engine, text, *, model="kokoro-82m", instruct="", voice=None, speed=1.0, response_format="wav") -> dict[str, Any]`:
    - Returns `{"audio_bytes": wav_bytes, "mime_type": "audio/wav", "duration_sec": float, "model": "kokoro-82m", "voice": voice_id}` where `wav_bytes` is valid 24kHz mono PCM16 RIFF WAV (`b"RIFF"...`).
    - HTTP sidecar path posts JSON `{"model": "kokoro", "input": text, "voice": voice_id, "speed": speed, "response_format": "wav"}` to `{endpoint}/v1/audio/speech`.
    - Local Python path calls `kokoro_onnx.Kokoro` or `kokoro.KPipeline` on CPU/MPS/CUDA (`device` auto or `engine.extra["device"]`), encodes float32 waveform (`24000 Hz`) into mono PCM16 RIFF WAV using stdlib `wave` + `numpy`.

### 1.3 Precedence & Cache Consistency in `audio_service.py`
Preserve 100% of existing tests (`test_audio_drama_r6.py`, `test_audio_playback.py`) while making Kokoro-82M the universal zero-GPU local default:
1. **Explicit `requested_engine_id`:** route strictly to that engine (`tiiny_ai` or `kokoro_tts`).
2. **Configured `tiiny_ai` engine:** if an enabled `tiiny_ai` engine exists AND succeeds, synthesize via `tiiny_ai` (preserves NPU VoiceDesign priority). If a configured `tiiny_ai` engine errors and **no** explicit `kokoro_tts` engine is enabled, fall back directly to `browser_speech` (preserving `test_audio_playback.py` deterministically even when `kokoro_onnx` is installed on the host).
3. **Kokoro-82M tier:** activate if an enabled `kokoro_tts` engine is configured (even as explicit fallback when `tiiny_ai` is busy/errored), OR when **no** `tiiny_ai` engine is configured and `is_local_runtime_available()` is `True`:
   - Synthesize with `model="kokoro-82m"`, apply existing `apply_voice_style_dsp(raw_audio, norm_style)`, write to project `audio/{cache_key}.wav`, return `audio_url`, `engine_id` (`eng.id` or `"kokoro-local"`), `model="kokoro-82m"`, `voice=voice_id`, `fallback_mode=None`.
   - **Cache-key consistency:** `build_playback_script` MUST resolve the active default TTS cache-key model (`"kokoro-82m:{voice_id}"` when Kokoro is the active tier vs `TIINY_TTS_VOICEDESIGN_MODEL` when Tiiny is active, or compute `voice_id = KokoroTTSAdapter.select_voice(instruct, speaker=...)`) identically to `synthesize_text_cached`, so `GET /playback/script` immediately reflects `cached: True` and valid `audio_url` after synthesis.
4. **Final fallback:** `fallback_mode="browser_speech"`, `audio_url=None`, `warning=...`.
5. **`auto_cast_project_voices` (`audio_service.py`):** select any enabled writer engine via `engine_registry.get_writer_adapter(e.adapter) is not None` (or include `"openrouter"`) instead of hardcoding the 4-adapter set.

### 1.4 Verification Requirements (`tests/test_kokoro_tts.py`)
- Zero-network offline test verifying `KokoroTTSAdapter` (mocked local `kokoro_onnx`/`kokoro` path AND ephemeral `127.0.0.1` OpenAI-compat Kokoro HTTP sidecar), deterministic voice selection (`af_heart`, `am_adam`, `bf_emma`, `bm_george`), WAV RIFF integrity, `apply_voice_style_dsp` (`whisper`, `shout`, `thought`), `build_playback_script` + `synthesize_text_cached` cache-key parity, fallback chain (`tiiny_ai` error -> `browser_speech` preserved; explicit `kokoro_tts` or no-`tiiny_ai` local runtime -> Kokoro WAV), `auto_cast_project_voices` with `openrouter`, and explicit check that no CC-BY-NC F5-TTS assets or defaults exist.

---

## 2. Track 3B — OpenRouter & OpenAI-Compatible Brain + Multimodal VLM Critic (`M4`)

**Deliverables:**
- `src/panelpress/adapters/writer.py`
- `src/panelpress/qa_service.py`
- `src/panelpress/page_critic.py`
- `src/panelpress/showrunner.py`
- `tests/test_openrouter_and_vlm.py` *(new)*

### 2.1 `AdapterType` & `EngineConfig` (`src/panelpress/models.py`)
- Extend `AdapterType` with `"openrouter"`.
- `_validate_adapter_constraints`: `"openrouter"` requires `role == "writer"`; if `endpoint` omitted on `"openrouter"`, default to `"https://openrouter.ai/api/v1"`. Recommended `api_key_env` default in UI: `"OPENROUTER_API_KEY"`.

### 2.2 `OpenAICompatAdapter` & `OpenRouterAdapter` (`src/panelpress/adapters/writer.py`)
- Refactor `OpenAICompatAdapter` base URL normalization (`_v1_base_url(endpoint)`) cleanly so endpoints like:
  - `http://127.0.0.1:8000` -> `http://127.0.0.1:8000/v1`
  - `http://127.0.0.1:8000/v1` -> `http://127.0.0.1:8000/v1`
  - `https://openrouter.ai/api` -> `https://openrouter.ai/api/v1`
  - `https://openrouter.ai/api/v1` -> `https://openrouter.ai/api/v1`
  all resolve `{base}/models` and `{base}/chat/completions` cleanly without double `/v1/v1`.
- Add header builder `_build_headers(engine)`:
  - Bearer token from `os.getenv(engine.api_key_env or engine.secret_env)` first, falling back to `OPENROUTER_API_KEY` when `adapter == "openrouter"` (or `OPENAI_API_KEY` for `openai_compat` if set). Never log or expose tokens.
  - For `openrouter` (or when `engine.extra` specifies `http_referer`/`x_title`): send `HTTP-Referer` (default `"https://panelpress.dev"`) and `X-Title` (default `"PanelPress"`).
  - Merge optional `engine.extra.get("extra_headers")` (`dict[str, str]`, skipping any invalid keys).
- `probe(engine)`:
  - `GET {base}/models` -> parse `data[]`. Extract OpenRouter/OpenAI-compat model capabilities when available (`architecture.modality` / `architecture.input_modalities` containing `"image"` -> mark `supports_vision=True` in probe details; also fall back to `VLM_HEURISTIC_TOKENS` + `gpt-4o`/`gemini`/`claude`/`qwen-vl`/`pixtral`/`llama-3.2-vision`/`llama-4`).
  - If `adapter == "openrouter"` (or `api_key_env`/`secret_env` configured) and env var is missing/blank, report `online=False`, `status="offline"`, `shared_secret_missing=True` (actionable error, zero silent unauthenticated hang).
- `chat(engine, messages, *, model=None, tools=None, images=None, temperature=0.4, max_tokens=2048, priority="interactive", json_mode=False, **kwargs)`:
  - Multimodal support: whenever `images` is non-empty, call `prepare_openai_multimodal_messages(messages, images)` (base64 `data:image/png;base64,...` / `image/jpeg` `image_url` blocks), ensuring existing `image_url` blocks already present on messages are preserved without corruption.
  - Tool calling: attach `tools` + `tool_choice="auto"` when provided; keep/normalize returned `tool_calls` in **exact OpenAI nested shape** `[{"id": str, "type": "function", "function": {"name": str, "arguments": str | dict}}]` (required by `showrunner.py`).
  - JSON mode & HTTP-200 error resilience: when `json_mode=True`, include `response_format={"type": "json_object"}`. If upstream returns HTTP `400`/`422` complaining about `response_format`/`json_object` unsupported on a model, automatically retry once without `response_format` so OpenRouter models still work cleanly via `extract_json_object()`. If OpenRouter returns HTTP `200` with `{"error": {"message": ..., "code": ...}}` and no `choices` (or HTTP `402`/`429`/`502`/`503`), raise an explicit `RuntimeError` with status/code/message instead of `IndexError`.
  - Strip `<think>...</think>` via `strip_llm_thinking()`.
  - Return `{"mode": engine.adapter, "model": used_model, "content": clean_text, "raw_content": raw_text, "tool_calls": tool_calls, "usage": usage}` (so `mode` is `"openrouter"` for `OpenRouterAdapter` and `"openai_compat"` for `OpenAICompatAdapter`).

### 2.3 VLM Critic & Showrunner Integration (`qa_service.py`, `page_critic.py`, `render_service.py`, `showrunner.py`)
- `qa_service.py`:
  - `_VLM_MODE_BY_ADAPTER["openrouter"] = "openrouter_vlm"`
  - `_PREFIX_TO_ADAPTER["openrouter"] = "openrouter"`
  - `_ADAPTER_PRIORITY`: include `"openrouter"` (priority `3` alongside `"openai_compat"`, preserving local-first priority order `tiiny_ai: 0`, `lm_studio: 1`, `ollama: 2`, or configurable via `preferred_engine_id` / `vlm_engine_id`).
  - Update ALL `json_mode` sites (`L767`, `L943`, `L2012`, `L2040`) to `in {"ollama", "openai_compat", "openrouter"}`, and update fallback vision token heuristics with `gpt-4o`, `claude`, `llama-4`, `pixtral`, `qwen2.5-vl`, `qwen3-vl`.
- `render_service.py`:
  - `real_vlm = vlm_mode in {"tiiny_vlm", "lmstudio_vlm", "ollama_vlm", "openai_compat_vlm", "openrouter_vlm"}`
- `showrunner.py`:
  - Update `_engine_probably_supports_vision` (`engine.adapter in {"lm_studio", "ollama", "openai_compat", "openrouter"}`) and add `"openrouter"` / `"claude"` / `"pixtral"` / `"llama-4"` / `"internvl"` / `"qwen2.5-vl"` / `"qwen3-vl"` vision checks.
  - Dynamically append genre-ranked installed recommendations when available.
  - Ensure M1 `EngineRegistry.__init__` registers `"openrouter"` behind `try ... except ImportError` (implemented in M4 `writer.py`).

### 2.4 Verification Requirements (`tests/test_openrouter_and_vlm.py`)
- Ephemeral `127.0.0.1` mock OpenRouter/OpenAI-compat server verifying `/models` vision tagging, `/chat/completions` headers (`Authorization`, `HTTP-Referer`, `X-Title`), `api_key_env or secret_env` precedence, OpenAI nested tool calling for Showrunner (`{"id", "type": "function", "function": {"name", "arguments"}}`), multimodal base64 `image_url` VLM Critic (`qa_service.audit_panel_image`, `audit_cast_sheet_image`, and `page_critic.audit_composited_page`), `json_mode` 400/422 fallback retry, HTTP-200 `{"error": ...}` envelope handling, and missing `OPENROUTER_API_KEY` actionable offline reporting.
