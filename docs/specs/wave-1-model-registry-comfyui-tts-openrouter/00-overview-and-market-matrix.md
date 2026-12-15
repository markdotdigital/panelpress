# 00 — Wave 1 Architecture Overview & 80/20 Market Coverage Matrix

**Status:** Canonical Pre-Build Engineering Specification for Wave 1  
**Governing Rules:** `AGENTS.md` (Clean-Room OSS Hygiene, Fail-Fast Directive 5, Protected Node Human-Only Boundary, Print & Canvas Invariants, Required Verification Gates)

---

## 1. Specification Contents

1. **[00 — Architecture Overview & 80/20 Market Coverage Matrix](00-overview-and-market-matrix.md)** *(this document)* — Consumer hardware/VRAM reality, 4-layer 80/20 coverage matrix, non-negotiable invariants, frontend updates, disjoint-file execution plan (M0–M6), and verification gates.
2. **[01 — Declarative Model Capability Registry](01-declarative-model-registry.md)** — Complete codebase audit, YAML + Pydantic capability registry (`model_registry.yaml` / `model_registry.py`), override merge & cache isolation, genre-ranked recommendation engine aligned to all 7 `GENRE_STYLE_PRESETS`, HTTP endpoints, and `EngineRegistry` / `RenderService` contracts.
3. **[02 — ComfyUI Adapter & Portable API Workflows](02-comfyui-adapter-and-workflows.md)** — `ComfyUIAdapter` REST + WebSocket engine client, node discovery & optional-node rewiring, 4 bundled portable API workflow templates, explicit-knob precedence, Directive 5 fail-fast mask validation, and `< 50ms` cancellation.
4. **[03 — Kokoro-82M TTS & OpenRouter / OpenAI-Compatible Brain + VLM Critic](03-kokoro-tts-and-openrouter-vlm.md)** — Apache-2.0 `KokoroTTSAdapter` (`local://` + HTTP sidecar) with deterministic voice casting and audio cache parity, plus `OpenRouterAdapter` / `OpenAICompatAdapter` multimodal VLM critic and Showrunner tool-calling integration.

---

## 2. Where 80–90% of Creators Live (Hardware & Runtimes)

### Consumer GPU VRAM Reality (Mid-2026 Steam Hardware Survey Tipping Point)
- **16 GB VRAM (~26–27%):** Recently overtook 8 GB as the #1 single GPU tier.
- **8 GB VRAM (~25–27%):** Remains sticky across budget desktops and RTX 4060-class laptops.
- **12 GB VRAM (~12–14%):** Covers RTX 3060 / 4070-class mid-range setups.
- **24 GB+ VRAM (~5–6%):** Enthusiast ceiling (RTX 4090 / 5090, RX 7900 XTX).
- **Apple Silicon Unified Memory + Zero-GPU Laptops / iPads:** The dominant non-gamer creator segment (writers, indie illustrators, mobile/laptop creators).

---

## 3. The 4-Layer 80/20 Coverage Matrix

| Layer | Target Coverage | Wave 1 & Ecosystem Priorities |
| :--- | :--- | :--- |
| **Layer A — Image Generation Runtimes** | Desktop PC GPUs (8–24 GB VRAM), Apple Silicon, & Zero-GPU Cloud | **ComfyUI** (Windows/Linux #1, P0 #1 unlock via `comfyui`), **Draw Things** (macOS/iOS/iPadOS #1, supported via `draw_things_grpc`), **fal.ai / Replicate + Gemini / OpenAI Image API** (zero-GPU TAM, P0), **Forge Neo** (6–12 GB PC GPU optional P2). |
| **Layer B — Image Model Families** | Open-Weight DiT, Anime/Manga SDXL Ecosystem, & Cloud Multi-Ref | **FLUX** (`FLUX.1` Dev/Kontext, `FLUX.2`, `FLUX.3-Klein`), **SDXL + Illustrious / Pony / NoobAI** (owns 80%+ of anime/manga/stylized LoRAs on 8–12 GB VRAM), **Qwen-Image** (`2.1` / `Edit` / `Turbo`), **Z-Image / Z-Image-Turbo**, **Cloud Multi-Ref** (`FLUX.2/Kontext` 5–10 refs, `Gemini Image` up to 14 refs, `GPT Image`). |
| **Layer C — Showrunner Brain & Visual QA Critic (LLM / VLM)** | Local Open-Weight + 95% of Cloud LLM/VLM Endpoints | **Ollama & LM Studio** (supported — verify full multimodal VLM QA parity), **OpenRouter / Generic OpenAI-Compat** (P0 — single adapter covering 95% of cloud brains + VLMs), **Apple MLX** (P1), **Tiiny AI** (supported). |
| **Layer D — Local & Commercial-Safe TTS ("Play Comic" Audio Drama)** | Zero-GPU CPU Fallback + Expressive Local Neural TTS | **Kokoro-82M** (Apache 2.0, `< 2 GB` VRAM or faster-than-realtime on plain CPU — P0 universal zero-GPU default fallback), **Qwen3-TTS** (Apache 2.0, 6–12 GB VRAM/Unified/NPU, 3s cloning + VoiceDesign — P0 hero engine), **Orpheus** (Apache 2.0, P1), **Chatterbox** (MIT, audio watermarking caveat). **F5-TTS (CC-BY-NC non-commercial weights) is strictly excluded — DO NOT bundle or default.** |

### Wave 1 Scope
1. **Declarative Model Capability Registry (Foundation):** Replace hardcoded `if/elif` model heuristics with a clean YAML/JSON capability registry (`family`, `min_vram_gb`, `max_refs`, `lora_format`, `prompt_syntax`, `sampler_defaults`, `recommended_genres`). Unlocks FLUX, SDXL/Illustrious/Pony/NoobAI, Qwen-Image, Z-Image, and Cloud Multi-Ref uniformly, plus smart genre-ranked model recommendations instead of alphabetical lists. See [01 — Declarative Model Capability Registry](01-declarative-model-registry.md).
2. **ComfyUI Adapter (`comfyui`):** Ship tested, portable API workflow templates inside PanelPress (`FLUX` + LoRA/GGUF, `SDXL/Illustrious` + LoRA + IP-Adapter, `Qwen-Image`, `Inpaint`) backed by ComfyUI's native REST/WebSocket API. Unlocks ~65%+ of Windows/Linux PC GPU creators (8–24 GB VRAM) and the Civitai LoRA ecosystem. See [02 — ComfyUI Adapter & Portable API Workflows](02-comfyui-adapter-and-workflows.md).
3. **Kokoro-82M Local CPU/GPU TTS Adapter + OpenRouter / OpenAI-Compatible Brain & VLM Adapter:** Guarantees Play Comic works out-of-the-box on every machine (Apache-2.0 Kokoro-82M CPU fallback alongside existing Qwen3-TTS / Tiiny support) and gives zero-GPU/cloud creators a unified OpenRouter / OpenAI-compatible Brain + VLM Critic adapter. See [03 — Kokoro-82M TTS & OpenRouter / OpenAI-Compatible Brain + VLM Critic](03-kokoro-tts-and-openrouter-vlm.md).

---

## 4. Non-Negotiable Constraints & Invariants

Every milestone and deliverable in Wave 1 MUST preserve these invariants:

1. **Clean-Room Open-Source Hygiene (`AGENTS.md` §1):**
   - Never commit personal machine hostnames, private mesh IPs (`100.x.y.z`), user-local paths, or credentials/API keys anywhere in source, tests, YAML/JSON registries, ComfyUI workflow templates, CI workflows, or docs (`studio.local.yaml` remains gitignored).
   - Permissive licenses only: Apache-2.0 / MIT / SIL OFL 1.1. **Kokoro-82M is Apache-2.0.** **NEVER bundle, reference as default, or ship CC-BY-NC F5-TTS.**
   - Runtime container (`Dockerfile`) must stay free of Node.js; `frontend/` compiles to `src/panelpress/static/`.
   - `pyproject.toml` `[tool.hatch.build.targets.wheel].artifacts` MUST include `src/panelpress/data/**` and `src/panelpress/workflows/**` (in addition to `static/**` and `fonts/**`) so packaged wheels contain the declarative registry and ComfyUI workflow templates.
2. **Fail-Fast Tensor & Mask Invariants — Directive 5 (`AGENTS.md` §2):**
   - Inpaint requests (`POST /api/projects/{slug}/slots/{slot_id}/inpaint` and adapter `inpaint_panel`) MUST validate mask dimensions (`>= 64x64`, 64px-aligned unless `auto_align=True`) and active pixel count (`>= 100` pixels with alpha/luma `> 127`) **before** checking Protected Node approvals or touching GPU/NPU/ComfyUI queues.
   - Raise explicit domain exceptions (`MaskValidationError`, `ValueError`); fail fast with HTTP `422`.
   - **NEVER use `assert`** for runtime validation that must remain enforced under `python -O`.
3. **Protected Node Human-Only Security Boundary (`AGENTS.md` §3):**
   - `POST/DELETE /api/engines/{engine_id}/approval` remains strictly human-only (HTTP `403` for any tool/agent caller).
   - All 7 headroom checks in `ProtectedNodeGate` (`src/panelpress/approval_gate.py`) fail closed when unconfigured or unreachable.
   - Approval revocation (`DELETE /api/engines/{id}/approval` -> `ProtectedNodeGate.revoke_approval`) MUST include `"comfyui"` alongside `"draw_things_grpc"`, `"tiiny_ai"`, `"runpod_serverless"`, `"openai_image"`, `"blueprint"`, immediately signaling cancellation events and aborting in-flight ComfyUI WebSocket/REST renders (`< 50ms`).
4. **Print & Canvas Geometry Invariants (`AGENTS.md` §4):**
   - Canonical Koma-Wari pages render at `1280x1816` RGB (`ImageOps.fit` with `LANCZOS`), `512x512` audit crops extract native pixels, Tankobon PDF exports write `resolution=300.0` DPI, and balloon/caption/SFX coordinates remain normalized `[0.0, 1.0]`.
5. **Backward Compatibility & Test Preservation:**
   - Existing `studio.yaml`, `EngineConfig`, `StudioConfig`, and existing public Python signatures (`normalize_drawthings_knobs`, `compile_drawthings_prompt`, `classify_charsheet_model`, `annotate_model_catalog_entry`, `classify_model_family`, `expected_model_footprint_gb`, `synthesize_text_cached`, `audio_cache_key`, `OpenAICompatAdapter`, `PACK_MODEL_SPECS`) MUST remain 100% backward-compatible.
   - Unknown/custom user checkpoint filenames MUST gracefully fall back to heuristic inference when not explicitly matched in the declarative registry.
6. **Spec-First Documentation Parity:**
   - Maintain 100% unabridged parity between the specification documents under `docs/specs/wave-1-model-registry-comfyui-tts-openrouter/` and the implemented code/tests.
7. **Packaging & Runtime Dependencies (`pyproject.toml`):**
   - Explicitly declare `"websockets>=12.0"` in `project.dependencies` (do not rely transitively on `uvicorn[standard]`).

---

## 5. Track 4 — Minimal Frontend Updates & Static Build

Track 4 wires Wave 1 adapters and registry metadata cleanly into the React/TypeScript UI (`frontend/src/` -> `src/panelpress/static/`):

1. **`frontend/src/types/api.ts`:**
   - Extend `AdapterType` with `"comfyui" | "openrouter" | "kokoro_tts"` and `EngineRole` with `"tts"`.
   - Extend `EngineModelEntry` with optional registry fields:
     `min_vram_gb?: number; max_refs?: number; lora_format?: string; prompt_syntax?: string; recommended_genres?: Record<string, number> | string[]; recommendation_score?: number; supports_inpaint?: boolean; supports_kontext?: boolean; supports_multi_ref?: boolean;`
   - Add `ModelRecommendation` and `ModelRecommendResponse` types.
2. **`frontend/src/components/EnginesDrawer.tsx`:**
   - Add `comfyui` (`role: "image"`, placeholder `"http://127.0.0.1:8188"`), `openrouter` (`role: "writer"`, placeholder `"https://openrouter.ai/api/v1"`), and `kokoro_tts` (`role: "tts"`, placeholder `"local://kokoro-82m"`).
   - Update `resolveAdapterSelectionDefaults`:
     - `openrouter` prefills `endpoint = "https://openrouter.ai/api/v1"`, `apiKeyEnv = "OPENROUTER_API_KEY"`; switching away clears `"https://openrouter.ai/api/v1"` and `"OPENROUTER_API_KEY"` cleanly.
     - `kokoro_tts` prefills `endpoint = "local://kokoro-82m"`, `defaultModel = "kokoro-82m"`; switching away clears `"local://kokoro-82m"` and `"kokoro-82m"` cleanly.
     - `comfyui` leaves `endpoint` clean (placeholder `"http://127.0.0.1:8188"`) and clears previous adapter defaults cleanly without breaking `slice4Components.test.tsx`.
   - Render optional `min_vram_gb` badges for models with `min_vram_gb > 0`, alongside `max_refs`, `lora_format`, and `recommended_genres` badges cleanly on model entries.
3. **`frontend/src/utils/slice3.ts`, `CastBibleModal.tsx`, `ProjectModal.tsx` & `frontend/src/api/client.ts`:**
   - `slice3.ts`: `filterImageCheckpoints` preserves `CharacterDesignSheet` priority when unsorted, and respects `recommendation_score` descending when present on entries (no alphabetical sorting).
   - `CastBibleModal.tsx`: extend `isImageModelId` to include `illustrious`, `pony`, `noob`, `ideogram`, `krea`, `ernie`, `hidream`, `minimax`, `gpt-image`, `gemini`.
   - `ProjectModal.tsx`: `pickDefaultImageEngineId` continues preferring `draw_things_grpc`, then non-blueprint (including `comfyui`, `tiiny_ai`, etc.).
   - `client.ts`: update `fetchEngineModels(engineId, opts?: { includeCatalog?: boolean; includeVideo?: boolean; refreshCatalog?: boolean; genre?: string; vramGb?: number })` and add `fetchRecommendedModels(...)`.
4. **Static Asset Rebuild:**
   - Run `npm --prefix frontend run build` so `src/panelpress/static/` matches `frontend/src/`.

---

## 6. Disjoint-File Milestones & Execution Plan

Milestones are structured with **strictly disjoint file ownership** across parallel tracks (`M0` pre-build spec -> `M1` foundational -> `M2`, `M3`, `M4` in parallel -> `M5` frontend & static bundle -> `M6` final parity & full gates).

| Milestone | Scope | Owned Files (Strictly Disjoint) | Depends On |
| :--- | :--- | :--- | :--- |
| **M0: Pre-Build Spec Mirror** | Create and mirror the unabridged Wave 1 architecture & market spec into Git under `docs/specs/wave-1-model-registry-comfyui-tts-openrouter/` (zero local paths, zero secrets/hostnames/mesh IPs) before starting code changes. | • `docs/specs/wave-1-model-registry-comfyui-tts-openrouter/*.md` *(new)* | None (Pre-Build Gate) |
| **M1: Foundation Registry + Schema Contracts** | `ModelCapabilitySpec` schema, YAML registry (`FLUX`, `SDXL/Illustrious/Pony/NoobAI`, `Qwen-Image`, `Z-Image`, `Cloud Multi-Ref`), override merge + cache isolation, genre recommender (mapped to all 7 `GENRE_STYLE_PRESETS`), `AdapterType`/`EngineRole`/`EngineConfig` extensions, `AdapterRenderRequest.explicit_knobs` & `AdapterInpaintRequest.auto_align` (`adapters/base.py`), `EngineRegistry` (`_tts_adapters`, `role == "tts"`, `try/except ImportError` guards for M2/M3/M4), `pyproject.toml` (`websockets>=12.0` + `data/**` + `workflows/**`), refactor `approval_gate.py`, `model_manager.py`, `charsheet_kit.py`, `drawthings_client.py`, `render_service.py` (`_compile_prompts` + knob tracking), `chapter_runner.py`, `api/engines.py` (`/api/models/registry`, `/api/models/recommend`, `genre` query param). | • `pyproject.toml`<br>• `src/panelpress/data/model_registry.yaml` *(new)*<br>• `src/panelpress/model_registry.py` *(new)*<br>• `src/panelpress/models.py`<br>• `src/panelpress/adapters/base.py`<br>• `src/panelpress/adapters/registry.py`<br>• `src/panelpress/approval_gate.py`<br>• `src/panelpress/model_manager.py`<br>• `src/panelpress/charsheet_kit.py`<br>• `src/panelpress/adapters/drawthings_client.py`<br>• `src/panelpress/render_service.py`<br>• `src/panelpress/chapter_runner.py`<br>• `src/panelpress/api/engines.py`<br>• `tests/test_model_registry.py` *(new)* | M0 |
| **M2: ComfyUI Adapter & Portable Workflows** | `ComfyUIAdapter` (`probe`, `list_models`, `unload_models` `/free`, `render_panel`, `inpaint_panel` + `is_masked=False` img2img, `cancel` `<50ms`, WS `stage`/`pct` `render.signpost` + `render.preview`, `/upload/image`, `/view`, `/history`, `/interrupt`, optional node stripping/rewiring), 4 portable API workflow JSON templates, Directive 5 fail-fast mask validation BEFORE Protected Node check, `python -O` safe. | • `src/panelpress/adapters/comfyui.py` *(new)*<br>• `src/panelpress/workflows/comfyui/flux_lora_gguf.json` *(new)*<br>• `src/panelpress/workflows/comfyui/sdxl_illustrious_lora_ipa.json` *(new)*<br>• `src/panelpress/workflows/comfyui/qwen_image_edit_multiref.json` *(new)*<br>• `src/panelpress/workflows/comfyui/inpaint_mask.json` *(new)*<br>• `tests/test_comfyui_adapter.py` *(new)* | M1 (`AdapterType`, `AdapterInpaintRequest.auto_align`, `explicit_knobs`, `EngineRegistry`, `model_registry`) |
| **M3: Kokoro-82M Local CPU/GPU TTS** | Apache-2.0 `KokoroTTSAdapter` (`local://` optional `kokoro_onnx`/`kokoro` + HTTP OpenAI-compat sidecar), deterministic voice casting from `instruct`, 24kHz mono WAV + `apply_voice_style_dsp`, `build_playback_script` + `synthesize_text_cached` cache-key parity, safe fallback chain preserving `tiiny_ai` & `test_audio_playback.py`, `auto_cast_project_voices` writer check update, zero network calls in tests, zero CC-BY-NC F5-TTS. | • `src/panelpress/adapters/kokoro_tts.py` *(new)*<br>• `src/panelpress/audio_service.py`<br>• `src/panelpress/api/audio.py`<br>• `tests/test_kokoro_tts.py` *(new)* | M1 (`AdapterType`, `EngineRole`, `EngineRegistry`) |
| **M4: OpenRouter & OpenAI-Compat Brain + Multimodal VLM Critic** | `OpenRouterAdapter` + enhanced `OpenAICompatAdapter` (`api_key_env or secret_env`, `HTTP-Referer`, `X-Title`, `/models` vision tagging, `tools` OpenAI nested schema, multimodal `images` base64 data URIs preserving existing `image_url`, `json_mode` 400/422 retry, HTTP-200 error envelope handling), VLM routing across `qa_service.py`, `page_critic.py`, `showrunner.py`. | • `src/panelpress/adapters/writer.py`<br>• `src/panelpress/qa_service.py`<br>• `src/panelpress/page_critic.py`<br>• `src/panelpress/showrunner.py`<br>• `tests/test_openrouter_and_vlm.py` *(new)* | M1 (`AdapterType`, `EngineRegistry`) |
| **M5: Frontend UI & Static Assets Rebuild** | TS types (`AdapterType`, `EngineRole`, `EngineModelEntry`, `ModelRecommendation`), `ADAPTER_META` + `resolveAdapterSelectionDefaults` cleanup (`comfyui`, `openrouter`, `kokoro_tts`), recommendation badge/sorting in `EnginesDrawer` & `slice3.ts`, `CastBibleModal.tsx` `isImageModelId` update, API client support, frontend Vitest unit coverage, and compiled `src/panelpress/static/` bundle. | • `frontend/src/types/api.ts`<br>• `frontend/src/api/client.ts`<br>• `frontend/src/utils/slice3.ts`<br>• `frontend/src/components/EnginesDrawer.tsx`<br>• `frontend/src/components/ProjectModal.tsx`<br>• `frontend/src/components/CastBibleModal.tsx`<br>• `frontend/src/components/slice4Components.test.tsx`<br>• `src/panelpress/static/**` *(rebuilt)* | M1 (M2/M3/M4 contracts aligned) |
| **M6: Final Verification, Clean-Room Hygiene & Doc Parity Sync** | Sync any implementation-discovered spec/runbook updates to `docs/specs/wave-1-model-registry-comfyui-tts-openrouter/`, and run all 4 `AGENTS.md` gates + clean-room/license checks. | • `docs/specs/wave-1-model-registry-comfyui-tts-openrouter/*.md` | M1..M5 |

*Note on Disjointness:* `M2`, `M3`, and `M4` touch **zero overlapping files** with each other and can execute concurrently in parallel subagents/worktrees once `M1` completes. `model_registry.py`, `registry.py`, `models.py`, `approval_gate.py`, and `render_service.py` are owned exclusively by `M1` so downstream tracks only import their stable interfaces. Should `M2`/`M3`/`M4` uncover an edge hook needed in `M1`-owned files, route it explicitly as a tiny follow-up integration patch after parallel workers finish.

---

## 7. Verification & Gate Plan

### 7.1 New Milestone Test Coverage Requirements
1. **`tests/test_model_registry.py` (M1):**
   - Validates `model_registry.yaml` schema integrity & coverage of `FLUX` (`1`/`2`/`3`), `SDXL`/`Illustrious`/`Pony`/`NoobAI`, `Qwen-Image`, `Z-Image`, `Cloud Multi-Ref`.
   - Tests user/project override deep-merge (verifying override wins on `min_vram_gb`/`sampler_defaults`, unknown custom checkpoints still work, `studio.yaml` unchanged).
   - Tests genre-ranked `recommend_models(...)` (e.g. `seinen_noir_manga` / `manga_bw` vs `photoreal` / `cyberpunk_neon` vs low-VRAM `8GB` filtering — strictly non-alphabetical).
   - Tests `GET /api/models/registry`, `GET /api/models/recommend`, `GET /api/engines/{id}/models?genre=...`.
2. **`tests/test_comfyui_adapter.py` (M2):**
   - Ephemeral `127.0.0.1` mock ComfyUI HTTP + WebSocket server testing `/system_stats`, `/object_info`, `/upload/image`, `/prompt`, WS `stage`/`pct` `render.signpost` + binary JPEG preview -> `render.preview`, `/history/{id}`, `/view`, `/interrupt`, `/free`, optional node stripping, `is_masked=False` img2img, explicit-knob vs registry default resolution.
   - Validates all 4 bundled workflow JSONs (`flux_lora_gguf.json`, `sdxl_illustrious_lora_ipa.json`, `qwen_image_edit_multiref.json`, `inpaint_mask.json`) parse cleanly and compile valid graphs with no personal hostnames/IPs.
   - **Directive 5 test:** small (`32x32`), unaligned (`100x100` without `auto_align`), missing mask (`is_masked=True, mask_path=None`), and sparse (`<100` active pixels) masks fail with `MaskValidationError` / HTTP `422` **before** `ProtectedNodeGate` or ComfyUI endpoints are touched (assert call count == 0).
   - **Cancellation & Protected Node test:** revocation via `DELETE /api/engines/{id}/approval` or `adapter.cancel()` unblocks in-flight WS render in `< 50ms` and sends `/interrupt`; `python -O` safe (no `assert` validation).
3. **`tests/test_kokoro_tts.py` (M3):**
   - Zero-network offline test verifying `KokoroTTSAdapter` (mocked local `kokoro_onnx`/`kokoro` path AND ephemeral `127.0.0.1` OpenAI-compat Kokoro HTTP sidecar), deterministic voice selection (`af_heart`, `am_adam`, `bf_emma`, `bm_george`), WAV RIFF integrity, `apply_voice_style_dsp` (`whisper`, `shout`, `thought`), `build_playback_script` + `synthesize_text_cached` cache-key parity, fallback chain (`tiiny_ai` error -> `browser_speech` preserved; explicit `kokoro_tts` or no-`tiiny_ai` local runtime -> Kokoro WAV), `auto_cast_project_voices` with `openrouter`, and explicit check that no CC-BY-NC F5-TTS references exist.
4. **`tests/test_openrouter_and_vlm.py` (M4):**
   - Ephemeral `127.0.0.1` mock OpenRouter/OpenAI-compat server verifying `/models` vision tagging, `/chat/completions` headers (`Authorization`, `HTTP-Referer`, `X-Title`), `api_key_env or secret_env` precedence, OpenAI nested tool calling for Showrunner (`{"id", "type": "function", "function": {"name", "arguments"}}`), multimodal base64 `image_url` VLM Critic (`qa_service.audit_panel_image`, `audit_cast_sheet_image`, and `page_critic.audit_composited_page`), `json_mode` 400/422 fallback retry, HTTP-200 `{"error": ...}` envelope handling, and missing `OPENROUTER_API_KEY` actionable offline reporting.
5. **Frontend tests (M5):**
   - Extend `frontend/src/components/slice4Components.test.tsx` to cover `comfyui`, `openrouter`, `kokoro_tts` adapter selection defaults, `recommendation_score` sorting in `filterImageCheckpoints`, and genre/VRAM badges.

### 7.2 Mandatory Repo Verification Gates (`AGENTS.md` §5)
Every milestone before sign-off and final integration MUST pass all 4 gates:
1. `uv run ruff check src tests`
2. `PANELPRESS_E2E_STRICT=1 uv run pytest -v` (zero skips allowed)
3. `uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py tests/test_model_registry.py tests/test_comfyui_adapter.py tests/test_kokoro_tts.py tests/test_openrouter_and_vlm.py`
4. `npm --prefix frontend run typecheck && npm --prefix frontend test && npm --prefix frontend run build`

Plus clean-room hygiene check across modified/new files: verify zero raw `100.x.y.z` Tailscale IPs, zero personal hostnames/paths, zero hardcoded secrets, zero `F5-TTS` / CC-BY-NC assets, and zero `assert`-based runtime validation.
