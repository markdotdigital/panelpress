# 04 — Wave 2 Unified BYO-Cloud Multi-Ref Image Adapters

**Status:** Canonical Pre-Build Engineering Specification for Wave 2  
**Governing Rules:** `AGENTS.md` (Clean-Room OSS Hygiene, Fail-Fast Directive 5, Protected Node Human-Only Boundary, Print & Canvas Invariants, Required Verification Gates)  
**Companion Wave 1 Specs:**
- [00 — Wave 1 Architecture Overview & 80/20 Coverage Matrix](../wave-1-model-registry-comfyui-tts-openrouter/00-overview-and-market-matrix.md)
- [01 — Declarative Model Capability Registry](../wave-1-model-registry-comfyui-tts-openrouter/01-declarative-model-registry.md)
- [02 — ComfyUI Adapter & Portable API Workflows](../wave-1-model-registry-comfyui-tts-openrouter/02-comfyui-adapter-and-workflows.md)
- [03 — Kokoro-82M TTS & OpenRouter VLM Spec](../wave-1-model-registry-comfyui-tts-openrouter/03-kokoro-tts-and-openrouter-vlm.md)

---

## 1. Strategic Overview & Zero-GPU Unlock

Wave 1 established the Declarative Model Capability Registry (`model_registry.yaml` + `model_registry.py`), `ComfyUIAdapter` (`comfyui`), `KokoroTTSAdapter` (`kokoro_tts`), and `OpenRouterAdapter` (`openrouter`). That registry already anticipates Wave 2 under `family: cloud_multiref` (`cloud_flux_kontext`, `cloud_gemini_image`, `cloud_gpt_image`), which rank top-3 for high-coherence cast adherence and zero-VRAM setups.

Wave 2 delivers three first-class, commercial-safe, clean-room BYO-Cloud Multi-Reference Image Adapters backed by a shared cancellable HTTP, mask-validation, and secret-hygiene substrate (`src/panelpress/adapters/cloud_image.py`):

1. **`fal_ai` (`FalAIAdapter`):** Native fal.ai Queue REST API (`https://queue.fal.run/...`: submit -> status poll -> result fetch -> CDN download) supporting FLUX.1 Kontext (`max_refs: 4`) and FLUX.2 Pro/Flex (`max_refs: 10`), multi-reference cast-sheet conditioning, masked fill/inpaint, and unmasked full-image img2img.
2. **`gemini_image` (`GeminiImageAdapter`):** Native Google Gemini Image REST API (`generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` with `responseModalities: ["IMAGE"]`) supporting Gemini 2.5 Flash Image, Gemini 3 Pro Image Preview, and Gemini 3.1 Flash Image Preview with up to **14 simultaneous reference images** inline alongside prompt/cast guidance and editing/inpainting.
3. **Enhanced `openai_image` (`OpenAIImageAdapter`):** Upgrades the existing OpenAI-compatible image adapter onto `cloud_image.py` so native OpenAI `gpt-image-1` / `gpt-image-1.5` (`/v1/images/generations` and `/v1/images/edits` multipart `image[]` + RGBA `mask`) unlocks up to **16 simultaneous reference images**, `< 50ms` revocation cancellation, Directive 5 fail-fast mask validation, and secret redaction while preserving 100% compatibility with custom OpenAI-compatible pods (`runpod` pods / `vllm-omni` / mock `urllib.request.urlopen` tests).

Together, these adapters remove the local GPU barrier entirely for writers, mobile/laptop creators, and hybrid local+cloud studios without compromising PanelPress's Protected Node spend controls or fail-fast tensor invariants.

---

## 2. Capability, Cost & Multi-Ref Matrix

| Adapter (`AdapterType`) | Canonical Registry ID(s) | Provider Model IDs / Aliases | Local VRAM | Max Refs (`max_refs`) | Indicative Cost Tier / Unit | Default Endpoint | Secret Env Precedence | Auth Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`fal_ai`** | `cloud_flux_kontext`<br>`cloud_flux_2` | `fal-ai/flux-pro/kontext`, `fal-ai/flux-pro/kontext/max`, `fal-ai/flux-pro/kontext/multi`, `fal-ai/flux-2-pro`, `fal-ai/flux-2-flex`, `fal-ai/flux-pro/v1.1` | `0.0 GB` | **4** (`kontext`)<br>**10** (`flux-2*`)<br>**1** (`flux-pro/v1.1`) | `medium`<br>~$0.04–$0.05 / image | `https://queue.fal.run` | `api_key_env` > `secret_env` > `FAL_KEY` | `Authorization: Key <secret>` |
| **`gemini_image`** | `cloud_gemini_image` | `gemini-2.5-flash-image`, `gemini-2.5-flash-image-preview`, `gemini-3-pro-image-preview`, `gemini-3.1-flash-image-preview`, `nano-banana*` | `0.0 GB` | **14** | `low`<br>~$0.039 / image | `https://generativelanguage.googleapis.com/v1beta` | `api_key_env` > `secret_env` > `GEMINI_API_KEY` > `GOOGLE_API_KEY` | `x-goog-api-key: <secret>` header *(never `?key=` URL query)* |
| **`openai_image`** | `cloud_gpt_image` *(+ compat `cloud_flux_kontext`)* | `gpt-image-1`, `gpt-image-1-mini`, `gpt-image-1.5`, `gpt-image-1.5-mini`, `dall-e-3` *(+ custom compat pods)* | `0.0 GB` | **16** (`gpt-image-*`)<br>**4** (compat default) | `high`<br>~$0.08 / image | `https://api.openai.com/v1` | `api_key_env` > `secret_env` > `OPENAI_API_KEY` *(optional `None` on unauth compat pods)* | `Authorization: Bearer <secret>` |

### Multi-Reference Truncation & Priority Rule
When a scene or cast-sheet request supplies more reference paths than the target model/adapter supports:
1. `RenderService.resolve_slot_reference_images` orders references by editorial priority: **hero/anchor cast portrait & turnarounds -> secondary cast references -> bound location plate -> style/prop moodboard refs**.
2. `prepare_reference_images(reference_images, max_refs, *, model, adapter)` deduplicates resolved paths while preserving priority order, filters out missing files, and deterministically slices `[:effective_max_refs]` without raising an error when `len(refs) > max_refs`.
3. For `inpaint_panel`, `init_image` (and `mask` when `is_masked=True`) consume reference slots first; remaining ref budget up to `max_refs` is allocated to extra `reference_images` in priority order.

---

## 3. Non-Negotiable Engineering Invariants (`AGENTS.md`)

1. **Clean-Room Open-Source Hygiene (`AGENTS.md` §1):**
   - Zero personal machine hostnames, zero private mesh IPs (`100.x.y.z`), zero real API tokens, and zero user-local filesystem paths in code, `studio.yaml`, tests, or committed specs.
   - Runtime container (`Dockerfile`) stays free of Node.js; `frontend/` compiles strictly to static assets under `src/panelpress/static/`.
2. **Fail-Fast Tensor & Mask Invariants — Directive 5 (`AGENTS.md` §2):**
   - Both `render_service.prepare_inpaint_mask_image` and every cloud adapter's `inpaint_panel()` validate `req` **before** checking `ProtectedNodeGate` approvals, acquiring render slots, or opening outbound HTTP connections:
     - When `req.is_masked is True`:
       - `req.mask_path` MUST be non-`None` and readable as an image (else raise `MaskValidationError`).
       - Dimensions MUST satisfy `width >= 64` and `height >= 64`.
       - Dimensions MUST satisfy `width % 64 == 0 and height % 64 == 0` unless `req.auto_align is True` (in which case it resizes to the init image's 64px-aligned `(target_width, target_height)` via `BILINEAR` after verifying `>= 64x64`).
       - Active edit pixels (`luma > 127` evaluated via `extract_mask_luma`) MUST be `>= 100`.
     - When `req.is_masked is False` (unmasked full-image img2img, e.g., `region="full"`): `req.mask_path` may be `None`; mask validation is skipped cleanly and adapters execute unmasked editing from `req.init_image_path`.
   - Validation MUST use explicit exceptions (`MaskValidationError(ValueError)`), **never** `assert`, so enforcement holds under `python -O`.
   - `MaskValidationError(ValueError)` and `RenderCancelledError(RuntimeError)` are defined in `src/panelpress/adapters/cloud_image.py` and re-exported/aliased in `src/panelpress/render_service.py` (`is` identity preserved) so API routes map `MaskValidationError -> HTTP 422` and `RenderCancelledError -> HTTP 409`.
3. **Protected Node Human-Only Security Boundary (`AGENTS.md` §3):**
   - `POST/DELETE /api/engines/{engine_id}/approval` stays strictly human-only (HTTP `403` for `from_tool=True`, `human_confirmed=False`, agent `source` tokens, or `X-Agent-Caller` / `X-Tool-Caller` headers).
   - `ProtectedNodeGate.evaluate_node_eligibility` (`src/panelpress/approval_gate.py`) treats all four cloud image adapters (`{"runpod_serverless", "openai_image", "fal_ai", "gemini_image"}`) uniformly for `is_cloud_lease_only` when `policy.headroom_url` is unset.
   - `DELETE /api/engines/{id}/approval` triggers `ProtectedNodeGate.revoke_approval(..., registry=registry)`, which dynamically invokes `adapter.cancel(engine_id)` across all registered image adapters (`"fal_ai"`, `"gemini_image"`, `"openai_image"`, `"runpod_serverless"`, `"comfyui"`, `"draw_things_grpc"`, `"tiiny_ai"`, `"blueprint"`).
   - In-flight cloud HTTP requests and queue polling MUST abort in **`< 50ms`** upon either `adapter.cancel(engine_id)` or `req.cancel_event.set()`.
4. **Zero Secret Leakage & Non-Billable Probes:**
   - Raw API keys (`FAL_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, or custom `api_key_env`/`secret_env`) MUST NEVER appear in `/api/engines`, `/api/health`, `/api/engines/{id}/probe`, `/api/engines/{id}/models`, server logs, or raised exceptions.
   - All exception strings and URLs emitted by `cloud_image.py` and the three cloud adapters pass through `redact_secret(message, *secrets)` (scrubbing literal secret values, `?key=...` / `&key=...`, `Authorization: Bearer ...`, `Authorization: Key ...`, and `x-goog-api-key: ...`).
   - `probe(engine)` MUST NEVER call billable image-generation endpoints (`POST :generateContent`, `/images/generations`, `/images/edits`, or `queue.fal.run` job submission). Missing keys return `status="offline"`, `online=False`, `shared_secret_missing=True`, `secret_configured=False` immediately with zero billable network calls.
5. **Print & Canvas Geometry Invariants (`AGENTS.md` §4):**
   - All decoded cloud images persist via `save_cloud_image_bytes` using aspect-ratio-preserving `ImageOps.fit(..., method=Image.Resampling.LANCZOS, centering=req.crop_center)` (default `(0.5, 0.35)`), keeping downstream `1280x1816` Koma-Wari pages, `512x512` native crops, and `300.0` DPI PDF exports intact.

---

## 4. Shared Cloud Substrate (`src/panelpress/adapters/cloud_image.py`)

### 4.1 Exceptions & Secret Resolution
- `MaskValidationError(ValueError)` and `RenderCancelledError(RuntimeError)` (default message includes `"cancelled"`).
- `resolve_secret_env(engine: EngineConfig, default_envs: Sequence[str]) -> tuple[str | None, str | None, bool]`:
  - Checks `engine.api_key_env`, then `engine.secret_env`, then each candidate in `default_envs`.
  - Returns `(env_name_used, secret_value_or_none, is_configured)`.
- `resolve_engine_secret_status(engine: EngineConfig) -> tuple[str | None, bool | None]`:
  - Public non-secret metadata helper shared by `EngineRegistry.cached_probe()`, `api/engines.py`, and `api/health.py` even **before** `POST /api/engines/{id}/probe` runs:
    - `fal_ai`: defaults `["FAL_KEY"]`
    - `gemini_image`: defaults `["GEMINI_API_KEY", "GOOGLE_API_KEY"]` (reports active populated env name, or `"GEMINI_API_KEY"` when neither is set)
    - `openai_image`: defaults `["OPENAI_API_KEY"]` when endpoint targets `api.openai.com` or defaults to native OpenAI; returns `(None, None)` for unauthenticated custom OpenAI-compatible pods when no `api_key_env`/`secret_env` is configured
    - `runpod_serverless`: defaults `["RUNPOD_API_KEY"]`
    - `openrouter`: defaults `["OPENROUTER_API_KEY"]`
    - Unkeyed local adapters: returns `(None, None)` unless `api_key_env`/`secret_env` is explicitly set.
- `redact_secret(text: str, *secrets: str | None) -> str`: strips raw secrets and credential patterns deterministically.

### 4.2 Directive 5 Mask Validator (`validate_and_load_inpaint_mask`)
- Signature: `validate_and_load_inpaint_mask(mask_path, init_image_path, *, is_masked: bool = True, auto_align: bool = False) -> ValidatedMask | None`.
- When `is_masked=False`: returns `None` immediately.
- When `is_masked=True`:
  1. Verifies `mask_path` is non-`None` and readable as an image.
  2. Opens `init_image_path` to compute 64px-aligned target dimensions (`max(64, (w // 64) * 64)`).
  3. Rejects `mask.width < 64 or mask.height < 64` with `MaskValidationError`.
  4. Rejects unaligned `(mask.width % 64 != 0 or mask.height % 64 != 0)` with `MaskValidationError` when `auto_align=False`.
  5. When `auto_align=True`, resizes mask to `(target_width, target_height)` via `Image.Resampling.BILINEAR`.
  6. Evaluates `extract_mask_luma(img)` (`src/panelpress/adapters/base.py`); rejects `active_pixels < 100` (`luma > 127`) with `MaskValidationError`.
  7. Returns `ValidatedMask` containing both white-on-black RGB PNG bytes (for `fal_ai` / `gemini_image`) and OpenAI RGBA PNG bytes (alpha `0` where `luma > 127`, alpha `255` where preserved).

### 4.3 Reference & Provider Model Resolution
- `prepare_reference_images(reference_images, max_refs, *, model="", adapter="") -> list[Path]`: resolves effective `max_refs` via `ModelRegistry` when `max_refs <= 0`, deduplicates existing files preserving priority order, and truncates to `[:effective_max_refs]`.
- `resolve_provider_model_id(raw_model, *, adapter, default_model) -> str`: maps internal capability IDs (`"cloud_flux_kontext"`, `"cloud_flux_2"`, `"cloud_gemini_image"`, `"cloud_gpt_image"`) and friendly aliases to concrete upstream API model strings for the active adapter (`fal_ai`, `gemini_image`, `openai_image`).

### 4.4 Cancellable HTTP Client & `< 50ms` Abort (`CloudJobTracker`)
- Optional `transport: CloudHttpTransport | None = None` constructor injection enables deterministic mocked HTTP tests without network traffic.
- When `transport is None`, `cancellable_request` resolves `urllib.request.urlopen` dynamically at call time inside the worker thread (never cached at module import), keeping `monkeypatch.setattr("urllib.request.urlopen", ...)` tests working seamlessly.
- `CloudJobTracker` tracks active jobs under `threading.Lock` with `cancel_event`, `external_cancel_event` (`req.cancel_event`), `threading.Condition`, and response/socket `closers`.
- `cancellable_request` checks `is_cancelled()` pre-flight, executes the HTTP call in a daemon worker thread, and waits on `job.cond` in `<= 5ms` slices checking `external_cancel_event`.
- `cancel(engine_id, job_id=None)` sets `cancel_event`, notifies `cond`, and closes active response/socket handles outside the lock so waiting threads raise `RenderCancelledError` in **`< 10ms`** (well inside the `< 50ms` SLA).
- `cancellable_sleep(job, seconds)` wakes in `<= 5ms` on either internal or external cancellation.
- `download_image_bytes(job, url, ...)` strips `Authorization`, `x-goog-api-key`, and `x-api-key` headers whenever the CDN host differs from the engine base origin host.

### 4.5 Aspect-Ratio-Preserving Image Persistence (`save_cloud_image_bytes`)
- Decodes non-empty bytes with Pillow, converts to `"RGB"`, applies `ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=crop_center)` whenever dimensions differ, and writes atomically via temp file + `os.replace`.

---

## 5. Adapter Specifications

### 5.1 `FalAIAdapter` (`src/panelpress/adapters/fal_ai.py`)
- **`adapter_type = "fal_ai"`**, default endpoint `https://queue.fal.run`, header `Authorization: Key {api_key}`.
- **Known Catalog Models:** `fal-ai/flux-pro/kontext`, `fal-ai/flux-pro/kontext/max`, `fal-ai/flux-pro/kontext/multi`, `fal-ai/flux-2-pro`, `fal-ai/flux-2-flex`, `fal-ai/flux-pro/v1.1` (+ `engine.default_model`).
- **Non-Billable `probe(engine)`:**
  - Missing `FAL_KEY` (or custom env) returns `offline`, `shared_secret_missing=True`, `secret_configured=False` with zero HTTP requests.
  - When key is configured on default `https://queue.fal.run` (without custom test transport): returns `online` immediately with the known catalog and `details={"probe_mode": "non_billable_key_check"}` without sending billable queue POSTs.
  - On custom/mock endpoints or injected test transport: issues read-only `GET {endpoint}` (`Authorization: Key ...`), treating `2xx` (or `404` on queue-only stubs) as `online`, and `401`/`403`/`5xx`/network errors as `offline` with redacted error details.
- **Queue Lifecycle (`render_panel` & `inpaint_panel`):**
  1. `inpaint_panel` validates mask FIRST via `validate_and_load_inpaint_mask(...)` before secret/approval/HTTP calls.
  2. Resolves concrete model ID via `resolve_provider_model_id` (`fal-ai/flux-pro/v1/fill` for masked inpaint unless model already specifies `/fill`, `/inpainting`, or `/edit`).
  3. Truncates references via `prepare_reference_images` (`max_refs`: `10` for `flux-2*`, `4` for `kontext*`, `1` for `flux-pro/v1.1`).
  4. Submits `POST {endpoint}/{model}` with JSON payload (`prompt`, `image_size: {"width", "height"}` snapped to multiples of 8 within `[512, 1536]`, optional `seed`, `image_url` / `image_urls` data URIs, `mask_url` data URI + `strength` for edits).
  5. Polls `GET {status_url}` via `cancellable_sleep` (`poll_interval=0.5s` default, configurable in init for tests) emitting `render.signpost` progress updates until `COMPLETED` (or raises redacted `RuntimeError` on `FAILED`/`ERROR`, or `RenderCancelledError` in `< 50ms` on cancel).
  6. Fetches `GET {response_url}`, extracts output URL (`images[0].url` / `image.url` / `output.images[0].url` or data URI), downloads via `download_image_bytes` **without forwarding `Authorization: Key ...` to external CDNs**, and saves via `save_cloud_image_bytes`.

### 5.2 `GeminiImageAdapter` (`src/panelpress/adapters/gemini_image.py`)
- **`adapter_type = "gemini_image"`**, default endpoint `https://generativelanguage.googleapis.com/v1beta`, header `x-goog-api-key: {api_key}` (never `?key=` URL query).
- **Known Catalog Models:** `gemini-2.5-flash-image`, `gemini-3-pro-image-preview`, `gemini-3.1-flash-image-preview` (+ `engine.default_model`).
- **Non-Billable `probe(engine)`:**
  - Missing `GEMINI_API_KEY` and `GOOGLE_API_KEY` returns `offline` immediately (`shared_secret_missing=True`, `secret_configured=False`, zero HTTP calls).
  - When key is configured: issues read-only `GET {endpoint}/models` (NEVER `:generateContent`), strips `"models/"` prefixes, filters image-capable Gemini/Nano-Banana models (falling back to known catalog if list is unfiltered), and returns `online`.
- **Multi-Ref & Edit Lifecycle (`render_panel` & `inpaint_panel`):**
  1. `inpaint_panel` validates mask FIRST via `validate_and_load_inpaint_mask(...)`.
  2. Resolves model (`"cloud_gemini_image"` -> `"gemini-2.5-flash-image"`) and enforces **`max_refs <= 14`** (reserving slots for `init_image` + optional `mask` during edits).
  3. Maps `(req.width, req.height)` to nearest Gemini `imageConfig.aspectRatio` (`"1:1"`, `"2:3"`, `"3:2"`, `"3:4"`, `"4:3"`, `"4:5"`, `"5:4"`, `"9:16"`, `"16:9"`, `"21:9"`).
  4. Sends `POST {endpoint}/models/{model}:generateContent`:
     ```json
     {
       "contents": [
         {
           "parts": [
             {"text": "<compiled_prompt>"},
             {"inlineData": {"mimeType": "image/png", "data": "<b64>"}}
           ]
         }
       ],
       "generationConfig": {
         "responseModalities": ["IMAGE"],
         "imageConfig": {"aspectRatio": "<ratio>"}
       }
     }
     ```
  5. Extracts returned image bytes from `candidates[0].content.parts` (`inlineData` or `inline_data`), handles `promptFeedback.blockReason` / safety `finishReason` cleanly with secret redaction, and persists via `save_cloud_image_bytes`.

### 5.3 Enhanced `OpenAIImageAdapter` (`src/panelpress/adapters/openai_image.py`)
- **`adapter_type = "openai_image"`**, default endpoint `https://api.openai.com/v1` (auto-filled when omitted in `EngineConfig`).
- **Backward-Compatible Pod Support + Native OpenAI Readiness:**
  - Native OpenAI (`api.openai.com` or `gpt-image-*`/`dall-e-*`) requires `OPENAI_API_KEY` (or custom env) and fails fast offline in `probe()` when missing without calling `/v1/models`.
  - Custom OpenAI-compatible pod URLs with no `api_key_env`/`secret_env` preserve unauthenticated `/models` probing and JSON `images: [data_uri, ...]` generation.
- **Upgrades onto `cloud_image.py`:**
  - Integrates `CloudJobTracker` + `cancellable_request` (`< 50ms` revocation cancel) with dynamic `urllib.request.urlopen` resolution.
  - Runs `validate_and_load_inpaint_mask` at the top of `inpaint_panel()` before auth/HTTP calls; supplies OpenAI RGBA transparent-edit `mask.png` when `is_masked=True` and omits `mask` when `is_masked=False`.
  - Unlocks **`max_refs=16`** for `gpt-image-1` / `gpt-image-1.5` (`cloud_gpt_image`) via `ModelRegistry` (`4` default for compat endpoints), using multipart `"image"` for single-image requests and `"image[]"` for multi-image `/v1/images/edits` requests.

---

## 6. Registry, Engine, Pipeline, Config & API Integration

1. **`src/panelpress/models.py`:**
   - Extend `AdapterType` with `"fal_ai"` and `"gemini_image"`.
   - Enforce `role == "image"` for `fal_ai` and `gemini_image`.
   - Auto-fill default endpoints when blank: `fal_ai -> "https://queue.fal.run"`, `gemini_image -> "https://generativelanguage.googleapis.com/v1beta"`, `openai_image -> "https://api.openai.com/v1"`. Validate `http://` / `https://` scheme for `fal_ai` and `gemini_image`.
2. **`src/panelpress/adapters/base.py` & `registry.py`:**
   - Add optional `secret_env: str | None = None` and `secret_configured: bool | None = None` to `EngineProbeResult`.
   - Register `"fal_ai": FalAIAdapter()` and `"gemini_image": GeminiImageAdapter()` in `EngineRegistry`.
   - Populate `secret_env`, `secret_configured`, and `shared_secret_missing` in `cached_probe()` and `compute_dot_status()` even prior to first `probe()`.
3. **`src/panelpress/model_registry.py` & `src/panelpress/data/model_registry.yaml`:**
   - Add optional `cost_tier`, `cost_per_image_usd`, and `provider_model_id` fields to `ModelCapabilitySpec`.
   - Update `cloud_flux_kontext` (`max_refs: 4`, `runtime_compatibility: ["fal_ai", "runpod_serverless", "openai_image", "openrouter"]`), add `cloud_flux_2` (`max_refs: 10`, `runtime_compatibility: ["fal_ai", "runpod_serverless", "openai_image"]`), update `cloud_gemini_image` (`max_refs: 14`, `runtime_compatibility: ["gemini_image", "openrouter", "openai_image"]`), and update `cloud_gpt_image` (`max_refs: 16`, `runtime_compatibility: ["openai_image"]`).
4. **`src/panelpress/approval_gate.py` & `src/panelpress/charsheet_kit.py`:**
   - Include `"fal_ai"` and `"gemini_image"` in `ProtectedNodeGate.evaluate_node_eligibility` (`is_cloud_lease_only`), `revoke_approval`, and `charsheet_kit.classify_charsheet_model` (`family="cloud_image"`, `supports_reference=True`).
5. **`src/panelpress/render_service.py`, `chapter_runner.py`, `model_manager.py`:**
   - Re-export `MaskValidationError` and `RenderCancelledError` from `cloud_image.py`.
   - Dynamic `max_refs` resolution in `_execute_candidate_render` -> `resolve_slot_reference_images(..., max_refs=cap)` so `gemini_image` receives up to 14 refs, `openai_image` (`gpt-image-*`) up to 16 refs, and `fal_ai` (`flux-2*`) up to 10 refs without breaking `<= 10`-ref local defaults or location plate inclusion (`loc_threshold = 3 if cap <= 10 else max(3, cap - 1)`).
   - Include `("openai_image", "runpod_serverless", "fal_ai", "gemini_image")` in `build_cast_sheet_spec`.
   - Support 4-segment `fal-ai/...` model IDs (`len(parts) <= 4`) in `model_manager.validate_model_filename` and synthesize catalog entries in `list_engine_models` when a cloud image engine has not yet probed live models.
6. **`src/panelpress/api/engines.py` & `src/panelpress/api/health.py`:**
   - Enrich `GET /api/engines` and `GET /api/health` engine records with `secret_env`, `secret_configured`, `max_refs`, and `requires_human_approval` (never raw key values).
7. **`studio.yaml`:**
   - Add clean-room commented-out example configurations for `fal_ai` (`FAL_KEY`) and `gemini_image` (`GEMINI_API_KEY`) matching `runpod-serverless` style, with zero real secrets or personal hostnames.

---

## 7. Frontend UI & Static Bundle (`frontend/src/` -> `src/panelpress/static/`)

1. **`frontend/src/types/api.ts`:**
   - Extend `AdapterType` with `"fal_ai" | "gemini_image"`.
   - Add optional `secret_env?: string | null`, `secret_configured?: boolean | null`, `max_refs?: number | null`, `requires_human_approval?: boolean` to `EngineEntry`, `EngineProbeResult`, and `HealthEngineSummary`.
2. **`frontend/src/components/EnginesDrawer.tsx`:**
   - Add `fal_ai` (`"fal.ai Queue (Cloud Multi-Ref)"`) and `gemini_image` (`"Google Gemini Image (Cloud Multi-Ref)"`) to `ADAPTER_META`.
   - Update `resolveAdapterSelectionDefaults` for clean prefill and switch-away clearing across `fal_ai`, `gemini_image`, and `openai_image`.
   - Auto-configure Cloud Spend Lease defaults in `handleAdapterChange` for `fal_ai`, `gemini_image`, `openai_image`, and `runpod_serverless`.
   - Render `"Cloud Multi-Ref (0 GB local VRAM)"` badge, `max_refs` capability badge, and non-secret API Key Readiness badge (`"{secret_env} configured"` vs `"Missing {secret_env}"`).
3. **`frontend/src/components/ProjectModal.tsx`, `CastBibleModal.tsx`, `frontend/src/utils/slice3.ts`:**
   - Ensure `fal-ai/*`, `gemini-*-image*`, `nano-banana*`, and `gpt-image-*` always classify as image models (never filtered out as text LLMs) and `fal_ai`/`gemini_image` appear in default image engine selection.
4. **Tests & Rebuild:**
   - Cover all new adapter defaults and badges in `frontend/src/components/slice4Components.test.tsx`.
   - Rebuild `src/panelpress/static/` via `npm --prefix frontend run build` (keeping `Dockerfile` free of Node.js).

---

## 8. Disjoint Execution Plan & Verification Matrix

| Track / Milestone | Scope | Exclusively Owned Paths | Depends On |
| :--- | :--- | :--- | :--- |
| **M0 — Spec & Docs** | Clean-room Wave 2 architecture spec & cross-linked research docs | `docs/specs/wave-2-cloud-multiref-image-adapters/**` | None |
| **M1 — Backend Adapters, Registry & Pipeline** | `cloud_image.py`, `fal_ai.py`, `gemini_image.py`, upgraded `openai_image.py`, `models.py`, `registry.py`, `model_registry.*`, `approval_gate.py`, `charsheet_kit.py`, `render_service.py`, `chapter_runner.py`, `model_manager.py`, `api/engines.py`, `api/health.py`, `studio.yaml` | Backend source files + `studio.yaml` | M0 |
| **M2 — Frontend UI & Static Bundle** | TS types, `EnginesDrawer.tsx`, `ProjectModal.tsx`, `CastBibleModal.tsx`, `slice3.ts`, Vitest coverage, rebuilt `src/panelpress/static/` | `frontend/src/**`, `src/panelpress/static/**` | M0 (frozen API contract) |
| **Tests — Acceptance & Unit** | Mocked-transport unit & integration coverage (`fal_ai`, `gemini_image`, `openai_image`, registry, pipeline, `/api/engines`, `/api/health`) | `tests/test_cloud_image_adapters.py`, `tests/test_wave2_acceptance.py` | M1 |
| **Tests — Adversarial** | Directive 5 under `-O`, `< 50ms` revocation cancel, agent `403`, zero secret leakage, `> max_refs` cap, CDN no-auth-leak, non-billable probe | `tests/test_wave2_adversarial.py` | M1 |

### Required Verification Gates (`AGENTS.md` §5)
1. `uv run ruff check src tests`
2. `PANELPRESS_E2E_STRICT=1 uv run pytest -v` *(zero skips)*
3. `uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py tests/test_model_registry.py tests/test_comfyui_adapter.py tests/test_kokoro_tts.py tests/test_openrouter_and_vlm.py tests/test_cloud_image_adapters.py tests/test_wave2_acceptance.py tests/test_wave2_adversarial.py`
4. `npm --prefix frontend run typecheck && npm --prefix frontend test && npm --prefix frontend run build`
5. Clean-room hygiene audit: zero raw `100.x.y.z` IPs, personal hostnames, local user paths, or real API keys in committed files.
