# 02 — ComfyUI Adapter & Portable API Workflows

**Navigation:** [00 — Overview & Market Matrix](00-overview-and-market-matrix.md) | [01 — Declarative Model Registry](01-declarative-model-registry.md) | [03 — Kokoro-82M TTS & OpenRouter VLM](03-kokoro-tts-and-openrouter-vlm.md)  
**Milestone Ownership:** `M2: ComfyUI Adapter & Portable Workflows`  
**Depends On:** M1 (`AdapterType`, `AdapterInpaintRequest.auto_align`, `explicit_knobs`, `EngineRegistry`, `model_registry`)

---

## 1. Track 2 Overview

ComfyUI is the #1 local image generation runtime across Windows and Linux PC GPUs (8–24 GB VRAM) and unlocks the Civitai LoRA ecosystem (`FLUX` + LoRA/GGUF, `SDXL/Illustrious/Pony/NoobAI` + LoRA + IP-Adapter, `Qwen-Image`, and `Inpaint`).

**Deliverables:**
- `src/panelpress/adapters/comfyui.py`
- `src/panelpress/workflows/comfyui/flux_lora_gguf.json`
- `src/panelpress/workflows/comfyui/sdxl_illustrious_lora_ipa.json`
- `src/panelpress/workflows/comfyui/qwen_image_edit_multiref.json`
- `src/panelpress/workflows/comfyui/inpaint_mask.json`
- `tests/test_comfyui_adapter.py`

---

## 2. `EngineConfig` & `AdapterType` Contract (`src/panelpress/models.py`)

- Extend `AdapterType`: add `"comfyui"`.
- `_validate_adapter_constraints`: add `"comfyui"` to the `role == "image"` set; require non-empty `endpoint` (e.g. `http://127.0.0.1:8188`).
- Optional `engine.extra` knobs for ComfyUI:
  - `workflows`: `dict[str, str | dict[str, Any]]` (optional per-family or `"default"` / `"inpaint"` custom workflow JSON path or inline dict override)
  - `output_subfolder`: optional
  - `poll_interval_sec`: optional fallback poll interval if WS preview frame drops
  - `unload_models_after_cancel`: `bool = False` (optional `POST /free` on cancel/unload)

---

## 3. Native ComfyUI REST + WebSocket API Client (`ComfyUIAdapter`)

Implements `ImageEngineAdapter` (`adapter_type = "comfyui"`):

### 3.1 `probe(engine) -> EngineProbeResult`
- Normalize `http://` / `https://` endpoint (preserving any reverse-proxy subpath, stripping trailing `/`). Optional Bearer token from `os.getenv(engine.api_key_env or engine.secret_env)` if configured.
- `GET {base}/system_stats` (timeout `3.0s`): extracts `system.comfyui_version`, `devices[0].name`, `devices[0].vram_total`, `devices[0].vram_free` (`bytes -> GB`).
- `GET {base}/object_info` (optional/lightweight or cached 30s): inspects available node classes:
  - Checkpoints from `CheckpointLoaderSimple.input.required.ckpt_name[0]`
  - UNET/Diffusion models from `UNETLoader.input.required.unet_name[0]` and `UnetLoaderGGUF.input.required.unet_name[0]` (if GGUF extension installed)
  - LoRAs from `LoraLoader.input.required.lora_name[0]` (or `LoraLoaderModelOnly`)
  - Feature flags detected in `object_info`: `has_gguf` (`"UnetLoaderGGUF" in info`), `has_ipadapter` (`"IPAdapterUnifiedLoader" in info` or `"IPAdapterAdvanced" in info`), `has_reference_latent` (`"ReferenceLatent" in info`), `has_qwen_edit` (`"TextEncodeQwenImageEdit" in info` or `"TextEncodeQwenImageEditPlus" in info`), `has_flux_guidance` (`"FluxGuidance" in info`).
- `GET {base}/queue`: gets `queue_running` / `queue_pending` depth.
- Populate `probe.inventory` (`models`, `loras`, `flags`) cleanly and run `ProtectedNodeGate.evaluate_node_eligibility(...)` if `engine.guard_policy` is present so Protected Node dot states (`online`, `degraded`, `approval_needed`, `offline`, `wedged`) match DrawThings behavior identically.

### 3.2 `list_models(engine)` & `unload_models(engine)`
- `list_models(engine) -> dict[str, list[dict[str, Any]]]` queries `{base}/object_info` (or gracefully returns empty lists if offline) and returns `checkpoints` (`ckpt_name` + `unet_name`) and `loras` (`lora_name`) so `model_manager.list_engine_models` (calling via `registry.get_image_adapter("comfyui")` without hard import) annotates every ComfyUI model using the Declarative Model Capability Registry.
- `unload_models(engine)` calls `POST {base}/free` (`{"unload_models": True, "free_memory": True}`) cleanly so `model_manager.unload_engine_model` can free ComfyUI VRAM on demand.

### 3.3 Bundled Portable API Workflow Templates & Graceful Node Rewiring
All templates in `src/panelpress/workflows/comfyui/` MUST be pure ComfyUI API-prompt JSON (node-ID keyed dicts with `class_type` + `inputs`), zero personal paths, zero hardcoded hostnames/credentials, using standard ComfyUI core nodes (plus gracefully handled optional nodes):

- **Optional node stripping/rewiring:** When `/object_info` lacks optional custom nodes (`UnetLoaderGGUF`, `IPAdapterUnifiedLoader`, `IPAdapterAdvanced`, `ReferenceLatent`, `TextEncodeQwenImageEdit`), `build_comfyui_workflow` MUST cleanly bypass/rewire them to standard ComfyUI core nodes (`CheckpointLoaderSimple`, `CLIPTextEncode`, `EmptyLatentImage`/`EmptySD3LatentImage`) rather than submitting unknown `class_type`s to `/prompt`.
- **`flux_lora_gguf.json`:**
  - Supports checkpoint/diffusion UNET (`CheckpointLoaderSimple` or `UNETLoader` / `UnetLoaderGGUF` + `DualCLIPLoader` + `VAELoader`) -> optional `LoraLoaderModelOnly` chain -> `CLIPTextEncode` (positive) + `FluxGuidance` -> `EmptySD3LatentImage` (width, height) -> `KSampler` -> `VAEDecode` -> `SaveImage`.
  - Uses standard `CheckpointLoaderSimple` as portable baseline when `ckpt_name` ends with `.safetensors`/`.ckpt`, and dynamically rewires to `UNETLoader` / `UnetLoaderGGUF` + `DualCLIPLoader` + `VAELoader` when the selected model is a GGUF/diffusion-only weight (or detected in `UNETLoader` / `UnetLoaderGGUF` lists from `/object_info`).
- **`sdxl_illustrious_lora_ipa.json`:**
  - `CheckpointLoaderSimple` -> `CLIPSetLastLayer` (`stop_at_clip_layer = -clip_skip`) -> optional `LoraLoader` chain -> `CLIPTextEncode` (pos/neg) -> optional `LoadImage` + `IPAdapterUnifiedLoader` + `IPAdapterAdvanced` (when `reference_images` non-empty and IP-Adapter nodes exist) -> `EmptyLatentImage` -> `KSampler` -> `VAEDecode` -> `SaveImage`.
- **`qwen_image_edit_multiref.json`:**
  - `CheckpointLoaderSimple` / `UNETLoader` -> optional `LoadImage` ref inputs (1..3) -> `ReferenceLatent` / `TextEncodeQwenImageEdit` (when available in `/object_info`, otherwise clean `LoadImage` + `CLIPTextEncode` prompt conditioning) -> `EmptySD3LatentImage` -> `KSampler` -> `VAEDecode` -> `SaveImage`.
- **`inpaint_mask.json`:**
  - `CheckpointLoaderSimple` -> `LoadImage` (source base image uploaded via `/upload/image`) + `LoadImage` (grayscale RGB mask PNG uploaded via `/upload/image`) -> `ImageToMask(channel="red")` -> `VAEEncodeForInpaint(grow_mask_by=6)` -> `KSampler` (`denoise = req.strength` clamped `0.15..1.0`) -> `VAEDecode` -> `SaveImage`. (Standardizes mask polarity deterministically: `mask > 127` in PanelPress maps directly to `1.0` active inpaint mask.)
  - For `req.is_masked=False` (full-image img2img), rewire cleanly to `VAEEncode` + `KSampler(denoise=req.strength)` without mask nodes.

### 3.4 Execution, Explicit-Knob Resolution, Upload & WebSocket Progress Streaming
- Generate `client_id = uuid.uuid4().hex`.
- Upload any local `reference_images` (or inpaint `image_path` + `mask_path`) via `POST {base}/upload/image` (`multipart/form-data` with `image`, `overwrite="true"`, `type="input"`). Use returned `{"name": ..., "subfolder": ..., "type": "input"}`.
- **Knob precedence (no SDXL default shadowing):** Track `explicit_knobs: set[str]` on `AdapterRenderRequest` & `AdapterInpaintRequest` (`RenderService` records only knobs explicitly supplied by caller/slot/project before filling `RenderService` fallback values). `ComfyUIAdapter` uses `resolve_model_capability(chosen_model, adapter="comfyui").sampler_defaults` (`steps`, `cfg_scale`, `comfy_sampler`, `comfy_scheduler`, `clip_skip`, `guidance_embed`, `shift`, `negative_prompt_supported`) for any knob **not** in `req.explicit_knobs` (unless `req.force_raw_knobs=True`), while applying `req.steps`, `req.cfg_scale`, `req.sampler`, `req.clip_skip`, `req.seed`, `req.width`, `req.height`, `req.prompt`, `req.negative_prompt`, `req.loras` for explicit overrides.
- Derive WS URL safely (`http://` -> `ws://`, `https://` -> `wss://`, preserving reverse-proxy path prefixes, forwarding Bearer auth header on handshake) and connect `websockets.sync.client.connect` **before** `POST {base}/prompt`.
- Register an active job state `{job_id, prompt_id: None, cancel_event: threading.Event(), ws: websocket}` under `self._jobs_lock` **before** sending `/prompt`.
- Submit `POST {base}/prompt` with `{"prompt": graph, "client_id": client_id}` -> store `prompt_id` (and parse HTTP `400` `node_errors` clearly on rejection).
- Stream WS messages in a bounded `recv(timeout=0.1)` loop checking `cancel_event` + total render timeout until output completion for `prompt_id`:
  - Text JSON frames:
    - `type == "execution_start"` -> emit `render.signpost` (`{"job_id", "slot_id", "panel_id", "page_number", "step": 0, "total_steps": eff_steps, "stage": "generating", "pct": 5}`)
    - `type == "progress"` -> `value / max` -> emit `render.signpost` (`{"job_id", "slot_id", "panel_id", "page_number", "step": value, "total_steps": max, "stage": "sampling", "pct": 5 + int(85 * value / max)}`)
    - `type == "executed"` where `data.prompt_id == prompt_id` and `data.output.images` present -> capture output image descriptor and finish WS loop.
    - `type == "execution_error"` -> raise explicit `RuntimeError` with `node_type` & `exception_message`.
    - `type == "execution_interrupted"` -> raise `RuntimeError("ComfyUI render cancelled")` (NO circular import of `RenderCancelledError`; `render_service.py` converts `"cancelled"` errors to `RenderCancelledError` -> HTTP `409`).
  - Binary frames (ComfyUI preview images: 4-byte BE uint32 `event_type` == `1` (JPEG) or `2` (PNG) + 4-byte BE uint32 `image_format` + image bytes): convert to JPEG base64 and emit throttled `preview_b64_jpeg` on **`render.preview`** (`{"job_id", "slot_id", "panel_id", "page_number", "preview_b64_jpeg"}`, matching `useProjectStream.ts`).
- Fetch result: `GET {base}/history/{prompt_id}` (also used as fallback if WS closes after execution finished) -> `GET {base}/view?filename=...&subfolder=...&type=...` -> read image bytes -> open via Pillow to confirm actual `(width, height)` -> return `AdapterRenderResult`.

### 3.5 Directive 5 Fail-Fast Inpaint Validation (`inpaint_panel`)
- **First lines of `inpaint_panel` (before any network call or approval check):** if `req.is_masked`: require `req.mask_path is not None` and validate via shared mask validator (`>= 64x64`, `width % 64 == 0 and height % 64 == 0` unless `req.auto_align`, and `np.count_nonzero(luma > 127) >= 100` using `extract_mask_luma`), raising `MaskValidationError` / `ValueError` (never `assert`, `python -O` safe). Add `auto_align: bool = False` to `AdapterInpaintRequest` (`adapters/base.py`) and pass `body.auto_align` from `render_service.inpaint_slot`.
- Verify `render_service.inpaint_slot` continues validating mask BEFORE checking `ProtectedNodeGate` for `comfyui`.

### 3.6 Immediate `< 50ms` Cancellation (`cancel(engine_id, job_id=None)`)
- Under `self._jobs_lock`: find matching active jobs (`job_id` or all for `engine_id`), set `job.cancel_event.set()`, capture `ws` handles and `prompt_id`s.
- Immediately close `ws` sockets (`ws.close()`) outside lock so any blocked `ws.recv()` unblocks in `< 5ms` (well under `50ms`).
- Send `POST /interrupt` (with `prompt_id` if supported / empty body for global interrupt, timeout `0.3s` or fire-and-forget daemon thread so `cancel()` itself returns in `< 50ms` even if ComfyUI is slow to reply).
- Ensure `ProtectedNodeGate.revoke_approval` includes `"comfyui"` in its image adapter cancellation loop.

---

## 4. Verification Requirements (`tests/test_comfyui_adapter.py`)

- Ephemeral `127.0.0.1` mock ComfyUI HTTP + WebSocket server testing `/system_stats`, `/object_info`, `/upload/image`, `/prompt`, WS `stage`/`pct` `render.signpost` + binary JPEG preview -> `render.preview`, `/history/{id}`, `/view`, `/interrupt`, `/free`, optional node stripping, `is_masked=False` img2img, and explicit-knob vs registry default resolution.
- Validate all 4 bundled workflow JSONs (`flux_lora_gguf.json`, `sdxl_illustrious_lora_ipa.json`, `qwen_image_edit_multiref.json`, `inpaint_mask.json`) parse cleanly and compile valid graphs with no personal hostnames/IPs.
- **Directive 5 test:** small (`32x32`), unaligned (`100x100` without `auto_align`), missing mask (`is_masked=True, mask_path=None`), and sparse (`<100` active pixels) masks fail with `MaskValidationError` / HTTP `422` **before** `ProtectedNodeGate` or ComfyUI endpoints are touched (assert call count == 0).
- **Cancellation & Protected Node test:** revocation via `DELETE /api/engines/{id}/approval` or `adapter.cancel()` unblocks in-flight WS render in `< 50ms` and sends `/interrupt`; `python -O` safe (no `assert` validation).
