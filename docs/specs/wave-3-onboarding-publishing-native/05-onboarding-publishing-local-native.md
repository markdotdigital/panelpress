# 05 — Wave 3 Zero-Friction Onboarding, Multi-Format Publishing & Native Local Finish

**Status:** Canonical Pre-Build Engineering Specification for Wave 3  
**Governing Rules:** `AGENTS.md` (Clean-Room OSS Hygiene, Fail-Fast Directive 5, Protected Node Human-Only Boundary, Print & Canvas Invariants, Required Verification Gates)  
**Companion Specs:**
- [00 — Wave 1 Architecture Overview & 80/20 Coverage Matrix](../wave-1-model-registry-comfyui-tts-openrouter/00-overview-and-market-matrix.md)
- [04 — Wave 2 Cloud Multi-Ref Image Adapters](../wave-2-cloud-multiref-image-adapters/04-cloud-multiref-image-adapters.md)
- [06 — Wave 4 Interactive Studio Editor](../wave-4-interactive-studio-editor/06-interactive-studio-editor.md)

---

## 1. Strategic Overview

Waves 1 and 2 expanded PanelPress's engine substrate across local ComfyUI, Kokoro-82M TTS, OpenRouter LLM/VLM, and BYO-Cloud multi-ref image adapters (`fal_ai`, `gemini_image`, `openai_image`). Wave 3 closes the remaining adoption, publishing, and native-local gaps so any creator on Apple Silicon, a PC GPU workstation, or a zero-GPU laptop can go from fresh install to published comic in minutes:

1. **Hardware Onboarding Wizard (2-Minute First-Run Setup):** Auto-probes localhost inference services and BYO-Cloud environment keys (without leaking raw secrets), recommends one of three curated hardware profiles (`mac_silicon`, `pc_gpu_comfyui`, `cloud_byo_key`), and writes clean, idempotent `studio.local.yaml` engine configs with Protected Node spend-leases automatically attached to billable cloud adapters.
2. **Modern Comic Publishing Formats:** Adds **CBZ archive export with ComicInfo v2.0 `ComicInfo.xml`** (ready for Komga, Kavita, Panels iPad, and Chunky readers) and **Webtoon / Tapas vertical-scroll strip export** (reading-order panel stacking at 800px canvas width with lettering baked in and automatic `<= 1280px` episode slicing + `.zip` bundle) alongside 300-DPI Tankobon PDF.
3. **Native Local Polish:** Adds **Apple MLX (`mlx_local`)** for peak local Apple Silicon Brain + VLM Critic speed (`mlx_lm` / `mlx_vlm` in-process OR local MLX HTTP server) and **Standalone Local `Qwen3-TTS` (`qwen3_tts`)** for non-Tiiny local VoiceDesign & 3-second zero-shot character voice cloning.

---

## 2. Non-Negotiable Engineering Invariants (`AGENTS.md`)

1. **Clean-Room Open-Source Hygiene (`AGENTS.md` §1):**
   - Onboarding probes ONLY loopback (`127.0.0.1` / `localhost`) or user-provided URLs; zero personal hostnames, private mesh IPs (`100.x.y.z`), or hardcoded credentials.
   - Raw API keys MUST NEVER appear in `/api/onboarding/probe`, `/api/onboarding/apply`, `studio.local.yaml`, `/api/engines`, `/api/health`, or exception messages.
   - `Dockerfile` stays free of Node.js; `frontend/` compiles strictly to `src/panelpress/static/`.
2. **Protected Node Spend-Lease Boundary (`AGENTS.md` §3):**
   - Every cloud image engine created by the Onboarding Wizard (`fal_ai`, `gemini_image`, `openai_image`, `runpod_serverless`) MUST include a fail-closed `guard_policy` with `require_human_approval=True` and `max_lease_minutes=240`.
   - Onboarding endpoints MUST NOT grant approvals or bypass `ProtectedNodeGate`.
3. **Print, Publishing & Canvas Geometry Invariants (`AGENTS.md` §4):**
   - CBZ packages composited `1280x1816` RGB pages without aspect distortion and escapes all user metadata cleanly through `xml.etree.ElementTree` (immune to XML injection).
   - Webtoon strip slices preserve aspect ratio via `ImageOps.fit` / proportional resize (`LANCZOS`), honor `reading_direction` (`ltr`/`rtl`), render lettering using normalized `[0.0, 1.0]` coordinates, and strictly guarantee every slice satisfies `height <= slice_height` (default `1280px`).
   - 300.0 DPI Tankobon PDF and `512x512` native audit crop invariants remain untouched.
4. **Fail-Fast Validation Under `python -O` (`AGENTS.md` §2):**
   - All validation raises explicit exceptions (`ValueError`, `MaskValidationError`, `HTTPException`), never `assert`.

---

## 3. Feature Track 3A — Hardware Onboarding Wizard

### 3.1 Backend Probing & Profile Synthesis (`src/panelpress/onboarding.py`)
- **Host Detection:** Reports non-identifying hardware summary: `os` (`Darwin`/`Linux`/`Windows`), `arch` (`arm64`/`x86_64`), `is_apple_silicon` (`bool`), `python_version`.
- **Non-Billable Local Service Probing (fast timeout `<= 0.35s` per target, injectable prober for deterministic tests):**
  - `comfyui`: `GET http://127.0.0.1:8188/system_stats`
  - `draw_things_grpc`: TCP connect `127.0.0.1:7859`
  - `lm_studio`: `GET http://127.0.0.1:1234/v1/models`
  - `ollama`: `GET http://127.0.0.1:11434/api/tags`
  - `mlx_local`: `mlx_lm` / `mlx_vlm` Python module check on Apple Silicon OR `GET http://127.0.0.1:8080/v1/models`
  - `kokoro_tts`: `kokoro_tts.is_local_runtime_available()` OR `GET http://127.0.0.1:8880/v1/models`
  - `qwen3_tts`: `qwen3_tts.is_local_runtime_available()` OR `GET http://127.0.0.1:8881/health`
- **Cloud Environment Key Detection (boolean only — NEVER values):**
  - `FAL_KEY` (`fal_ai`), `GEMINI_API_KEY` / `GOOGLE_API_KEY` (`gemini_image`), `OPENAI_API_KEY` (`openai_image`), `OPENROUTER_API_KEY` (`openrouter`), `RUNPOD_API_KEY` (`runpod_serverless`).
- **Three Curated Profiles:**
  1. `mac_silicon`: Local Apple Silicon stack (`draw_things_grpc` or `comfyui` for image, `mlx_local` or `lm_studio`/`ollama` for Brain+VLM, `qwen3_tts`/`kokoro_tts` for local voice).
  2. `pc_gpu_comfyui`: Local NVIDIA/AMD GPU workstation stack (`comfyui` for image, `ollama`/`lm_studio` for Brain+VLM, `qwen3_tts`/`kokoro_tts` for local voice).
  3. `cloud_byo_key`: Zero-GPU cloud stack (`fal_ai`, `gemini_image`, `openai_image`, `runpod_serverless` — each with `guard_policy.require_human_approval=True` — plus `openrouter` Brain+VLM and `kokoro_tts` local/sidecar TTS).
- **Recommendation Heuristic:**
  - If any cloud image key (`FAL_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `RUNPOD_API_KEY`) is set and no local image server (`comfyui`, `draw_things_grpc`) is running -> recommends `cloud_byo_key`.
  - Else if `is_apple_silicon` -> recommends `mac_silicon`.
  - Else if `comfyui` is running or Linux/Windows host -> recommends `pc_gpu_comfyui`.
  - Fallback -> `cloud_byo_key`.

### 3.2 Onboarding API Endpoints (`src/panelpress/api/engines.py`)
- `GET /api/onboarding/probe`:
  - Returns `{ok: true, host, recommended_profile, needs_onboarding, existing_engine_ids, detected_services, env_keys, profiles}`.
  - `needs_onboarding` is `true` when configured enabled engines contain no real image/writer engine beyond `blueprint-local`.
- `POST /api/onboarding/apply`:
  - Request body: `{profile: "mac_silicon" | "pc_gpu_comfyui" | "cloud_byo_key", engines: [{id, name, role, adapter, endpoint?, default_model?, api_key_env?, secret_env?, enabled?}], probe_applied?: bool, set_project_defaults_slug?: string | null}`.
  - Validates each entry via `EngineConfig`, automatically injects Protected Node spend-lease `guard_policy` for cloud image adapters (`fal_ai`, `gemini_image`, `openai_image`, `runpod_serverless`) if omitted, upserts via `config_manager.upsert_engine()`, optionally probes newly applied engines, and optionally updates `default_image_engine_id` / `default_writer_engine_id` on the target project.
  - Never persists secret values to `studio.local.yaml`.

### 3.3 Frontend Onboarding Wizard (`frontend/src/components/OnboardingWizardModal.tsx`)
- Accessible `<dialog>`-pattern modal (Esc dismissal, `overscroll-behavior: contain`, keyboard accessible, non-blocking dismissible banner on fresh studio so existing tests and flows stay unaffected).
- Accessible anytime via "Setup Wizard" button in `EnginesDrawer.tsx` and the empty-state screen in `App.tsx`.
- 3-step guided UX: **1. Pick Hardware Profile** -> **2. Review Detected Services & Keys (customize endpoints/models & toggle engines)** -> **3. Apply & Verify Ready**.

---

## 4. Feature Track 3B — Modern Publishing Exports (CBZ + ComicInfo.xml & Webtoon Vertical Strip)

### 4.1 CBZ Archive with `ComicInfo.xml` (`src/panelpress/compositor/export.py`)
- `build_comic_info_xml(project, pages, page_dimensions, *, series=None, writer=None, publisher=None) -> str`:
  - Generates UTF-8 ComicInfo v2.0 XML via `xml.etree.ElementTree` (automatic escaping of `<`, `>`, `&`, quotes).
  - Populates `<Title>`, `<Series>`, `<Number>`, `<Summary>`, `<Writer>`, `<Publisher>`, `<Genre>`, `<PageCount>`, `<Manga>` (`YesAndRightToLeft` for `rtl`, `No` for `ltr`), `<BlackAndWhite>` (`Yes` for `bw_manga`, `No` for `color`), `<Characters>`, `<Locations>`, `<Notes>`, and `<Pages>` with `FrontCover`, `BackCover`, and `Story` page entries including `ImageWidth` & `ImageHeight`.
- `export_project_cbz(page_paths, out_cbz_path, *, comic_info_xml) -> Path`:
  - Raises `ValueError` on 0 pages or missing/unreadable image files.
  - Writes atomic `.cbz` ZIP (`ComicInfo.xml` deflated + `page_001.png`, `page_002.png`, ... stored losslessly).
- **Endpoint:** `POST /api/projects/{slug}/export/cbz`:
  - Recomposites selected pages (or all pages) at canonical `1280x1816`, writes `exports/{slug}.cbz`, stores `project.cbz_path`, and returns `{ok, slug, page_count, cbz_path, cbz_url, comic_info_xml_valid, project}`.

### 4.2 Webtoon / Tapas Vertical-Scroll Strip (`src/panelpress/compositor/export.py`)
- `export_project_webtoon(project, pages, out_dir, out_zip_path, *, project_dir, width=800, slice_height=1280, gap_px=28, margin_px=24, background="#FFFFFF", mode="panels", include_covers=True) -> dict`:
  - Bounds validation (explicit `ValueError`): `width in [640, 1280]`, `slice_height in [640, 2560]`, `gap_px in [0, 160]`, valid `#RRGGBB` background.
  - **`mode="panels"` (default):**
    - Iterates selected pages; front cover renders as full-bleed header banner (when `include_covers=True`), story pages iterate slots in exact reading order (`ltr` vs `rtl`), extracting each slot's active panel render (or clean placeholder frame if unrendered), fitting proportionally to `width - 2*margin_px` via `ImageOps.fit`/`LANCZOS`, drawing speech balloons, captions, and SFX in normalized `[0.0, 1.0]` coordinates onto the panel canvas via `draw_slot_lettering_overlay`, framing with crisp ink borders, and stacking with vertical breath gutters (`gap_px`).
    - **Panel-aware smart slicing:** Starts a new slice before a panel that would overflow `slice_height` whenever the current slice already has content; hard-slices only if an individual panel is taller than `slice_height`. Every output slice strictly satisfies `slice.width == width` and `1 <= slice.height <= slice_height`.
  - **`mode="pages"`:** Scales composited B5 pages proportionally to `width` and vertically slices into `<= slice_height` PNGs.
  - Writes `exports/webtoon/slice_001.png`, ..., plus `exports/{slug}_webtoon.zip` containing all slices and a `manifest.json` (`slug`, `title`, `width`, `slice_height`, `total_height`, `slice_count`, `reading_direction`, `slices`).
- **Endpoint:** `POST /api/projects/{slug}/export/webtoon`:
  - Persists `project.webtoon_zip_path` and `project.webtoon_slice_paths`, returning `{ok, slug, mode, width, slice_height, total_height, slice_count, webtoon_zip_path, webtoon_zip_url, slice_urls, project}`.

---

## 5. Feature Track 3C — Native Local Finish (`mlx_local` & `qwen3_tts`)

### 5.1 Apple MLX Writer & VLM Adapter (`src/panelpress/adapters/mlx_local.py`)
- **`adapter_type = "mlx_local"`**, `role = "writer"`.
- Supports two transport modes transparently:
  1. **HTTP MLX Server (`http://...` / `https://...`):** Connects to `mlx_lm.server` / `mlx_vlm.server` (`/v1/models` and `/v1/chat/completions`), supports multimodal `image_url` data URIs, `json_mode` fallback, `tools`, and `<think>` stripping.
  2. **In-Process Native Apple MLX (`local://mlx` default):** Lazy-imports `mlx_lm` (text Brain) and `mlx_vlm` (Vision Critic QA) only when invoked; checks `platform.system() == "Darwin" and platform.machine() == "arm64"` + `importlib.util.find_spec`. Thread-safe model/tokenizer cache (`threading.RLock`), zero import failure on Linux/Docker/Intel.
- Recommended default models: `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` (VLM+Brain) and `mlx-community/Qwen3-8B-4bit` (fast Brain).
- Integrated across `AdapterType`, `EngineRegistry`, `qa_service.py` (`vlm_mode="mlx_vlm"`), `page_critic.py`, `showrunner.py`, `audio_service.py`, `model_manager.py`, and `EnginesDrawer.tsx`.

### 5.2 Standalone Local `Qwen3-TTS` Adapter (`src/panelpress/adapters/qwen3_tts.py`)
- **`adapter_type = "qwen3_tts"`**, `role = "tts"`.
- Non-Tiiny standalone local TTS supporting both **VoiceDesign** (`instruct`) and **3-second Zero-Shot Voice Cloning** (`ref_audio` + `ref_text`):
  1. **HTTP Sidecar mode (`http://...` / `https://...`):** Posts JSON `{text, instruct, model, speaker, ref_audio_b64?, ref_text?}` to `/v1/audio/speech` (or `/tts`), validates RIFF WAV output, supports optional `api_key_env`/`secret_env` with secret redaction.
  2. **In-Process Local Python mode (`local://qwen3-tts` default):** Detects `qwen_tts` (`Qwen3TTSModel.from_pretrained`) or `mlx_audio` (`mlx_audio.tts.generate`) via `importlib.util.find_spec`; routes `generate_voice_clone(...)` when `ref_audio` is provided, else `generate_voice_design(...)`; outputs verified 24kHz PCM16 WAV bytes.
- Cast voice cloning fields on `CastMember`: `voice_ref_audio_path: str | None = None`, `voice_ref_text: str = ""` (optional, backward-compatible defaults).
- Integrated into `audio_service.py` routing hierarchy: explicit `requested_engine_id` > configured `tiiny_ai` > configured `qwen3_tts` > configured `kokoro_tts` > auto-local `qwen3_tts` > auto-local `kokoro_tts` > browser fallback.

---

## 6. Verification Matrix (`AGENTS.md` §5)

- `tests/test_wave3_onboarding_exports_native.py`: Unit, API, and edge-case tests covering:
  - Onboarding probe (mocked services & env keys, zero secret leaks, profile recommendations, idempotent apply, mandatory cloud spend-lease `guard_policy`).
  - CBZ export (`ComicInfo.xml` validity, XML-escaping adversarial titles/synopses, RTL Manga flag, B&W flag, FrontCover/BackCover/Story typing, 0-page fail-fast).
  - Webtoon strip export (`panels` and `pages` modes, RTL vs LTR panel order, lettering preservation, strict `height <= slice_height` invariant across slices, zip + manifest integrity, bad params 422/ValueError).
  - `MLXLocalAdapter` (in-process mocked `mlx_lm` & `mlx_vlm`, HTTP server mode, non-Apple-Silicon graceful offline probe, QA `mlx_vlm` routing).
  - `Qwen3TTSAdapter` (in-process mocked VoiceDesign & Voice Cloning with `ref_audio`, HTTP sidecar mode, `audio_service.py` routing & fallback, offline diagnostics).
- Frontend Vitest coverage for `OnboardingWizardModal`, CBZ/Webtoon toolbar controls, and `mlx_local`/`qwen3_tts` adapter defaults in `EnginesDrawer`.
- Full `AGENTS.md` §5 gate pass (`ruff`, `PANELPRESS_E2E_STRICT=1 uv run pytest -v`, `python -O` suite, `frontend` `typecheck`/`test`/`build`).
