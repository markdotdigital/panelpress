# 08 — Mac-Native Launch & Live Apple Silicon Field Test

**Date:** 2026-12-14  
**Hardware Class:** Apple Silicon Workstation (36 GB Unified Memory, Metal GPU/NPU)  
**Scope:** End-to-end Mac-native architectural hardening, Draw Things (`26.1123.0`) gRPC 6-model shootout, unified-memory Art/Brain handoff, Wave 4 live browser & masked-inpaint parity verification, flagship 4-page Mac-only issue production, clean-room documentation, and full release gating on `main`.

---

## 1. Executive Summary & Commit Ledger

Following the overnight container + Tiiny NPU field test ([Dossier 07](../overnight-field-test/07-overnight-wave1-4-field-test.md)), this campaign brought the entire PanelPress studio loop onto a single 36 GB Apple Silicon workstation — orchestrating **LM Studio** (35B Showrunner LLM), **Draw Things gRPC** (Flux 3 Klein, Qwen-Image 2.1 Turbo, Krea 2 Turbo, Z-Image Turbo, WAI Shuffle Noob), **in-process MLX** (`mlx-lm` / `mlx-vlm`), **Kokoro-82M / Qwen3-TTS**, and **Wave 4 Browser Canvas editing** without exhausting unified memory.

| Phase | Focus | Commit (`main`) | Key Outcome | Verified Gate Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Config isolation & compositor folio normalization | `0d59020` | Sibling `--local-config` `studio.local.yaml` resolution & `_normalize_interior_scene_label()` duplicate `SCENE N -- Scene N:` fix | `67/67` passed, `ruff` 0 errors |
| **Phase 2** | Apple Silicon unified-memory Art/Brain handoff | `da1cbc2` | Added `src/panelpress/mac_memory.py` + wired eviction across all 5 `RenderService._check_protected_node` entry points (post-Directive 5 mask check) + `engine.memory_handoff` SSE event | `36/36` (`python -O`), `ruff` 0 errors |
| **Phase 3** | Native MLX tool-calling & TTS runtime hardening | `af65d60` | Added `mlx`/`tts`/`mac` extras in `pyproject.toml`, fixed `mlx_local.py` tool-calling & modern `make_sampler`/`temperature=`, coerced `qwen3_tts.py` `mlx_audio` output, fixed `kokoro_tts.py` `KPipeline.Result` dataclass extraction | `32/32` passed + live Kokoro WAV & MLX smoke |
| **Phase 4** | Live hardware shootout, gRPC/Krea2/LM Studio 16k, Letter Mode parity & modern-DiT inpaint | `e444f92` | LM Studio `16384` ctx + auto-expand; preserved native Echo metadata; fixed `krea_2` `clip_encoder` crash; mapped `grpc.RpcError` to `502` + cache eviction; documented Draw Things `26.1123.0` vs `ideogram_4.6`; fixed Letter Mode tail/font parity & modern-DiT masked inpaint | `698/698` strict pytest (`0` skipped), `122/122` (`python -O`), `106/106` Vitest |
| **Phase 5** | Clean-room OSS `README.md` overhaul & Field-Test Dossier `08` | *(this commit)* | Rewrote `README.md` for Waves 1–4 + Mac-native stack; recorded complete benchmark ledger and final `AGENTS.md` §5 release gates | Re-verified post-commit (Section 7) |

---

## 2. Phases 1–3 Engineering Foundations (`0d59020`, `da1cbc2`, `af65d60`)

### Phase 1 — Isolated Config Persistence & Folio Header Deduplication (`0d59020`)
1. **Sibling `studio.local.yaml` Resolution (`src/panelpress/config.py`):** Passing `--local-config /isolated/dir/studio.local.yaml` now binds `StudioConfig` persistence and runtime engine mutations strictly to that isolated path instead of polluting a checked-out repo working tree.
2. **Duplicate Scene Header Guard (`src/panelpress/compositor/koma.py`):** Added `_normalize_interior_scene_label()` so normalized headers such as `PAGE 2 -- Scene 2: Rain Alley` never double-emit `SCENE 2 -- Scene 2:`.

### Phase 2 — Apple Silicon Unified-Memory Art/Brain Handoff (`da1cbc2`)
1. **`src/panelpress/mac_memory.py`:** Detects Apple Silicon loopback targets (`should_coordinate_unified_memory`) and safely unloads co-resident **LM Studio** (`lms unload` / HTTP unload), **Ollama**, **`mlx_local`**, and **`qwen3_tts`** instances before launching diffusion renders on **Draw Things (gRPC)** or **ComfyUI**.
2. **Batch Scoping & SSE Telemetry (`render_service.py`, `sse.py`, `model_manager.py`):** Wired `unified_memory_art_batch()` and handoff checks across all 5 `RenderService._check_protected_node` entry points — strictly **after** Directive 5 `prepare_inpaint_mask_image()` in `inpaint_slot()` so invalid masks still fail fast with HTTP `422` before evicting LLM weights. Emits `"engine.memory_handoff"` SSE events for live frontend feedback.

### Phase 3 — Native MLX Tool Calling & Local TTS Hardening (`af65d60`)
1. **Optional Extras (`pyproject.toml`, `uv.lock`):** Added clean dependency groups `[project.optional-dependencies]` for `mlx` (`mlx-lm>=0.21.0`, `mlx-vlm>=0.1.20`), `tts` (`kokoro>=0.9.4`, `kokoro-onnx>=0.4.0`), and combined `mac`.
2. **MLX Adapter (`src/panelpress/adapters/mlx_local.py`):** Implemented tool-definition prompt injection + structured inline tool-call extraction (`_extract_inline_tool_calls`) and updated sampling calls for modern `mlx-lm` `make_sampler(temp=...)` compatibility.
3. **Qwen3-TTS & Kokoro-82M (`src/panelpress/adapters/qwen3_tts.py`, `src/panelpress/adapters/kokoro_tts.py`):** Added `_coerce_mlx_audio_result()` to normalize tuple/dict/`ndarray` outputs from `mlx_audio` and fixed `KPipeline.Result` dataclass attribute unpacking (`result.audio`) in `KokoroTTSAdapter._synthesize_local()`. Verified live 24 kHz WAV synthesis (`kokoro-local`) and `mlx-lm` smoke execution on local Apple Silicon.

---

## 3. Phase 4.1 — Live Unified-Memory Handoff & LM Studio 16k Context (`mac-handoff-proof`)

A live two-stage test on a 36 GB Apple Silicon workstation proved automatic unified-memory reclamation without OOM pressure or manual intervention:

| Stage | Operation | Runtime / Model | Observed Time | Free Unified Memory | Resident LLM State |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Baseline** | Clean isolated boot | Protected Node `/status` probe | — | `27.0 GB (75%)` | None |
| **2. Brain Turn** | Live Showrunner turn (`mac-handoff-proof`) | LM Studio `huihui-qwen3.6-35b-a3b-claude-4.7-opus-abliterated-i1` (`19.71 GB`) | `30.47s` | `4.32 GB (12%)` | Loaded (`1` model) |
| **3. Art Render** | Draw Things gRPC `render` | `z_image_turbo_1.0_q8p.ckpt` (`mac_memory` pre-render eviction) | `53.87s` | `26.64 GB (74%)` | `lmstudio_loaded: false` |

### Root-Cause Fix — LM Studio Context Auto-Expansion (`src/panelpress/adapters/writer.py`)
- **Failure Observed:** Rich Showrunner system + cast + project prompts exceeded LM Studio's previous `8192`-token default (`9596 > 8192`, returning HTTP `400 exceed_context_size_error`).
- **Fix Applied (`e444f92`):** Raised default LM Studio load context to `16384` and added automatic unload/reload retry up to `32768` (`ensure_lmstudio_model_loaded(..., context_length=expanded_ctx, force_reload=True)`) whenever `exceed_context_size_error` occurs. Covered by `test_lmstudio_default_16384_context_and_auto_expand_retry` in `tests/test_mac_memory_orchestration.py`.

---

## 4. Phase 4.2 — Wave 1 6-Model Draw Things Shootout (`mac-dt-wave1-shootout`)

Tested 6 distinct diffusion checkpoints and ref/cast workflows live against **Draw Things `26.1123.0`** over gRPC (`:7859`), inspecting every generated PNG directly.

| Target / Slot | Checkpoint | Dimensions | Steps / CFG / Sampler | Refs | Render Time | Outcome & Visual Finding |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Cast: `nova-lin` | `qwen_image_2.1_turbo_q8p.ckpt` | `1344×768` | `8 / 1.0 / DDIM Trailing` | T2I Sheet | — | **QA 90 PASS**; clean multi-angle turnaround on neutral studio backdrop |
| Cast: `marcus-kane` | `qwen_image_2.1_turbo_q8p.ckpt` | `1344×768` | `8 / 1.0 / DDIM Trailing` | T2I Sheet | — | **QA 90 PASS**; crisp trench coat & beard silhouette sheet |
| `p1_s1` | `flux_3_klein_q8p.ckpt` | `1024×640` | `16 / 1.0 / DDIM Trailing` | `2` Cast Refs | `201.51s` | **PASS**; strong dual-character adherence + crisp `NOODLE 24H` / `NOVA` neon typography |
| `p1_s2` | `qwen_image_2.1_turbo_q8p.ckpt` | `768×960` | `8 / 1.0 / DDIM Trailing` | `2` Cast Refs | `108.79s` | **PASS**; consistent likeness & graphic-novel ink weights |
| `p1_s3` (reroll) | `qwen_image_2.1_turbo_q8p.ckpt` | `768×832` | `8 / 1.0 / DDIM Trailing` | `2` Cast Refs | `101.31s` | **PASS**; exact `PANELPRESS ARCADE` marquee + 2-character staging |
| `p1_s4` | `krea_2_turbo_q8p.ckpt` | `768×832` | `8 / 1.0 / Euler A Trailing` | T2I | `81.40s` | **PASS (after fix)**; rain-soaked cyberpunk transit spire rendered cleanly |
| `p2_s1` | `z_image_turbo_1.0_q8p.ckpt` | `896×832` | `8 / 1.0 / Euler A Trailing` | T2I | `46.17s` | **PASS**; fast moody cyberpunk monorail spire |
| `p2_s2` | `wai_shuffle_noob_f16.ckpt` | `896×832` | `28 / 5.5 / Euler A Trailing` | T2I | `53.34s` | **PASS**; sharp cel-shaded anime key visual |
| `p2_s3` (probe) | `ideogram_4.6_dev_q8p.ckpt` | `896×832` | Official FBS metadata | T2I | `5.38s–10.89s` | **Runtime Binary Block**; Draw Things `26.1123.0` outputs static latent noise (see #4 below) |

### Root-Cause Fixes Landed from the Shootout (`e444f92`)
1. **Preserve Native Echo Inventory (`drawthings_grpc.py`):** `_enrich_inventory_from_files()` now records native Echo entries in `inv["_native_inventory_files"]`. `build_auto_metadata_override(..., inventory=inv)` skips `PACK_MODEL_SPECS` stubs for models, LoRAs, and ControlNets already reported natively by Draw Things Echo, while keeping file-synthesized community models covered.
2. **`krea_2_turbo_q8p.ckpt` `SIGTRAP` Fix (`drawthings_grpc.py`, `drawthings_client.py`, `model_registry.yaml`):** Draw Things trapped with `SIGTRAP` inside `TextEncoder.encodeKrea2` when `clip_encoder` was omitted and `resolution_dependent_shift` was enabled. Aligned `PACK_MODEL_SPECS["models"]["krea_2_turbo_q8p.ckpt"]` to the official `drawthingsai/community-models` metadata (`"clip_encoder": "krea_2_turbo_q8p.ckpt"`, `"padded_text_encoding_length": 0`, `"hires_fix_scale": 32`, dropped `"modifier": "none"`) and set `resolution_dependent_shift=False` across FlatBuffers/knobs/registry. Re-test completed in `81.40s` with crisp output.
3. **Graceful gRPC Fault Mapping & Cache Eviction (`drawthings_grpc.py`):** Wrapped `grpc.RpcError` stream failures into explicit `RuntimeError` (mapped by API routes to HTTP `502` instead of unhandled `500`) and evicted `_GRPC_ENDPOINT_CACHE[norm_host_id]` on both `RpcError` and `stall_error`.
4. **`ideogram_4.6_dev_q8p.ckpt` Binary Investigation (`Draw Things 26.1123.0`):** Inspecting `/Applications/Draw Things.app/Contents/MacOS/DrawThings` showed only `ideogram_4`/`ideogram4` compiled into `26.1123.0` — `ideogram_4.6` executes a ~5–10s no-op denoising pass producing static noise regardless of client FlatBuffer knobs. PanelPress retains the official `configs/ideogram-4.6-dev/metadata.json` defaults (`tiled_decoding=False`, `resolution_dependent_shift=False`, `zero_negative_prompt=True`, `speed_up_with_guidance_embed=False`) for builds newer than `26.1123.0`.

---

## 5. Phase 4.3 — Wave 4 Live Browser & Real GPU Gauntlet

Audited the live compiled React SPA (`http://127.0.0.1:8099/projects/mac-dt-wave1-shootout/p/1`) in Chromium across Desktop (`1440×900`) and Mobile (`390×844`) viewports with live GPU rendering:

- **Zero Console/Network Errors & Mobile Fit:** Recorded `0` console errors and `0` HTTP `4xx`/`5xx` failures across 50 requests; verified `scrollWidth == 390` at `390×844` mobile with zero horizontal clipping.
- **Mask Canvas & `PanelQuickDrawer` Flow:** Exercised interactive Mask Mode brush strokes (`0 -> 8398 -> 18173 -> 24443 px`), Undo (`18173 px`), Redo (`24443 px`), Invert (`630917 -> 24443 px`), and live GPU `POST .../inpaint` (`200 OK`), alongside `PanelQuickDrawer` cast ref toggling (`0/3 -> 1/3 -> 0/3`) and **Take Filmstrip** switching (`#1 <-> #2`).

### Two Wave 4 Parity & Inpaint Defects Caught by Visual Pixel Diff & Fixed (`e444f92`)
1. **WYSIWYG Letter Mode Preview vs. Pillow Print Parity (`src/panelpress/compositor/lettering.py`):**
   - **Defect:** Comparing the browser Letter Mode preview against composited `page_001.png` showed Pillow clamping user-dragged tails at `36px` and capping balloon/caption text in explicitly resized boxes at `15px`/`14px` left-aligned.
   - **Fix:** Added `reach_exact_tail=True` on user-positioned tails (still respecting face/eye-band guards) and `use_explicit_box=True` scaling ladders (`(24, 30)`, `(20, 25)`, `(17, 22)` for balloons; up to `20px` horizontally centered for explicit editorial captions). Re-verified visually against composited PNG output with exact placement/size match.
2. **Modern-DiT Masked Inpainting Fidelity (`drawthings_client.py`, `render_service.py`, `frontend/src/components/B5Canvas.tsx`):**
   - **Defect:** Visual diffing live masked inpaint output exposed three dampeners: (a) SDXL `fooocus_inpaint_v2.6_lora_q8p.ckpt` attached to modern DiT checkpoints (`flux_3_klein`), (b) full-cast wardrobe and interior-room boilerplate overwriting localized mask prompts in `_compile_prompts()`, and (c) conservative `denoiseStrength: 0.42` default in `B5Canvas.tsx`.
   - **Fix:** Enforced `_is_modern_dit_model()` guard before attaching `fooocus_inpaint` LoRAs, enabled `is_masked_inpaint` localized prompt compilation in `RenderService.inpaint_slot()`, raised default `denoiseStrength` to `0.75` (`B5Canvas.tsx` rebuilt into `src/panelpress/static/`), and re-tested live on `z_image_turbo_1.0_q8p.ckpt` (`35s`): pixel diff measured `mean=31.48 / max=241` inside the painted mask vs `mean=0.03` outside, rendering a crisp glowing emerald holographic cube cleanly inside the masked region.

---

## 6. Phase 4.4 — Flagship 4-Page Mac-Only Issue (`mac-showcase-ch1`, *"NEON CIRCUIT"*)

Produced an end-to-end 4-page multi-model showcase issue locally on Apple Silicon using Draw Things + LM Studio + in-process Kokoro-82M:

- **Cast & Location Preparation:**
  - `nova-lin` (`qwen_image_2.1_turbo_q8p.ckpt`): `129.18s`, **VLM QA `90 PASS`**
  - `marcus-kane` (`qwen_image_2.1_turbo_q8p.ckpt`): `95.95s`, **VLM QA `90 PASS`**
  - `noodle-alley` location plate (`z_image_turbo_1.0_q8p.ckpt`): `52.22s`
- **4 Pages / 12 Panels Rendered & Polished:**
  - Templates: `front_cover_hero`, `turning_point_4panel`, `climax_resolution_spread`, `back_cover_dossier`
  - Engine Mix: `flux_3_klein_q8p.ckpt` (`251.42s`, `269.92s`), `qwen_image_2.1_turbo_q8p.ckpt` (`104.67s–135.03s`), `krea_2_turbo_q8p.ckpt` (`125.17s`, `135.90s`), `z_image_turbo_1.0_q8p.ckpt` (`51.29s–71.10s`), plus masked inpaint polish on `p3_s1` (`56.47s`) and clean `p1_s2` reroll (`56.73s`) — all achieving **QA `92 PASS`**.
  - **Page Critics (Pages 2 & 3):** Both scored **`100/100 PASS`** (`0` issues). All 4 rendered `1280×1816` pages passed direct visual inspection.
- **4 Verified Publishing Outputs:**
  1. **Tankobon Print PDF:** `4` pages, `1,055,606` bytes; verified exact `1280×1816` canvas geometry and `300.0` DPI across all 4 pages via `pypdf`.
  2. **CBZ Archive:** `9,476,188` bytes containing valid `ComicInfo.xml` + `page_001.png`..`page_004.png`.
  3. **Webtoon Scroll ZIP:** `7,679,189` bytes, `9` vertical slices (`slice_001.png`..`slice_009.png`), all `800px` wide and visually confirmed unclipped.
  4. **Play Comic Audio Drama:** `POST /playback/auto-cast-voices` cast all characters via LM Studio (`huihui-qwen3.6-35b-a3b-claude-4.7-opus-abliterated-i1`) and synthesized **`6/6` speech beats** via real in-process **`kokoro-local`** (`24000 Hz` PCM WAV, `2.05s–4.00s`, peak `29490–31128`, `fallback=None`).

---

## 7. Verification Gates & Operational Notes

### Baseline Checks Recorded on `e444f92` (Re-run in Full After Phase 5 Commit)

| Check Command | Scope | Observed Result (`e444f92`) |
| :--- | :--- | :--- |
| `uv run ruff check src tests` | Python lint across `src/` & `tests/` | **0 errors** (`All checks passed!`) |
| `uv run python -O -m pytest tests/test_core_store.py ... tests/test_mlx_and_tts_native.py` | Domain exceptions, Directive 5, Protected Node, unified memory & MLX/TTS suites under `-O` | **122/122 passed** (`79.31s`) |
| `npm --prefix frontend run typecheck` | TypeScript strict compilation (`tsc --noEmit`) | **0 errors** |
| `npm --prefix frontend test` | Frontend Vitest suite (`11` files) | **106/106 passed** (`962ms`) |
| `npm --prefix frontend run build` | Production Vite SPA bundle (`src/panelpress/static/assets/index-Dfe45qZh.js`) | **Built cleanly** (`1.00s`) |
| `PANELPRESS_E2E_STRICT=1 uv run pytest -v` | Full strict backend + E2E test suite (`698` collected) | **698/698 passed** (`0` skipped, `335.60s`) |

### macOS & Draw Things Operator Notes
- **Draw Things gRPC Server Switch:** In the Draw Things macOS app window, enable **Settings → Advanced → API Server → Server Online** (`7859`). (The **Projects → Local Network → Connect** dialog is for outbound peer discovery, not hosting the gRPC API server.)
- **Ideogram 4.6 Runtime Version:** `ideogram_4.6_dev_q8p.ckpt` requires a Draw Things macOS build newer than `26.1123.0` containing compiled `ideogram_4.6` model architecture support.
- **In-Process Kokoro Execution:** Run `uv run python -m panelpress ...` (with `--extra tts` or `--extra mac` installed, or `uv run --with kokoro python -m panelpress ...`) so `kokoro-local` resolves in-process without falling back to placeholders.
