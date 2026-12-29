# Models, Adapters & Empirical Style Shootouts (01)

## 1. Local Model & LoRA Assets Added

Seven new verified assets were downloaded (SHA-256 checked) and uploaded into the local Draw Things server over TLS gRPC while keeping free disk space at `29 GiB` (above the `15 GiB` floor):

1. `anima_turbo_1.0_q8p.ckpt` (2,376.0 MB) — CircleStone Labs / Comfy Org 2B Cosmos-based anime & stylized illustration model.
2. `qwen_3_0.6b_q8p.ckpt` (767.4 MB) — Anima text encoder companion (`qwen_image_vae_f16.ckpt` already present).
3. `pixel_art_xl_v1.1_lora_f16.ckpt` (176.4 MB) — SDXL crisp pixel-art style LoRA.
4. `ccxl_mucha_art_style_lora_f16.ckpt` (352.1 MB) — SDXL Art Nouveau ornamental framing LoRA.
5. `papercut_sdxl_lora_f16.ckpt` (352.1 MB) — SDXL layered cut-paper diorama LoRA.
6. `qwen_edit_2509_relight_lora_f16.ckpt` (295.7 MB) — Qwen Image dramatic scene relighting LoRA.
7. `qwen_edit_2509_multiple_angles_lora_f16.ckpt` (295.7 MB) — Qwen Image multi-angle character control LoRA.

Oversized checkpoints requiring `23 GB+` (such as `ernie_image_turbo_f16.ckpt` + `ministral_3_3b_f16.ckpt`) were intentionally skipped to protect local SSD headroom.

## 2. Critical Discovery: Anima (`cosmos2.5_2b`) gRPC Support

During the initial live shootout, `anima_turbo_1.0_q8p.ckpt` rendered pure RGB static noise even with explicit prompts. Root-cause diagnosis revealed two gaps:

1. **Missing Draw Things Zoo Metadata:** `anima_turbo_1.0_q8p.ckpt` was absent from `PACK_MODEL_SPECS["models"]`, so Draw Things did not receive its `cosmos2.5_2b` specification (`text_encoder: qwen_3_0.6b_q8p.ckpt`, `autoencoder: qwen_image_vae_f16.ckpt`, `padded_text_encoding_length: 512`, `objective: {"u": {"condition_scale": 1}}`).
2. **SDXL Knob Fallthrough:** Because `"anima"` was not in `_MODERN_DIT_TOKENS` or `normalize_drawthings_knobs()`, requests fell through to SDXL defaults (`clip_skip=2`, `shift=1.0`, `speed_up_with_guidance_embed=True`, `resolution_dependent_shift=True`).

### Fix Applied (`cee7937`)
- Added `anima_turbo_1.0_q8p.ckpt`, `anima_aesthetic_1.1_q8p.ckpt`, and all 5 new LoRAs to `PACK_MODEL_SPECS` in `src/panelpress/adapters/drawthings_grpc.py`.
- Added `is_anima` flags in `generate_on_drawthings()` setting `resolution_dependent_shift=False`, `tiled_decoding=False`, `speed_up_with_guidance_embed=False`, and `zero_negative_prompt=True` when `cfg_scale <= 1.0`.
- Added `"anima"` to `_MODERN_DIT_TOKENS` and `_is_modern_dit_model()`, plus `is_anima` / `is_anima_turbo` defaults in `normalize_drawthings_knobs()` (`Euler A Trailing`, `10` steps / `CFG 1.0` turbo, `32` steps / `CFG 4.5` aesthetic, `shift=3.0`, `clip_skip=1`, `resolution_dependent_shift=False`).

Re-testing both Anima shots immediately produced crisp, clean artwork:
- `01_anima_retro_ova_v2.png` (`31.43s`): Authentic late-80s/90s cel anime heroine on rainy neon platform holding brass compass.
- `02_anima_ukiyoe_v2.png` (`28.03s`): Hokusai-grade Great Wave rising behind a curved wooden bridge and vermilion sun with carved sumi key-lines.

## 3. Local 9-Style Draw Things Shootout (Apple Silicon, `832x1024`)

Shootout #1 caught a script-side omission (`AdapterRenderRequest` requires explicit `prompt=prompt`, not only `chunks`). After fixing the script and applying the Anima `v2` fix, **9/9 styles verified cleanly**:

| Shot | Model / LoRA | Latency | Visual Verdict |
| :--- | :--- | ---: | :--- |
| `01_anima_retro_ova_v2` | `anima_turbo_1.0_q8p.ckpt` | `31.43s` | **10/10** — Crisp 90s hand-painted OVA cel with warm halation |
| `02_anima_ukiyoe_v2` | `anima_turbo_1.0_q8p.ckpt` | `28.03s` | **10/10** — Iconic Edo woodblock wave, vermilion sun & washi grain |
| `03_nova_mucha` | `nova_anime_xl_f16.ckpt` + `ccxl_mucha_art_style_lora_f16.ckpt` | `40.46s` | **10/10** — Ornate golden gear Art Nouveau framing & crisp ink |
| `04_nova_papercut` | `nova_anime_xl_f16.ckpt` + `papercut_sdxl_lora_f16.ckpt` | `38.63s` | **10/10** — Layered pagoda diorama with clean paper depth |
| `05_nova_pixelart` | `nova_anime_xl_f16.ckpt` + `pixel_art_xl_v1.1_lora_f16.ckpt` | `37.29s` | **10/10** — Razor-sharp 16-bit cyberpunk rooftop scene |
| `06_flux3_ligne_claire` | `flux_3_klein_q8p.ckpt` | `70.69s` | **10/10** — Franco-Belgian Ligne Claire clocktower plaza (use negative `caption box, text`) |
| `07_krea2_gouache` | `krea_2_turbo_q8p.ckpt` | `99.33s` | **10/10** — Museum-grade impasto gouache floating monoliths |
| `08_qwen21_risograph` | `qwen_image_2.1_turbo_q8p.ckpt` | `76.40s` | **10/10** — Strict 3-ink coral/teal/navy stochastic halftone train |
| `09_qwen21_sumie` | `qwen_image_2.1_turbo_q8p.ckpt` | `86.78s` | **10/10** — Expressive flying-white dry-brush sumi-e samurai |

## 4. Ephemeral Cloud GPU Shootout (NVIDIA A40, `/dev/shm` Only)

Ran inside volatile RAM disk (`volumeInGb=0`, SSH tunnel only, `torch==2.5.1+cu124`, `diffusers==0.39.0`, ~**\$0.04** for image shootout / **\$0.07** total pod spend incl. AudioLDM2 benchmark, balance `\$8.75 -> \$8.68`, terminated immediately):

| Checkpoint | Download / Load | Avg Render (`832x1024`, 28 steps) | Peak VRAM | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `cagliostrolab/animagine-xl-4.0` (`animagine-xl-4.0-opt.safetensors`) | `5.60s` / `4.81s` | `5.25s` (`5.05–5.83s`) | `10,017 MiB` | **Cloud flagship** across Ligne Claire, Ukiyo-e, Retro OVA, and Sumi-e |
| `Laxhar/noobai-XL-1.1` (`NoobAI-XL-v1.1.safetensors`) | `4.91s` / `10.46s` | `5.03s` (`5.02–5.04s`) | `10,018 MiB` | Strong Ben-Day vintage pulp / gouache / risograph; Animagine 4.0 wins Ukiyo-e |

## 5. Neural SFX (`cvssp/audioldm2`) vs Procedural Foley (`sfx_synth.py` v2)

Benchmarked across the same 6 canonical comic cues (`KABOOM`, `SHATTER`, `SHING`, `WHOOSH`, `SPLASH`, `ZZZT`):

| Metric | `sfx_synth.py` v2 (Pure NumPy CPU) | `cvssp/audioldm2` (NVIDIA A40) |
| :--- | :--- | :--- |
| **Cold Start** | `0.00s` | `8.81s` |
| **Per-Cue Latency** | **~`5.2 ms`** (`31.40 ms` total for 6 cues) | `3.92–4.97s` (`~4.42s` avg) |
| **Speedup Ratio** | **~850× faster** | 1× |
| **VRAM Required** | `0 MiB` | `2,390.7 MiB` |
| **Sample Rate / Length** | `24 kHz`, cue-fitted `0.43–1.02s` | `16 kHz`, fixed `2.00s` |
| **Raw RMS Range** | `0.0885–0.1225` (pre-mastered) | `0.1973–0.2521` (hot) |
| **Peak Amplitude** | `0.3527–0.6800` (ceiling enforced) | `0.5972–0.9336` (requires limiter) |

**Architectural Decision:** Keep `sfx_synth.py` v2 as the zero-latency offline default for instant Audio Drama playback and deterministic caching, while retaining the opt-in `_try_synthesize_external_sfx()` hook (ElevenLabs `/sound-generation` or custom HTTP endpoint) for users with dedicated GPU foley servers.

## 6. Model Registry & Recommendation API

- Registered `anima_turbo_1_0`, `anima_aesthetic_1_1`, `animagine_xl_4_0`, `ccxl_mucha_art_style`, `papercut_sdxl`, `pixel_art_xl_v1_1`, and `ghibli_cartoon_art` in `src/panelpress/data/model_registry.yaml`.
- Added calibrated `recommended_genres` scores for all 7 new styles across local & cloud checkpoints.
- Added all 7 new style keys to `_CANONICAL_GENRE_FALLBACKS` in `src/panelpress/model_registry.py`.
- Added `classify_model_family()` `"anima"` support and `recommend_models_for_style()` in `src/panelpress/model_manager.py`.
- Added `?style_preset=` query parameter alias alongside `?genre=` on `GET /api/engines/{engine_id}/models` in `src/panelpress/api/engines.py`.

## 7. Round 5 Ephemeral Cloud GPU Lab (`Alpha-VLLM/Lumina-Image-2.0` + `facebook/musicgen-small` vs `score_synth.py`)

Ran a third zero-disk ephemeral cloud GPU burst (`runpod-e2ee`, 1x NVIDIA A40 48 GB, `volumeInGb=0`, `/dev/shm` only, immediate teardown verified `Active Pods: 0`):

### 7.1 `Alpha-VLLM/Lumina-Image-2.0` (2.6B Gemma-2 Flow-Matching DiT, Apache 2.0)

| Shot (`832x1024`, 30 steps, CFG 4.0) | Latency | Visual Verdict |
| :--- | ---: | :--- |
| `01_lumina_art_deco_noir` | `11.59s` | **10/10** — Towering 1920s Metropolis gold-and-obsidian lobby arches, crisp silhouette detective, zero baked text |
| `02_lumina_charcoal_vellum` | `11.19s` | **10/10** — Tactile compressed charcoal & white chalk crosshatching on warm tan vellum with glowing lantern |
| `03_lumina_vaporwave_dreamscape` | `11.19s` | **10/10** — Electric magenta sunset, cyan geometric grid, marble colonnade & chrome rail with clean lineart |
| `04_lumina_botanical_codex` | `11.18s` | **10/10** — Authentic medieval gilt-vellum filigree border, emerald moon-fern & iron-gall ink naturalist |

- **Load Time:** `27.08s` (`HF_XET_HIGH_PERFORMANCE=1` into `/dev/shm`) | **Avg Render:** `11.29s` | **Peak VRAM:** `12,113.2 MiB` (`~11.8 GiB`).
- Registered `lumina_image_2_0` in `src/panelpress/data/model_registry.yaml` with calibrated genre weights across `art_deco_gilded_noir` (98), `botanical_illuminated_codex` (98), `chiaroscuro_charcoal_sketch` (97), and `vaporwave_dreamscape` (97).

### 7.2 Neural Underscore (`facebook/musicgen-small`) vs Procedural Adaptive Score (`score_synth.py` v1)

| Metric | `score_synth.py` v1 (Pure NumPy CPU) | `facebook/musicgen-small` (NVIDIA A40) |
| :--- | :--- | :--- |
| **Cold Start** | `0.00s` | `7.89s` |
| **Per-Track Latency** | **`8.8–39.9 ms`** (`20.9 ms` avg across 10 themes) | `4.26–5.49s` (`4.79s` avg across 3 cues) |
| **Speedup Ratio** | **~229× faster** | 1× |
| **VRAM Required** | `0 MiB` | `1,270.3 MiB` |
| **Audio Format** | `24 kHz` Stereo, **8.0s** exact cyclic seamless loop | `32 kHz` Mono, `5.06s` (requires loop crossfade) |
| **RMS / Peak** | Pre-mastered `0.095` RMS / `<= 0.48` peak | Raw `0.135–0.176` RMS / `0.60–0.65` peak |

**Architectural Decision:** Ship `score_synth.py` v1 (10 genre-mapped stereo underscore themes) as the instant zero-VRAM default 4th channel in Watch Mode, Audio Drama WAV, and Motion Comic MP4 (sidechain-ducked beneath speech), while supporting an opt-in external neural music HTTP hook (`extra.music_endpoint`) for dedicated GPU MusicGen deployments.

## 8. Round 6 Ephemeral Cloud GPU Lab #4 — Live `OpenAIImageAdapter` ↔ `diffusers_worker.py` Execution & Multi-Model Hot-Swap

Ran a fourth zero-disk ephemeral cloud GPU burst (1x NVIDIA A40 48 GB, `volumeInGb=0`, `24 GiB` `/dev/shm` tmpfs, Ed25519 SSH tunnel only, immediate teardown verified `Active Pods: 0`):

- **End-to-End Adapter Execution:** Served PanelPress's clean-room `src/panelpress/diffusers_worker.py` (`panelpress diffusers-worker`) on the A40 pod over an SSH tunnel and invoked it directly via PanelPress's `OpenAIImageAdapter` (`GET /v1/models` + `POST /v1/images/generations` forwarding `num_inference_steps`, `guidance_scale`, `negative_prompt`, `seed`, and native Koma-Wari slot resolutions).
- **`Alpha-VLLM/Lumina-Image-2.0` (`Lumina2Pipeline`, 28 steps, CFG 4.0):** Rendered 10 production showcase panels across 5 Vaporwave Radial Impact slots (`768x960` / `768x832`) and 5 Botanical Illuminated Codex Golden Spiral slots (`1152x832` down to `576x768`). Cold load + first image `41.67s`; warm renders **`6.22s–12.74s` GPU** (`6.69s–13.47s` wall), peak VRAM `11,161–12,360 MiB`, zero baked text.
- **Live VRAM Eviction & Hot-Swap to `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` (`PixArtSigmaPipeline`, 20 steps, CFG 4.5):** After evicting `Lumina2Pipeline` and clearing `/dev/shm/hf_cache`, the same worker process hot-swapped live via `model="pixart_sigma_1024"`: cold load + first `1024x1024` frame `28.81s`, warm `1024x1024` render **`4.50s` GPU (`5.19s` wall)** at `12,878 MiB` peak VRAM.
- **`lodestones/Chroma1-HD` Sizing Discovery:** Unquantized `bf16` weights + T5-XXL encoder exceed `24 GiB` tmpfs (`os error 28: No space left on device` on a `24 GiB` `/dev/shm` container); full-precision Chroma1-HD requires `>= 32 GiB` `/dev/shm` or quantized NF4/FP8 weights. Registered `chroma_1_hd`, `lumina_image_2_0`, `playground_v2_5`, `animagine_xl_4_0`, `pixart_sigma_1024`, and `sd_3_5_medium` with `openai_image` runtime compatibility and `provider_model_id` mappings in `model_registry.yaml`.

## 9. Round 7 Ephemeral Cloud GPU Lab #5 — NVIDIA SANA 1.5 1.6B, Live Masked Inpainting (`from_pipe`), & Shared-Blob Cache Eviction Discovery

Ran a fifth zero-disk ephemeral cloud GPU burst (1x NVIDIA A40 48 GB, `volumeInGb=0`, `24 GiB` `/dev/shm` tmpfs, Ed25519 SSH tunnel only, `$0.05` total spend, immediate teardown verified `Active Pods: 0`):

- **Standalone Worker Execution:** Copied `src/panelpress/diffusers_worker.py` standalone into `/dev/shm/diffusers_worker.py` (`torch 2.16.0+cu132`, `diffusers 0.44.0`, `--cache-dir /dev/shm/hf_cache --evict-cache-on-swap --min-cache-free-gb 2.0`).
- **Live Directive-5 Fail-Fast Mask Gate:** Sending a 1-pixel active mask (`< 100` active pixels) returned HTTP `422` immediately (`Fail-fast Directive 5: mask contains 1 active pixels (< 100 required)`) before downloading weights or touching the GPU.
- **New Architecture — NVIDIA SANA 1.5 1.6B (`Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers`, `SanaPipeline`, 20 steps, CFG 4.5):**
  - Rendered all 5 Showcase #15 (`dialogue_duel_5panel`) cyberpunk comic panels (`1152x512`, `832x832` ×2, `1152x576`, `768x896`) through PanelPress's `OpenAIImageAdapter`:
    - Cold load + first `1152x512` panel: `26.96s` GPU (`28.48s` wall)
    - Warm renders (`s2–s5`): **`2.89s – 3.24s` GPU (`3.37s – 3.70s` wall)** — ~3.5× faster than Lumina-Image 2.0!
    - Peak VRAM: **`10,290–10,395 MiB` (~10.1 GiB)**, zero baked text, crisp graphic-novel inkwork.
  - Registered `sana_1_5_1600m` in `src/panelpress/data/model_registry.yaml` and `diffusers_worker.py`.
- **Hot-Swap to `cagliostrolab/animagine-xl-4.0` + Live `from_pipe` Masked Inpainting:**
  - Hot-swapped to `StableDiffusionXLPipeline` (`8,704 MiB` VRAM, `6.57s` warm `832x1024` cast sheets for Showcase #15 `kira` & `vex`).
  - Executed **live Directive-5 masked inpainting** on Showcase #13 `s1` (`12,028` active mask pixels over the `'RE'` sleeve patch, `strength=0.90`): in-memory `AutoPipelineForInpainting.from_pipe()` converted to `StableDiffusionXLInpaintPipeline` with zero disk reload (`6.07s` GPU / `8.13s` wall, `8,437.8 MiB` VRAM; `inside_mask_mae=41.36` vs `outside_mask_mae=7.69`), seamlessly replacing the sleeve patch with solid magenta jacket folds.
- **Production Cache-Eviction Catch:** Live `/dev/shm/hf_cache/hub` inspection revealed that modern `huggingface_hub` / `hf_xet` stores deduplicated weight payloads under shared `hub/blobs/` (`16 GiB`) and `xet/` while `models--<org>--<repo>` only holds symlinks (`1.6 MiB`). Hardened `TorchDiffusersBackend._evict_model_cache_locked()` to prune unreferenced shared `hub/blobs/` entries (preserving any blobs still linked by remaining `models--*` snapshots) and `xet/` chunks on swap.

## 10. Round 7 Live CUDA Hardening Proof — NF4 Quantization, `noexec` `/dev/shm` & Sharded Blob Eviction

Verified `src/panelpress/diffusers_worker.py` live on an ephemeral NVIDIA A40 pod (`torch 2.16.0+cu132`, `diffusers 0.44.0`, `huggingface_hub 2.8.0`, `bitsandbytes 0.51.0`, `24 GiB` `/dev/shm` mounted `noexec`, `$0.06` spend, terminated immediately to `Active Pods: 0`):

- **`noexec` `/dev/shm` Hub Kernels Fix:** Detected `noexec` cache mounts automatically and set `USE_HUB_KERNELS=NO` + `HF_XET_CACHE=<cache_dir>/xet`, preventing `transformers`/`kernels` from crashing on `dlopen()` of downloaded `.so` kernels inside `/dev/shm`.
- **Live BitsAndBytes NF4 Quantization (`--quantize nf4`, `cpu_offload=False` & `True`):**
  - Fixed device mismatch crash (`vae` left on CPU when `--quantize nf4` ran without `--cpu-offload`) via `_move_unquantized_components_to_device()`.
  - **`SANA 1.5 1.6B` NF4 (`cpu_offload=False`):** `6,417.6 MiB` peak VRAM (`6.3 GiB`, down from `10.1 GiB` unquantized); with `--cpu-offload`: **`2,394.3 MiB` (~`2.3 GiB` VRAM)**.
  - **`Animagine XL 4.0` NF4 (`cpu_offload=False`):** **`3,236.0 MiB` (`3.16 GiB`, down from `8.5 GiB` unquantized)**; live `from_pipe` NF4 masked inpainting completed in **`1.12s`** at `3,236.2 MiB` VRAM.
- **Live Sharded `hub/blobs/<2hex>/<sha>` Cache Eviction Proof:** Fixed `_evict_model_cache_locked()` to walk leaf files recursively (preserving `.huggingface-shared-blobs` and sibling blobs referenced by remaining snapshots in shared 2-hex shard directories). Swapping `SANA 1.5` (`9.73 GB`) -> `Animagine XL 4.0` (`6.94 GB`) kept `/dev/shm` at **`6.94 GB used / 18.06 GB free`** instead of accumulating `~16.7 GB`.
- **Warm Pipeline Preservation on Unsupported Mode:** Requesting `inpaint` on `SANA 1.5` now fails fast with HTTP `422` (`ValueError`) without evicting the loaded `SanaPipeline` from VRAM.
