# 01 — Draw Things Model & LoRA Empirical Shootout

**Project Showcase Slug:** `dt-model-lora-shootout` (2 composited B5 pages, 9 live renders)  
**Test Prompt:** Standardized Goldilocks fairy-tale scene (*curly golden blonde hair, blue ribbon, sky-blue pinafore over white ruffled blouse, holding wooden spoon and steaming blue-and-white porcelain bowl of porridge, warm rustic wooden cottage kitchen with checkered curtains and morning sunbeams, modern graphic novel linework & warm cel shading*)  
**Seed:** `424201` (held constant across all 9 runs)  
**VLM Critic Model:** `huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo` (abliterated 35B MoE)

---

## 1. Full 9-Render Empirical Matrix

| # | Page / Slot | Checkpoint | LoRA(s) | Sampler / Steps / CFG | Size | Render Time | Baseline VLM Score | Human Adversarial Visual Grade | Visual Findings |
|---|---|---|---|---|---|---:|---:|---:|---|
| 1 | `p1_s1` | `nova_anime_xl_f16.ckpt` | None | `DPM++ 2M AYS` / `24` / `5.5` | `768×896` | 30.74s | 92 (PASS) | **82 (PASS)** | Clean anime style; minor extra small bowl on table. |
| 2 | `p1_s2` | `nova_anime_xl_f16.ckpt` | `sdxl_lightning_8_step_lora` | `DPM++ 2M AYS` / `8` / `2.5` *(pre-fix bug)* | `896×768` | 12.96s | **92 (FALSE POS!)** | **25 (FAIL)** | Severe stained-glass/melting artifacts, broken hands holding wooden sticks, no spoon. `DPM++ 2M AYS` + CFG `2.5` incompatible with Lightning. |
| 3 | `p1_s3` | `nova_anime_xl_f16.ckpt` | `dmd2_sdxl_4_step_lora` | `DPM++ 2M AYS` / `24` / `5.5` *(pre-fix bug)* | `896×768` | 32.39s | **92 (FALSE POS!)** | **40 (FAIL)** | Nuclear over-saturated CFG burn + double-ended mutant spoon. Missing DMD2 knob guard allowed 24 steps / CFG 5.5. |
| 4 | `p1_s4` | `nova_anime_xl_f16.ckpt` | `fix_hands_slider_lora` | `DPM++ 2M AYS` / `24` / `5.5` | `768×1152` | 40.91s | 92 (PASS) | **85 (PASS)** | Noticeably cleaner finger separation vs baseline; minor double-spoon quirk. |
| 5 | `p1_s5` | `wai_shuffle_noob_f16.ckpt` | None | `Euler A Trailing` / `24` / `5.5` | `768×1152` | 66.76s | **45 (FALSE NEG!)** | **88 (PASS)** | Crisp anime cel shading; baseline VLM hallucinated *"blue rectangular artifacts/tears"* from the porcelain bowl's Greek-key border. |
| 6 | `p2_s1` | `nova_anime_xl_f16.ckpt` | `dmd2_sdxl_4_step_lora` | **`LCM` / `4` / `1.0`** *(fixed knobs)* | `896×832` | **15.35s** | 92 (PASS) | **82 (PASS)** | Day-and-night transformation vs Run #3: soft storybook lighting, zero CFG burn, 2.1× faster than baseline. |
| 7 | `p2_s2` | `wai_shuffle_noob_f16.ckpt` | `fix_hands_slider_lora` | `Euler A Trailing` / `24` / `5.5` | `896×832` | 53.25s | 92 (PASS) | **90 (PASS)** | Cleanest SDXL hand anatomy and crisp anime cel shading. |
| 8 | `p2_s3` | `z_image_turbo_1.0_q8p.ckpt` | None | `Euler A Trailing` / `8` / `1.0` | `1024×960` | 77.95s | 95 (PASS) | **94 (PASS)** | Studio Ghibli / graphic novel quality, coherent 5-finger hands, rich cottage lighting. |
| 9 | `p2_s4` | `qwen_image_2.1_turbo_q8p.ckpt` | None | `DDIM Trailing` / `8` / `1.0` | `768×896` | 58.99s | 92 (PASS) | **96 (WINNER)** | Hand-inked graphic novel finish, exact prompt adherence, crisp hands, native reference-image support. |

---

## 2. Root-Cause Bugs Caught & Permanent Engineering Fixes

### 2.1 Missing DMD2 4-Step LoRA Knob Guard (`src/panelpress/adapters/drawthings_client.py`)
- **Symptom:** Pairing `dmd2_sdxl_4_step_lora` with default SDXL knobs (`DPM++ 2M AYS`, 24 steps, CFG 5.5) produced nuclear over-saturated CFG burn (Run #3, grade 40/100).
- **Fix:** Added `has_dmd2` detection in `normalize_drawthings_knobs()` enforcing `sampler = "LCM"`, `steps <= 4`, and `cfg_scale <= 1.0`. Verified live in Run #6 (`15.35s`, grade 82/100).

### 2.2 Broken SDXL-Lightning 8-Step LoRA Sampler & CFG Guard (`src/panelpress/adapters/drawthings_client.py`)
- **Symptom:** Prior `has_lightning` logic left `DPM++ 2M AYS` intact and capped CFG at `2.5`, producing melted stained-glass diffusion artifacts (Run #2, grade 25/100).
- **Fix:** Enforced `sampler = "Euler A Trailing"`, `steps <= 8`, and `cfg_scale <= 1.5` whenever a Lightning LoRA is attached.

### 2.3 Cross-Architecture SDXL LoRA Bleed into Qwen-Image / Z-Image (`src/panelpress/adapters/drawthings_client.py`)
- **Symptom:** If a slot or cast profile carried an SDXL LoRA (`fix_hands_slider`, `dmd2`, `sdxl_lightning`, `fooocus_inpaint`) and the panel rendered on `qwen_image_2.1` or `z_image_turbo`, incompatible SDXL LoRAs were forwarded to Draw Things.
- **Fix:** Filtered both inventory-tagged `sdxl` LoRAs and filename-matched SDXL/Pony/Illustrious/DMD2/fix_hands LoRAs out of Qwen-Image and Z-Image requests.

### 2.4 Transient Metal GC `Engine offline` gRPC Echo Drop (`src/panelpress/adapters/drawthings_client.py`)
- **Symptom:** Immediately after heavy Qwen-Image renders, a single `probe_drawthings()` gRPC Echo could transiently time out during Metal memory release, causing spurious HTTP `409 Engine offline`.
- **Fix:** Added 1 bounded retry (`0.25s` backoff, `2.5s` timeout) on transient `DrawThingsGrpcUnavailableError` in `probe_drawthings()`.

### 2.5 Hardcoded Hair-Color Bans in `UNIVERSAL_NEGATIVE` (`src/panelpress/models.py`)
- **Symptom:** `UNIVERSAL_NEGATIVE` hardcoded `blonde hair, pink hair, blue hair`, silently fighting fairy-tale and anime characters with blonde, pink, or blue hair (such as Goldilocks and Cinderella).
- **Fix:** Removed hardcoded hair-color bans from `UNIVERSAL_NEGATIVE`; character-specific hair bans belong solely in per-character `CastMember.negative_hair_bans`.

---

## 3. Recommended Production Model Routing Matrix

| Workload | Primary Draw Things Model | Knobs | Why |
|---|---|---|---|
| **Character Panels (with Cast Sheets)** | `qwen_image_2.1_turbo_q8p.ckpt` | `DDIM Trailing`, `8` steps, CFG `1.0` | Best visual fidelity (96/100) + true multi-reference identity conditioning. Now auto-selected when cast sheets exist and no explicit model override is set. |
| **Environment / Scenery Panels** | `z_image_turbo_1.0_q8p.ckpt` | `Euler A Trailing`, `8` steps, CFG `1.0` | Rich architectural depth, 94/100 visual grade, zero character-DNA pollution. |
| **Fast SDXL Drafts / Styling** | `nova_anime_xl_f16.ckpt` + `dmd2_sdxl_4_step_lora` | `LCM`, `4` steps, CFG `1.0` | 15s turnaround with clean storybook lighting once DMD2 knob guard is enforced. |
| **High-Precision SDXL Anime** | `wai_shuffle_noob_f16.ckpt` + `fix_hands_slider_lora` | `Euler A Trailing`, `24` steps, CFG `5.5` | Cleanest SDXL finger anatomy (90/100); note SDXL does not consume IP-Adapter reference sheets on Draw Things gRPC. |

---

## 4. Regression Coverage
Locked permanently in `tests/test_overnight_regressions.py`:
- `test_universal_negative_does_not_ban_hair_colors`
- `test_drawthings_dmd2_and_lightning_lora_knob_guards_and_sdxl_lora_filtering`
- `test_render_slot_auto_upgrades_sdxl_default_to_qwen_when_cast_sheets_exist`
