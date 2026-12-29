# Verification Receipts & Live Showcase Issues (04)

## 1. Live Showcase Issues Produced End-to-End

Three full showcase issues were generated live against the rebuilt PanelPress container using real Draw Things rendering (Apple Silicon), real local TTS synthesis (24-voice OpenAI-compatible backend), VLM-hybrid Page Critic review, Audio Drama WAV mastering, and 300 DPI Tankobon PDF export.

### Showcase 1 — *The Brass Meridian* (`showcase-ligne-claire-clocktower`)
- **Driver:** REST API
- **Style & Chrome:** `ligne_claire_euro` · `european_clean` · LTR
- **Templates:** P1 `l_shape_anchor_4panel` (4 slots) · P2 `panorama_and_beats_5panel` (5 slots)
- **Model:** `flux_3_klein_q8p.ckpt` (`16` steps, `CFG 1.0`, `DDIM Trailing`)
- **Voices:** `bm_george` (Inspector Henri) & `af_bella` (Clara)
- **Quality & Critic:**
  - All 9/9 slots passed local QA (`92/100`). P2 `s2` was re-rolled once (`seed=9912`) to eliminate two tiny baked-in gibberish speech bubbles.
  - **P1 Critic (`vlm_hybrid`):** `passed=True`, **`100/100`**, `0` issues.
  - **P2 Critic (`vlm_hybrid`):** `passed=False`, **`92/100`**, 1 issue flagged: `awkward_or_misspelled_sfx`. *(Visual QA confirmed both composite PNGs are spotless; `passed=False` reflects the single VLM SFX phrasing flag.)*
- **Artifacts:**
  - `page_001.png` (`3,695,301` bytes) · `page_002.png` (`4,019,556` bytes)
  - `showcase-ligne-claire-clocktower.pdf`: `1,042,906` bytes, `2` pages, `MediaBox [0 0 307.2 435.84]`, **`300.00 × 300.00` DPI** (from `1280×1816` RGB)
  - `showcase-ligne-claire-clocktower_audio_drama.wav`: `1,305,684` bytes, `24000 Hz`, mono, 16-bit PCM, `652,820` frames, **`27.201s`** (`10` beats: `7` spoken + `3` SFX, `warnings=[]`)

### Showcase 2 — *Crimson Lantern Bridge* (`showcase-ukiyoe-storm-bridge`)
- **Driver:** REST API
- **Style & Chrome:** `ukiyoe_woodblock` · `woodblock_double` · RTL
- **Templates:** P1 `full_bleed_splash_1panel` (1 slot) · P2 `diagonal_shonen_clash_5panel` (5 slots)
- **Model:** `anima_turbo_1.0_q8p.ckpt` (`10` steps, `CFG 1.0`, `Euler A Trailing`, **`16.3–29.7s`/panel** on Apple Silicon after `cee7937`)
- **Voices:** `am_michael` & `af_heart`
- **Quality & Critic:**
  - All 6/6 slots passed local QA (`92/100`). Lettering was polished with zero panel re-renders (`SPLASH!` contrast fix, `SHING!` aligned to katana edge, `KABOOM!` centered inside wave crest).
  - **P1 Critic (`vlm_hybrid`):** `passed=True`, **`68/100`**, 4 warnings: `CLIPPED_SFX`, `BALLOON_TAIL_OVERLAP`, `CAPTION_LEGIBILITY`, `SPLASH_BALLOON_PLACEMENT`. *(Notable cross-page VLM variance: the critic flagged page 2 details while auditing page 1's single splash.)*
  - **P2 Critic (`vlm_hybrid`):** `passed=True`, **`84/100`**, 2 warnings: `SFX_CLIP`, `BALLOON_TAIL_AMBIGUITY`.
- **Artifacts:**
  - `page_001.png` (`3,104,316` bytes) · `page_002.png` (`3,091,624` bytes)
  - `showcase-ukiyoe-storm-bridge.pdf`: `751,368` bytes, `2` pages, `MediaBox [0 0 307.2 435.84]`, **`300.00 × 300.00` DPI** (from `1280×1816` RGB)
  - `showcase-ukiyoe-storm-bridge_audio_drama.wav`: `810,574` bytes, `24000 Hz`, mono, 16-bit PCM, `405,265` frames, **`16.886s`** (`7` beats: `4` spoken + `3` SFX, `warnings=[]`)

### Showcase 3 — *Midnight Express* (`showcase-risograph-neon-express`)
- **Driver:** **60-tool MCP HTTP server** end-to-end (`resources/read panelpress://catalog/styles`, `prompts/get`, `apply_style_preset`, `update_page_slots`, `render_slot`, `composite_page`, `run_page_critic`, `get_project_diagnostics`, `export_audio_drama`, `export_issue`)
- **Style & Chrome:** `risograph_zine` · `riso_offset` · LTR
- **Template:** P1 `spotlight_center_5panel` (5 slots)
- **Model:** `qwen_image_2.1_turbo_q8p.ckpt` (`8` steps, `CFG 1.0`, `DDIM Trailing`, `70.2–98.4s`/panel)
- **Voices:** `af_nova` & `am_echo`
- **Quality & Critic:**
  - MCP `get_project_diagnostics` reported `slots_rendered: "5/5"`, `slots_qa_passed: "5/5"`, `composited: true`, `critic_passed: true`, `critic_score: 52` (`exports.pdf_path: null` only because `export_issue` ran after diagnostics).
  - **P1 Critic (`vlm_hybrid`):** `passed=True`, **`52/100`**, 6 warnings: `STYLE_MISMATCH`, `PALETTE_DRIFT`, `BALLOON_GUTTER_OVERLAP`, `BALLOON_TAIL_AMBIGUITY`, `HAIR_LENGTH_INCONSISTENCY`, `SFX_PLACEMENT`.
  - **Honest Visual Finding:** `qwen_image_2.1_turbo_q8p.ckpt` rendered the center spotlight (`s3`) in crisp cel-anime style while perimeter portraits (`s2`, `s5`) leaned photorealistic because individual slot prompts did not pin identical medium anchors; `s3`'s balloon also crowds the gutter and `ZZZT!` floats high in `s4`. This is a valuable prompt-templating insight for future multi-slot risograph generation.
- **Artifacts:**
  - `page_001.png` (`3,718,173` bytes)
  - `showcase-risograph-neon-express.pdf`: `409,991` bytes, `1` page, `MediaBox [0 0 307.2 435.84]`, **`300.00 × 300.00` DPI** (from `1280×1816` RGB)
  - `showcase-risograph-neon-express_audio_drama.wav`: `815,592` bytes, `24000 Hz`, mono, 16-bit PCM, `407,774` frames, **`16.991s`** (`6` beats: `4` spoken + `2` SFX, `warnings=[]`)

### Cross-Showcase Audio & Print Summary

| Showcase | Pages | Template(s) | Model | PDF Bytes | PDF DPI | WAV Duration | Beats (Spoken / SFX) | Warnings |
| :--- | ---: | :--- | :--- | ---: | :--- | ---: | :--- | ---: |
| *The Brass Meridian* | 2 | `l_shape_anchor_4panel`, `panorama_and_beats_5panel` | `flux_3_klein_q8p.ckpt` | 1,042,906 | `300.00 × 300.00` | `27.201s` | 10 (`7` / `3`) | `0` |
| *Crimson Lantern Bridge* | 2 | `full_bleed_splash_1panel`, `diagonal_shonen_clash_5panel` | `anima_turbo_1.0_q8p.ckpt` | 751,368 | `300.00 × 300.00` | `16.886s` | 7 (`4` / `3`) | `0` |
| *Midnight Express* | 1 | `spotlight_center_5panel` | `qwen_image_2.1_turbo_q8p.ckpt` | 409,991 | `300.00 × 300.00` | `16.991s` | 6 (`4` / `2`) | `0` |

## 2. `AGENTS.md` §5 Required Verification Gates

All four repository merge gates passed after the final code/test fixes (`a32901e`, `ccb8bf5`, `52028f9`):

| Gate Command | Result | Duration / Notes |
| :--- | :--- | :--- |
| `uv run ruff check src tests` | **PASSED** (`All checks passed!`) | Clean lint across `src/` and `tests/` |
| `PANELPRESS_E2E_STRICT=1 uv run pytest -v` | **PASSED** (`873 passed, 0 failed, 0 skipped`) | `369.48s`; 1 Starlette httpx deprecation warning |
| `uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py` | **PASSED** (`123 passed, 0 failed`) | `83.29s`; invariants enforced without `assert` |
| `npm --prefix frontend run typecheck && npm --prefix frontend test && npm --prefix frontend run build` | **PASSED** (`0` TS errors, `15/15` Vitest files / `134/134` tests, Vite build `index-Dp99Bgu7.js`) | `989ms` production bundle into `src/panelpress/static/` |

### Live Container Deployment & Smoke Verification
Rebuilt (`docker build -t panelpress:latest`) and restarted cleanly with `ccb8bf5` active (preserving persistent volumes and human approval lease state):
- `GET /` → `HTTP 200` (serves `/assets/index-Dp99Bgu7.js` and `/assets/index-CgckKfhe.css`)
- `GET /assets/index-Dp99Bgu7.js` → `HTTP 200`
- `GET /api/health` → `ok: true`, `24` templates, `51` template aliases
- `GET /api/styles` → `ok: true`, `20` presets (all retaining `"gutter_color": "#F4F5F8"`)
- `GET /mcp` → `ok: true`, `tools_count: 60`, `resources_count: 4`, `prompts_count: 4` (zero engine CRUD/approval tools)
- `GET /api/engines` → local Draw Things online with `anima_turbo_1.0_q8p.ckpt` and existing 24h human lease intact (`approved: true`, `granted_by: "human_ui"`, `~22.9h` remaining); local TTS online with `24` voices; local NPU online.

### Bug Caught Live & Resolved Before Close-Out
- **`ExportAudioDramaResponse` schema mismatch (`ccb8bf5`):** Live showcase testing caught that `frontend/src/types/api.ts` and `ComicPlayerModal.tsx` expected `output_path`/`download_url`/`bytes` instead of the real backend payload (`audio_path`, `audio_url`, `spoken_count`, `sfx_count`, `duration_sec`, `beat_count`, `sample_rate`, `warnings`). Fixed, rebuilt, re-verified via Vitest + Vite, and redeployed live.
- **MCP Resource URI doc alignment (`52028f9`):** Updated `skills/panelpress/SKILL.md` to match the exact registered URIs (`panelpress://catalog/styles`, `panelpress://catalog/templates`, `panelpress://catalog/craft`, `panelpress://projects`, `panelpress://projects/{slug}`).
- **Stale test count assertions & clean-room scrub (`a32901e`):** Updated 4 assertions to match `20` styles / `24` templates / `51` aliases and scrubbed personal engine ID examples in `mcp_server.py` and `test_voices_and_audio_mix.py`.

## 3. Clean-Room Hygiene, Cloud Spend & Disk Safety

- **Clean-room scan (`git diff main`):** Clean — zero committed private mesh IPs (`100.x.y.z`), zero personal machine hostnames, zero credentials/tokens, zero local scratch file links.
- **Cloud GPU teardown (`runpod-e2ee status`):** `Balance: $8.68 | Burn Rate: $0.000/hr | Active Pods: 0` (total billed: **`$0.07`**, cap was `$3.50`).
- **Workstation disk floor (`df -h /System/Volumes/Data`):** **`29 GiB` free** (well above the `15 GiB` safety floor).

## 4. Recommended Next Iterations for Mark
1. **Interactive Chrome spot-check:** Open the Studio UI once in desktop & mobile Chrome to visually click through `StylePresetGallery`, `TemplateMiniPreview`, the 3-channel Watch mixer + `export-audio-drama-btn`, `CastBibleModal` voice controls, and `?` shortcuts modal (automated headless Chrome hit macOS `EPERM` on `DevToolsActivePort`).
2. **Pin medium anchors for Qwen multi-slot pages:** When generating multi-slot `risograph_zine` pages on `qwen_image_2.1_turbo_q8p.ckpt`, inject explicit shared negative/medium anchors (`"NOT photorealistic, flat 3-ink screenprint"`) across all slots to eliminate the Showcase 3 center-vs-perimeter style split.
3. **Optional Anima Aesthetic 1.1 test:** `anima_aesthetic_1.1_q8p.ckpt` is already registered in `PACK_MODEL_SPECS` and `model_registry.yaml`; downloading it when extra SSD headroom is available unlocks higher-detail non-turbo `32`-step renders.
4. **Optional external `sfx_endpoint`:** Wire a dedicated GPU audio host to `extra.sfx_endpoint` if specific hero scenes ever warrant AudioLDM2/ElevenLabs foley over the `~5.2 ms`/cue offline `sfx_synth.py` v2 default.
