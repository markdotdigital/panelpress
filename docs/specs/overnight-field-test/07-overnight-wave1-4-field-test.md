# 07 — Overnight Wave 1–4 Field Test & Iteration Log

**Date:** 2026-12-14  
**Scope:** Continuous end-to-end production stress-test, bug discovery, remediation, full verification gating, commit-to-`main`, and live container deployment across all Waves 1–4 of PanelPress Studio.  

---

## 1. Executive Summary & Overnight Commit Ledger

Across 5 structured build-produce-audit-fix-deploy cycles (`02:24–10:55 EST`), PanelPress went through live real-world comic production, real Desktop (`1440×900`) and Mobile (`390×844`) browser UX testing, multi-model rendering shootouts, and strict verification gates before every commit to `main`.

| Cycle | Focus | Commit (`main`) | Key Outcome | Strict Pytest Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Cycle 1** | Wave 3 exports audit, NPU shootout, genre/registry/hair-lock bugs | `66573c8` | Fixed composite genre scoring tie (`48.0`), checkpoint metadata enrichment, `canonical_hair_lock` visor/collar stop-words, & `sampler_defaults` fallback | `675/675` passed |
| **Cycle 2** | Desktop & Mobile browser UX gauntlet (`1440×900`, `390×844`) | `237275a` | Hardened `PanelQuickDrawer` SSE lock & non-image filtering, mobile TopBar/Onboarding wrap, `B5Canvas` ModePill clearance, & Cinema scaling | `675/675` passed (+`105/105` Vitest) |
| **Cycle 3A** | Live 8-page `vice_sunset_gta` heist chapter (`neon-heat-ch1`) hardening | `257bf12` | Added Tiiny timeout half-open circuit recovery, hyphen/underscore cast dedup, `502` upstream error mapping, & location telemetry model fix | `679/679` passed |
| **Cycle 3B** | Multi-char prompt compilation, cover balloon & folio header fixes | `fe9c63d` | Routed `tiiny_ai` through `_compile_prompts()`, kept `canonical_hair_lock` active on T2I models, normalized `PAGE X` headers, added cover balloon warning | `681/681` passed |
| **Cycle 4A** | Apple Silicon local MLX & Qwen3-TTS bounded LRU memory eviction | `0551369` | Bounded `OrderedDict` LRU caches (`max_cached_models=1` default) + unified/MPS/CUDA cache reclamation + shared helpers in `adapters/base.py` | `685/685` passed (`113/113` `python -O`) |
| **Cycle 4B** | Live 6-page `bw_noir_manga` RTL chapter (`shadow-station-ch1`) | *(verified live)* | `3/3` monochrome cast sheets (QA 90), `22/22` panels, 6 Page Critics (`rtl_ok=True`), `<Manga>YesAndRightToLeft</Manga>` CBZ, RTL Webtoon & TTS | — |
| **Cycle 5** | Cold-cache `PanelQuickDrawer` engine model fetch & live browser re-audit | `eb662ec` | Auto-fetches & filters image-only models on unprobed non-default engines without manual `EnginesDrawer` probing; live browser check `0` errors | `685/685` passed (`106/106` Vitest, `113/113` `python -O`) |

---

## 2. Hardware & Protected Node Audit

- **Local macOS Draw Things Node:** Human 24h approval lease remained valid throughout (`granted_by="human_ui"`), AC power connected with ample unified memory, **however** `lid_closed: true` with `require_lid_open: true` kept `ProtectedNodeGate` fail-closed (`Node lid is closed (clamshell sleep risk)` -> `eligible: false`). Per `AGENTS.md` §3, the security gate was strictly respected and re-probed before Cycles 1, 3, and 4 without bypass.
- **Tiiny NPU Engine (`tiiny_ai`):** Online throughout (`81/88` NPU headroom used, `7` units free), co-hosting `orcarouter/Qwen4-35B-A3B-Uncensored` (48), `Tongyi-MAI/Z-Image-Turbo` (23), `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (8), `Qwen/Qwen3-Embedding-0.6B` (1), and `PaddlePaddle/PP-OCRv6-Medium` (1), plus on-demand `YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet` (23) and `abenzerps/Qwen-Image-2.1-Uncensored-Quantized` (52).
- **Staging Container Host:** Container rebuilds across all 5 deploy cycles held steady container host disk usage via tarred release archives and `docker image prune -f`.

---

## 3. Cycle-by-Cycle Engineering Findings & Live Proof

### Cycle 1 — Wave 3 Export Audit, Multi-Model Shootout & Registry Fixes (`66573c8`)
1. **Wave 3 Exports Verified Live:**
   - `gilded-tempest-ch1` (10p): `export/cbz` returned `200 OK` with `FrontCover` + 9 `Story` pages (`1280×1816`) and `comic_info_xml_valid: true`; `export/webtoon` (`mode="panels"`) produced `38` slices (`501px`–`1253px` height at `800px` width, zero clipped edges on visual inspection).
   - `after-hours-amalfi` (6p): `export/webtoon` (`mode="pages"`) returned `200 OK`, `6` slices (`800×1163`).
2. **Multi-Model NPU Shootout (`overnight-tiiny-shootout-v1`):**
   - `Tongyi-MAI/Z-Image-Turbo` averaged `~47.6s/panel` (VLM QA `80/80/45` where the dropped hairline on `s3` exposed missing hair-lock enforcement in human prompts).
   - `abenzerps/Qwen-Image-2.1-Uncensored-Quantized` rendered dual-cast reference panels (`p1_s4`, ~10m on NPU) at VLM QA `84` with 1:1 likeness to both cast sheets.
3. **Code Defects Fixed (`66573c8`):**
   - `model_registry.py`: `_resolve_genre_keys()` now tokenizes compound/freeform genres (e.g. `cyberpunk_noir` -> `cyberpunk` + `noir`) so `GET /api/engines/.../models?genre=cyberpunk_noir` ranks `flux_3_klein_q8p.ckpt` (`87.0`), `wai_shuffle_noob_f16.ckpt` (`83.4`), and `z_image_turbo_1.0_q8p.ckpt` (`82.8`) accurately instead of tying at `48.0`.
   - `model_manager.py` + `api/engines.py`: Restored explicit `illustrious` / `pony` / `noobai` sub-families in `classify_model_family()`, enriched installed entries with registry `default_steps` / `default_cfg` / `default_sampler`, and auto-populated `vram_gb` headroom from `cached_probe()`.
   - `charsheet_kit.py` + `showrunner.py`: Prevented visor/crown accessory phrases from polluting `canonical_hair_lock`, expanded `_ITEM_WORD_STOP`, and caught empty hair locks before render.
   - `render_service.py`: Replaced hardcoded `steps=24 / cfg=5.5` fallback with registry `sampler_defaults` (`Z-Image-Turbo` -> `8 / 1.0`).

### Cycle 2 — Real Browser UX Gauntlet & Remediation (`237275a`)
Audited live UI in Chromium at `1440×900` (Desktop) and `390×844` (Mobile):
1. **Drawer SSE Reset & Filter Gaps:** `PanelQuickDrawer.tsx` now guards dirty edits with `initKeyRef`, filters non-image checkpoints (LLM/TTS/OCR) out of non-default engine dropdowns (`slice3.ts`: `isNonImageModelName` extended for `qwen4|qwen3-|orcarouter/|qwen2\.5|pp-ocr|-ocr`), computes `resolveEngineMaxRefs` for local NPU/Draw Things/ComfyUI adapters, frames cast thumbnails with `object-cover object-top`, and enforces `min-h-[40px]` touch targets.
2. **Mobile `390×844` Overflow Fixes:** Wrapped `OnboardingWizardModal` footer (`flex-col sm:flex-row`), compacted `TopBar` labels/widths so all 6 controls stay inside `6..384px`, cleared `B5Canvas` controls above the floating `ModePill` (`pb-16`), and added CSS container-query `1280/1816` scaling to `ComicPlayerModal`.
3. **Deduplication & Banner Accuracy:** `EnginesDrawer` deduplicates redundant headroom error strings, and `App.tsx` renders `resolveEngineImageModel()` on `role="both"` engines. Verified live via headless browser check: `0` console errors, `0` HTTP 4xx/5xx errors, all 4 scenarios `PASS`.

### Cycle 3A & Cycle 3B — 8-Page `vice_sunset_gta` Chapter (`neon-heat-ch1`, `257bf12`, `fe9c63d`)
Produced a complete 8-page chapter (`front_cover_hero`, 6 distinct interior layouts, `back_cover_dossier`) via natural conversational Showrunner turns (`orcarouter/Qwen4-35B-A3B-Uncensored`) with 3 cast profiles (`camila-reyes`, `dante-mercer`, `slick-eddie-bell`) + `rooftop-lounge` location, `31/31` `Z-Image-Turbo` panel renders (~47.7s–50.2s each), 8 Page Critics, 300-DPI PDF, CBZ, 26-slice Webtoon ZIP, 38-beat Play Comic script, and `Qwen3-TTS` synthesis.

**Root-Cause Fixes Landed Across Cycle 3A (`257bf12`) & Cycle 3B (`fe9c63d`):**
1. **Tiiny Transient Timeout Circuit Recovery (`tiiny.py`):** Extended probe timeouts (`1.2s->2.5s`, `1.5s->5.0s`), added `bypass_circuit=True` to manual probes, and allowed one half-open recovery retry when `TimeoutError` tripped the circuit while keeping HTTP 502 fail-fast locked.
2. **Cast ID Alias Deduplication (`charsheet_kit.py`):** Normalized hyphen vs underscore IDs and case-insensitive names in `upsert_character_profile` so multi-turn Showrunner updates never duplicate cast entries.
3. **Upstream Status & Telemetry (`api/projects.py`, `render_service.py`):** Returned HTTP `502` (not `500`) on upstream cast-sheet `RuntimeError`, and logged actual rendered image `res.model` on location plates.
4. **Why Multi-Character `Z-Image-Turbo` Panels Lost Hair Color (`render_service.py`, `tiiny.py`):**
   - `_compile_prompts()` previously compiled only `draw_things_grpc` and `comfyui`, sending `tiiny_ai` straight to bare `raw_pos` without hair locks, wardrobe locks, negative bans, or facial expression cues.
   - `_compile_comfyui_prompts()` suppressed `canonical_hair_lock` whenever `ref_labels` were attached (even on pure T2I checkpoints like `Z-Image-Turbo`).
   - `TiinyAdapter.render_panel()` ignored compiled `req.prompt` whenever `req.chunks` was populated.
   - **Live Proof (`neon-heat-ch1` polish pass):** Re-rendering `5/5` drifted panels (`p3_s3`, `p4_s4`, `p5_s5`, `p6_s1`, `p7_s2`) after `fe9c63d` produced 100% consistent wavy honey-blonde hair + white moto jacket + coral top on Camila alongside Dante and Slick Eddie.
5. **Lettering & Folio Normalization (`compositor/koma.py`, `showrunner.py`):** Converted mismatched leading `PAGE <n>` prefixes in interior headers to `SCENE <n>`, warned when balloons target cover templates, patched Page 1 cover balloons (`balloons: []`) + Page 4 `TCK` -> `CLICK` SFX (lifting Page 4 Critic `36 -> 52` with `sfx_spelling_ok=true`, Page 3 Critic `100/100`).

### Cycle 4A & Cycle 4B — Bounded LRU Model Caching (`0551369`) & 6-Page `bw_noir_manga` RTL Chapter (`shadow-station-ch1`)
1. **Cycle 4A Code Hardening (`0551369`):**
   - Extracted shared `resolve_max_cached_models()` and `release_accelerator_cache()` into `src/panelpress/adapters/base.py`.
   - Upgraded `MLXLocalAdapter` (`_lm_cache`, `_vlm_cache`) and `Qwen3TTSAdapter` (`_model_cache`) to thread-safe `OrderedDict` LRU caches (`max_cached_models=1` default, configurable via `engine.extra["max_cached_models"]` or env vars). Cross-cache eviction fires `gc.collect()` + MLX/MPS/CUDA cache reclamation **before** loading replacement weights so peak unified memory stays bounded (`4/4` new tests in `tests/test_adapter_lru_cache.py`).
2. **Cycle 4B Live Production (`shadow-station-ch1`, `bw_noir_manga`, `render_mode="bw_manga"`, `reading_direction="rtl"`):**
   - **Script & Cast:** 3 conversational Showrunner turns created all 6 pages (`22/22` slots, `0` cover balloons) and 3 monochrome characters (`kenji_sato`, `ren_tachibana`, `chief_kuroda`).
   - **Cast Sheets:** `3/3` generated on `YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet` (`score=90` each; `ren_tachibana` automatically self-healed `non_studio_background_corners`), strictly black-and-white manga ink/screentone with zero color bleed.
   - **Panels & Visual Check:** `22/22` panels rendered (`200 OK`, `45.4s–71.2s`), all 6 `1280×1816` pages crisp monochrome noir ink.
   - **RTL Pipeline Audit:**
     - `CBZ` (`shadow-station-ch1.cbz`, `12 MB`): `ComicInfo.xml` contains `<Manga>YesAndRightToLeft</Manga>`, `<BlackAndWhite>Yes</BlackAndWhite>`, `<Genre>bw_noir_manga</Genre>`, and typed `FrontCover` / `Story` / `BackCover` entries.
     - `Webtoon` (`shadow-station-ch1_webtoon.zip`, `18 MB`, `17` slices): visual inspection of `slice_002.png` verifies RTL panel sequencing (`p2_s2` top-right ahead of `p2_s1` top-left).
     - `PDF` (`3.0 MB`), `Play Comic` (`24` RTL-ordered beats), and `Qwen3-TTS` synthesis (`voice_mode="cast"`, `200 OK`) all verified.
   - **VLM + CV Page Critics (`reading_order_ok=True` on all 6 pages):** Page 1 `100` (`passed=True`), Page 2 `84` (`passed=True`), Page 3 `60`, Page 4 `60`, Page 5 `50` (accurately flagged non-canonical SFX `'WEE-WOO'` on `s1`/`s2` and `balloon_face_collision` `26.50%` on `s5` inset), Page 6 `82` (flagged `16.67%` back-cover inset overlap).

### Cycle 5 — Cold-Cache `PanelQuickDrawer` Fix (`eb662ec`) & Live Browser Verification
- **Fix:** `frontend/src/components/PanelQuickDrawer.tsx` now fetches per-engine checkpoints via `fetchEngineModels(engineId, { includeCatalog: false, includeVideo: false })` into `overrideModels` whenever opened on an unprobed non-default engine, keeping `quick-model-select` filtered to image checkpoints immediately on cold load without waiting for `EnginesDrawer`.
- **Browser Check (`/projects/shadow-station-ch1`, `1440×900`):** Verified cold navigation without probing, Pages 1/2/5 B&W RTL canvas rendering, automatic `GET /api/engines/.../models 200` on opening `PanelQuickDrawer`, image-only dropdown population (`Z-Image-Turbo`, `Qwen-Image-2.1`, `Z-Image-Turbo-CharacterDesignSheet`), `0` console errors, `0` HTTP 4xx/5xx responses.

---

## 4. Final Verification Gate Results (`eb662ec`)

All `AGENTS.md` §5 required checks ran **after the final code edit** and passed with zero skips:

| Check Command | Scope | Result |
| :--- | :--- | :--- |
| `uv run ruff check src tests` | Python lint across `src/` & `tests/` | **0 errors** (`All checks passed!`) |
| `PANELPRESS_E2E_STRICT=1 uv run pytest -v` | Full strict backend + E2E test suite | **685/685 passed** (`0` skipped, `306.45s`) |
| `uv run python -O -m pytest tests/test_core_store.py ... tests/test_adapter_lru_cache.py` | Domain exceptions, Fail-Fast Directive 5, Protected Node, LRU caches, Clean-Room Hygiene under `-O` | **113/113 passed** (`18/18` core store + `95/95` suites) |
| `npm --prefix frontend run typecheck` | TypeScript strict compilation (`tsc --noEmit`) | **0 errors** |
| `npm --prefix frontend test` | Frontend Vitest suite (`11` test files) | **106/106 passed** |
| `npm --prefix frontend run build` | Production Vite bundle (`src/panelpress/static/assets/index-Cc3ANpjT.js`) | **Built cleanly** (`854ms`) |

---

## 5. Non-Blocking Polish Follow-Ups Surfaced

1. **Redundant `SCENE N -- SCENE N:` Prefix (`compositor/koma.py`):** When Showrunner supplies `scene_header="PAGE 2 -- Scene 2: ..."`, normalizing leading `PAGE 2` to `SCENE 2` yields `SCENE 2 -- Scene 2: ...`. Strip duplicate trailing `Scene \d+[:\- ]*` after normalization.
2. **Remaining Non-Rerolled Insets in `neon-heat-ch1`:** Re-rolling `p1_s2`, `p4_s5`, and `p6_s4`/`p6_s5` (authored before `fe9c63d`) will align Camila's hair across every legacy inset on the live project.
3. **`shadow-station-ch1` Page 5 Polish:** Swapping `'WEE-WOO'` SFX on `p5_s1`/`p5_s2` to `'KRAKOOM'` / `'KLANG'` and nudging `p5_s5` / `p6_s2` balloons slightly lower will clear the two remaining Critic flags.
4. **Play Comic `tts` Enum Guard:** Direct API scripts should pass `voice_mode="cast"` or `"single"` (matching `SynthesizeRequest` literals).
