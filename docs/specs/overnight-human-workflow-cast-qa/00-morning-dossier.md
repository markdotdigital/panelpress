# 00 — Overnight Cast-Sheet Adherence & Human-Workflow Dossier

**Branch:** `feat/overnight-human-workflow-cast-qa` (hot-deployed live)  
**Objective:** Iterate in the highest-value way on **cast-sheet quality, downstream panel adherence, VLM QA calibration, and real human conversational comic creation** — using real dumb-human comic runs and empirical shootouts as the diagnostic medium, fixing every caught product defect before continuing, and locking all fixes into permanent regression tests.  
**Text / VLM Constraint:** Strictly abliterated writer & VLM model (`huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo`) across all live runs.

---

## 1. Dossier Contents (Unabridged Track Documents)

1. **[01 — Draw Things Model & LoRA Empirical Shootout](01-drawthings-model-lora-shootout.md)** — 9-render fixed-seed matrix across 4 checkpoints (`nova_anime_xl`, `wai_shuffle_noob`, `z_image_turbo_1.0`, `qwen_image_2.1_turbo`) and 3 LoRAs (`dmd2`, `sdxl_lightning_8_step`, `fix_hands_slider`), fixing DMD2/Lightning CFG fry and cross-architecture LoRA bleed.
2. **[02 — A/B/C Cast-Sheet Shootout & Downstream Adherence Analysis](02-ab-cast-sheet-shootout.md)** — 12 cast sheets + 12 clean unconfounded Qwen 2.1 Kontext panels across Strategy A (1-View Hero Portrait), Strategy B (1-Pass 3-View Turnaround), and Strategy C (2-Stage Stitched `1920×1024`), proving why 3-view turnarounds eliminate front-pose lock and fixing 5 core reference-adherence bugs.
3. **[03 — VLM QA Calibration & Dedicated 6-Point Cast-Sheet QA Gate](03-vlm-qa-calibration-and-cast-sheet-qa.md)** — Hybrid deterministic studio-white CV figure/row counter + 6-point Cast-Sheet VLM QA (`POST /cast/{id}/sheet/qa` + 1-click "Audit Sheet" UI button), plus calibrated multi-reference Panel VLM QA with twin-clone detection and honest limits of 35B MoE VLMs.
4. **[04 — Human-Workflow Comic Dogfooding & Complete Bug / Regression Ledger](04-human-workflow-comics-and-bug-ledger.md)** — Full before/after narrative across baseline + upgraded dumb-human comics and the complete 16-bug / 21-test permanent regression ledger.

---

## 2. Executive Findings (What Actually Makes Cast Sheets & Adherence Succeed)

1. **Direct Causal Proof — Bad Cast Sheets Poison Downstream Panels:**
   - Stretching `YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet` to `1344×768` caused 4–5 duplicate clones 100% of the time (`3/3`), and passing an uncropped 5-view sheet to `Qwen-Image-2.1` directly generated **twin cloned Detective Decks** in `blade-runner-noodle-stand` `p1_s1`.
   - Keeping `zimage_charsheet` at native `1024×1024`, auditing every sheet with our new **CV + 6-point VLM Cast-Sheet QA** (`100%` accuracy across 16+ real sheets), and auto-cropping defective `>=4`-figure or `>=2`-row sheets down to a single clean Row-1 Front figure before `Qwen-Image` (unified across both Draw Things and Tiiny in Wave 12, including horizontal row-gutter splitting for 2-row sheets) eliminated twin-clone bleed on `blade-runner-noodle-stand` `p1_s1` (**`92 PASS`, 9.8/10 visual**).
2. **3-View Turnarounds Beat 1-View Portraits on Downstream Side-Profile Two-Shots:**
   - In the clean unconfounded A/B/C shootout (`ab-cast-sheet-shootout`), **Strategy B (1-Pass 3-View Turnaround on `qwen_image_2.1_turbo`, `1344×768`, ~65s)** won overall speed/quality (**9.68/10 mean** vs **9.20/10** for 1-View Hero Portrait), while **Strategy C (2-Stage Stitched `1920×1024`, ~160s)** achieved **9.9/10** sheet consistency across Front, Side, and Back (preserving asymmetric cybernetic left forearms even in the Back view!).
   - Critically, this only worked once we fixed `has_attire_change` false-positive `head_only` cropping (which had been throwing away full 3-view turnarounds whenever canonical outfits like `"jacket"` or `"hoodie"` were mentioned) and auto-upgraded implicit Draw Things SDXL defaults (`nova_anime_xl`) to `qwen_image_2.1_turbo` whenever cast sheets exist.
3. **Human-First Conversational Showrunner Beats Monolithic One-Shot Prompts:**
   - Real casual users want quick back-and-forth pitches (25s, 0 tools), mid-stream edits (*"actually give deck a tiny neon umbrella too"*), and reliable turn execution without phantom `cast/*.png` 404s, 5-chunk validation errors, empty composites, zero-tool render hallucinations, or silent Protected Node engine mismatches.
4. **Honest Engineering Boundaries:**
   - Protected Node human-only approval (`AGENTS.md` Invariant #3) remained 100% intact throughout the overnight run.
   - 35B MoE VLMs (`Huihui-Ornith`) excel at semantic/count/species/layout/twin-clone/hand defects once calibrated, but remain lenient on high-contrast CFG fry — which is why deterministic adapter knob guards (`has_dmd2` → `LCM/4/1.0`, `has_lightning` → `Euler A Trailing/8/1.5`) remain mandatory.

---

## 3. Live Showcase Projects Preserved in Studio UI

All projects below are preserved intact in the live studio workspace for direct morning review:

| Project Slug | Role / Track | Key Highlight |
|---|---|---|
| `dt-model-lora-shootout` | Model & LoRA Matrix | 9 fixed-seed renders + 2 composited B5 pages (`qwen_image_2.1_turbo` 96/100 winner; fixed `dmd2` 15.35s 82/100). |
| `ab-cast-sheet-shootout` | A/B/C Cast-Sheet Shootout | 12 cast sheets + 12 unconfounded Qwen Kontext panels + 3 composited B5 pages (1-View vs 1-Pass 3-View vs 2-Stage Stitched). |
| `red-hood-neon-delivery-v1` | Baseline Pre-Upgrade Comic | Preserved "before" artifact showing SDXL cast-sheet drop & Red+Wolf fusion in `p1_s4`. |
| `cinderella-midnight-rideshare` | Upgraded Dumb-Human Comic #1 | Blonde Cinderella (`95 PASS`) + grumpy raccoon driver (`95 PASS`) + rolling pumpkin 1-star gag composited B5 page. |
| `blade-runner-noodle-stand` | Upgraded Dumb-Human Comic #2 | Live proof of 5-view sheet → twin-clone bug → Wave 9 VLM catch (`38 FAIL`) → Wave 9 auto-crop fix (`92 PASS`, 9.8/10 graphic novel page!). |
| `three-pigs-hoa-inspection` | Upgraded Dumb-Human Comic #3 | Pixar-grade `marcus_wolf` `1024×1024` 3-view (`96 PASS`) + neutralized 2-row `barnaby_pig` + 4/4 Qwen panels (`92/93/92/95 PASS`) → 10/10 composited B5 page! |
| `starship-coffee-mutiny-v2` | Upgraded Dumb-Human Comic #4 | Wave 11 live proof: auto-selected default engine without user hint, 2/2 perfect 3-view `1024×1024` cast sheets (`96/96 PASS`, `cv=3/1`), 4/4 Qwen panels (`92/92/92/92 PASS`), 10/10 composited B5 page (identical Kirkwood + BEEP-9 + red HR lanyard across every panel!). |
| `midnight-ramen-cat-test` | Prior Diagnostic Re-Verified | Cast-Sheet QA catches broken 6-cat grid (`58 FAIL`) & opaque ghost (`58 FAIL`); Tiiny `p1_s1` renders cleanly (`72.9s`). |

---

## 4. Commit Log & Verification Gates (`feat/overnight-human-workflow-cast-qa`)

- `37e3653` — Waves 1–5: Cast-sheet adherence, LoRA knob guards, dual-role Tiiny guard, abliterated VLM/chat preference, Cast-Sheet QA API + UI, human-first Showrunner.
- `7c8118e` — Wave 6: Auto-upgrade SDXL default to Qwen 2.1 with cast refs, preserve 3-view turnarounds on canonical wardrobe, block phantom `sheet_paths`, Vitest coverage.
- `be377a9` — Wave 7: Deterministic CV figure/row counter for Cast-Sheet QA, 5+ chunk merge, `_ensure_renders_before_composite`.
- `9266f13` — Wave 8: Tiiny Qwen-Image ref/token/timeout budget (`512px`, `9216` tokens, `420s`), Z-Image timeout fallback, character prose template.
- `f447ab3` — Wave 9: `zimage_charsheet` native `1024×1024` turnaround lock, Tiiny defective-sheet auto-crop, Panel VLM `subject_count` + `twin_clone_detected`.
- `db1ff8e` — Wave 10: Zero-tool Showrunner hallucinated `"rendered and composited"` detector & verification retry.
- `321eebe` — Wave 11: Expose `default_image_engine` in Showrunner system prompt + unmistakable `⏸️ Plan staged & paused` header.
- `0775594` — Morning Dossier (00..04) + clean-room test fixture scrub.
- Wave 12 (Adversarial Review Hardening): Fixed 2-row horizontal gutter splitting in `extract_single_subject_ref_for_kontext()` (previously left 2 stacked figures on `2×3` grids), unified Draw Things & Tiiny Kontext reference preparation (`prepare_kontext_reference_images()`), prioritized unambiguous portrait/turnaround geometry in `_infer_cast_sheet_layout()` + `CastBibleModal`, fixed cold-cache & QA auto-reroll SDXL→Qwen upgrade, hardened paused-plan banner trigger against story words like `"approval"`, stripped markdown emphasis (`*BEEP.*`) in comic lettering, and cleaned up `is_non_human_subject()` (removed hardcoded test name, added raccoon/rabbit/human-surname handling).

All 4 `AGENTS.md` verification gates passed (`ruff`, `PANELPRESS_E2E_STRICT=1 pytest` zero skips, `python -O` suite, and frontend `typecheck` + `test` + `build`).
