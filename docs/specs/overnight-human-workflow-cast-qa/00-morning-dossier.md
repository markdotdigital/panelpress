# 00 — Overnight Cast-Sheet Adherence & Human-Workflow Dossier

**Branch:** `feat/overnight-human-workflow-cast-qa` (hot-deployed live)  
**Objective:** Iterate in the highest-value way on **cast-sheet quality, downstream panel adherence, VLM QA calibration, and real human conversational comic creation** — using real dumb-human comic runs and empirical shootouts as the diagnostic medium, fixing every caught product defect before continuing, and locking all fixes into permanent regression tests.  
**Text / VLM Constraint:** Strictly abliterated writer & VLM model (`huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo`) across all live runs.

---

## 1. Dossier Contents (Unabridged Track Documents)

1. **[01 — Draw Things Model & LoRA Empirical Shootout](01-drawthings-model-lora-shootout.md)** — 9-render fixed-seed matrix across 4 checkpoints (`nova_anime_xl`, `wai_shuffle_noob`, `z_image_turbo_1.0`, `qwen_image_2.1_turbo`) and 3 LoRAs (`dmd2`, `sdxl_lightning_8_step`, `fix_hands_slider`), fixing DMD2/Lightning CFG fry and cross-architecture LoRA bleed.
2. **[02 — A/B/C Cast-Sheet Shootout & Downstream Adherence Analysis](02-ab-cast-sheet-shootout.md)** — 12 cast sheets + 12 clean unconfounded Qwen 2.1 Kontext panels across Strategy A (1-View Hero Portrait), Strategy B (1-Pass 3-View Turnaround), and Strategy C (2-Stage Stitched `1920×1024`), proving why 3-view turnarounds eliminate front-pose lock and fixing 5 core reference-adherence bugs.
3. **[03 — VLM QA Calibration & Dedicated 6-Point Cast-Sheet QA Gate](03-vlm-qa-calibration-and-cast-sheet-qa.md)** — Hybrid deterministic studio-white CV figure/row counter + 6-point Cast-Sheet VLM QA (`POST /cast/{id}/sheet/qa` + automatic self-healing in `render_cast_sheet()` + persisted `latest_sheet_qa` UI badge), plus calibrated multi-reference Panel VLM QA with twin-clone detection, `speaker_face_bboxes` multi-speaker attribution, and honest limits of 35B MoE VLMs.
4. **[04 — Human-Workflow Comic Dogfooding & Complete Bug / Regression Ledger](04-human-workflow-comics-and-bug-ledger.md)** — Full before/after narrative across baseline + Round 1 + Round 2 dumb-human comics (multi-character 2-char/3-char panels, mid-story wardrobe swap, 2-page continuity, 300 DPI Tankobon PDF export) and the complete **46-bug / 47-test** permanent regression ledger.

---

## 2. Executive Findings (What Actually Makes Cast Sheets & Adherence Succeed)

1. **Direct Causal Proof — Bad Cast Sheets Poison Downstream Panels, and Self-Healing Cast-Sheet QA Fixes Them Automatically:**
   - Stretching `YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet` to `1344×768` caused 4–5 duplicate clones 100% of the time (`3/3`), and passing an uncropped 5-view sheet to `Qwen-Image-2.1` directly generated **twin cloned Detective Decks** in `blade-runner-noodle-stand` `p1_s1`.
   - Keeping `zimage_charsheet` at native `1024×1024`, wiring **automatic CV + 6-point VLM Cast-Sheet QA with bounded self-healing** directly into `render_cast_sheet()` (Wave 13), and auto-selecting `portrait` for compact/short non-human characters (`prefers_portrait_charsheet()`) eliminated broken active sheets in the real human workflow: across all 3 Round 2 comics (7 cast members), **3 real defective sheets were caught & autonomously healed live** (`beast` 2-row → `96 PASS`, `crumb-4` 2×3 6-figure grid → `96 PASS`, `lady_tremaine` non-studio corners → `95 PASS`), delivering **7/7 active cast sheets at 95–96/100 PASS** with zero manual intervention and immediate UI status badges (`CastBibleModal`).
2. **3-View Turnarounds Beat 1-View Portraits on Downstream Side-Profile Two-Shots, While Per-Character `head_only` Unlocks Mid-Story Wardrobe Swaps:**
   - In the clean unconfounded A/B/C shootout (`ab-cast-sheet-shootout`), **Strategy B (1-Pass 3-View Turnaround on `qwen_image_2.1_turbo`, `1344×768`, ~65s)** won overall speed/quality (**9.68/10 mean** vs **9.20/10** for 1-View Hero Portrait), while **Strategy C (2-Stage Stitched `1920×1024`, ~160s)** achieved **9.9/10** sheet consistency across Front, Side, and Back (preserving asymmetric cybernetic left forearms even in the Back view!).
   - Critically, Round 2 stress-testing (`cinderella-gala-infiltration`) uncovered three interlocking wardrobe-swap defects: (a) major garment words (`gown`, `apron`, `spacesuit`, `tuxedo`, `armor`, `robe`, `cape`) were missing from `_KONTEXT_ORDINARY_WARDROBE_TOKENS`, (b) global `canonical_blob` matching let Character 2's canonical `"gown"` mask Character 1's swap into an `"evening gown"`, and (c) `extract_single_subject_ref_for_kontext()` bailed out on `832×1216` Hero Portraits (`w/h = 0.684 < 0.75` and `not has_col_split`) while naive substring matching on `"bra"` false-matched `"vibrant"`, `"braided"`, `"brass"`, and `"library"`!
   - Fixing all four (Waves 19–20) enabled live **mid-story wardrobe swaps** on `cinderella-gala-infiltration` Page 1 → Page 2: Ella's golden-blonde braided updo, teal ribbon, freckles, and face stayed 100% locked while cleanly swapping from a soot-smudged brown kitchen apron (Page 1) into a shimmering midnight-silver evening gown with sapphire sash and opera gloves (Page 2), even in shared 2-character scenes alongside Lady Tremaine's unchanged plum velvet Victorian gown!
3. **Multi-Character 2-Char & 3-Char Panels Scale Cleanly on Local NPU When Ref Budgets & Missing-Cast Guardrails Align:**
   - Scaling Tiiny `Qwen-Image-2.1` multi-reference budgets (`512/448/384px`, `9216/7680/6144` latent tokens, `540s` timeout for 2+ refs), batching multi-slot renders inside a single `tiiny_art_mode()` session (~50s saved per panel), and injecting missing `character_profile_ids` into prompts (Wave 14) delivered clean **2-character** (`beauty-beast-library-fine` `s3/s4/s5`, `cantina-bounty-handoff` `s4`, `cinderella-gala-infiltration` `p1_s2/p2_s1/p2_s4`) and **3-character** (`cantina-bounty-handoff` `s1` — armored bounty hunter + green alien smuggler + dome droid, **`93 PASS`**, zero species fusion or clones!) interaction panels.
4. **Head-Anchored Balloon Geometry + VLM `speaker_face_bboxes` Eliminates Misdirected Tails & Overlaps:**
   - Rebuilding automatic lettering placement (Waves 13, 14, 16) with `compute_fit_crop_window()` face remapping, head-adjacent candidates + upward head-crown guards, top-slice head isolation in merged skin/shirt blobs, compact-panel balloon-vs-caption non-overlap scoring, and VLM `speaker_face_bboxes` speaker-to-face attribution (overriding opposite-side pre-render `left`/`right` hints when diffusion flips character positions) fixed **12/12 balloons across Round 1's re-composited pages** and cleanly anchored every multi-speaker panel in Round 2.
5. **Human-First Conversational Showrunner & Persisted Human-Only Protected Node Security Boundary:**
   - Real casual users want quick back-and-forth pitches (25s, 0 tools), mid-stream edits, multi-page `composite_page(all_pages=True)`, automatic `"Caption"`/`"Narrator"` balloon-to-caption routing, and strict schema enforcement (`"required": ["chunks"]` in `write_page_panels`, zero duplicate-loop spin).
   - Protected Node human-only approval (`AGENTS.md` Invariant #3) remained 100% intact across all runs and now persists human-granted leases atomically (`0o600`) to `approvals.json` alongside `studio.local.yaml`, purging expired or tampered agent leases on startup while enforcing HTTP `403` on every non-human caller.
   - 35B MoE VLMs (`Huihui-Ornith`) excel at semantic/count/species/layout/twin-clone/hand defects once calibrated, but remain lenient on high-contrast CFG fry — which is why deterministic adapter knob guards (`has_dmd2` → `LCM/4/1.0`, `has_lightning` → `Euler A Trailing/8/1.5`) remain mandatory.

---

## 3. Live Showcase Projects Preserved in Studio UI

All projects below are preserved intact in the live studio workspace for direct morning review:

| Project Slug | Role / Track | Key Highlight |
|---|---|---|
| `dt-model-lora-shootout` | Model & LoRA Matrix | 9 fixed-seed renders + 2 composited B5 pages (`qwen_image_2.1_turbo` 96/100 winner; fixed `dmd2` 15.35s 82/100). |
| `ab-cast-sheet-shootout` | A/B/C Cast-Sheet Shootout | 12 cast sheets + 12 unconfounded Qwen Kontext panels + 3 composited B5 pages (1-View vs 1-Pass 3-View vs 2-Stage Stitched). |
| `red-hood-neon-delivery-v1` | Baseline Pre-Upgrade Comic | Preserved "before" artifact showing SDXL cast-sheet drop & Red+Wolf fusion in `p1_s4`. |
| `cinderella-midnight-rideshare` | Round 1 Comic #1 | Blonde Cinderella (`95 PASS`) + grumpy raccoon driver (`95 PASS`) + rolling pumpkin 1-star gag; re-composited in Wave 13 with head-anchored balloons. |
| `blade-runner-noodle-stand` | Round 1 Comic #2 | Live proof of 5-view sheet → twin-clone bug → Wave 9 VLM catch (`38 FAIL`) → Wave 9 auto-crop fix (`92 PASS`, 9.8/10 graphic novel page!). |
| `three-pigs-hoa-inspection` | Round 1 Comic #3 | Pixar-grade `marcus_wolf` `1024×1024` 3-view (`96 PASS`) + neutralized 2-row `barnaby_pig` + 4/4 Qwen panels (`92/93/92/95 PASS`); re-composited in Wave 13 fixing Wolf knee-balloon & Barnaby hard-hat guard. |
| `starship-coffee-mutiny-v2` | Round 1 Comic #4 | Auto-selected default engine, 2/2 3-view `1024×1024` cast sheets (`96/96 PASS`), 4/4 Qwen panels (`92/92/92/92 PASS`); re-composited in Wave 13 fixing Kirkwood's merged gold-shirt skin blob. |
| `midnight-ramen-cat-test` | Prior Diagnostic Re-Verified | Cast-Sheet QA catches broken 6-cat grid (`58 FAIL`) & opaque ghost (`58 FAIL`); Tiiny `p1_s1` renders cleanly (`72.9s`). |
| `beauty-beast-library-fine` | **Round 2 Comic #1 (2-Char Shared Dialogue)** | `dialogue_duel_5panel` (3 shared 2-char panels `s3/s4/s5`); `beast` **auto-healed live** (`96 PASS`), `belle` (`96 PASS`); Wave 14 multi-char guardrail (`s4` `93 PASS`) + `speaker_face_bboxes` snapped all swapped 2-speaker balloons! |
| `cantina-bounty-handoff` | **Round 2 Comic #2 (3-Char Shared Booth)** | `establishing_5panel` (3-character shared booth `s1` **`93 PASS`**, 2-char standoff `s4` **`92 PASS`**); `crumb-4` **auto-healed live** from 2×3 6-fig grid → `96 PASS`, `kira_vance` & `zel` `96/96 PASS`; Wave 16 eliminated `s3` compact balloon/caption overlap! |
| `cinderella-gala-infiltration` | **Round 2 Comic #3 (2-Page + Wardrobe Swap + 300 DPI PDF)** | 2 pages (`turning_point_4panel` + `climax_resolution_spread`), **mid-story wardrobe swap** (soot-smudged brown apron P1 → shimmering midnight-silver evening gown P2 with locked blonde braided updo + teal ribbon + freckles), `lady_tremaine` **auto-healed live** (`95 PASS`) + `ella` (`96 PASS`), 5/5 audited panels `92 PASS`, and verified **2-page `300.0×300.0 DPI` Tankobon PDF** (`cinderella-gala-infiltration_tankobon.pdf`)! |

---

## 4. Commit Log & Verification Gates (`feat/overnight-human-workflow-cast-qa`)

### Round 1 (Waves 1–12)
- `37e3653` — Waves 1–5: Cast-sheet adherence, LoRA knob guards, dual-role Tiiny guard, abliterated VLM/chat preference, Cast-Sheet QA API + UI, human-first Showrunner.
- `7c8118e` — Wave 6: Auto-upgrade SDXL default to Qwen 2.1 with cast refs, preserve 3-view turnarounds on canonical wardrobe, block phantom `sheet_paths`, Vitest coverage.
- `be377a9` — Wave 7: Deterministic CV figure/row counter for Cast-Sheet QA, 5+ chunk merge, `_ensure_renders_before_composite`.
- `9266f13` — Wave 8: Tiiny Qwen-Image ref/token/timeout budget (`512px`, `9216` tokens, `420s`), Z-Image timeout fallback, character prose template.
- `f447ab3` — Wave 9: `zimage_charsheet` native `1024×1024` turnaround lock, Tiiny defective-sheet auto-crop, Panel VLM `subject_count` + `twin_clone_detected`.
- `db1ff8e` — Wave 10: Zero-tool Showrunner hallucinated `"rendered and composited"` detector & verification retry.
- `321eebe` — Wave 11: Expose `default_image_engine` in Showrunner system prompt + unmistakable `⏸️ Plan staged & paused` header.
- `0775594` — Morning Dossier (00..04) + clean-room test fixture scrub.
- `3bf60af` — Wave 12 (Adversarial Review Hardening): 2-row horizontal gutter splitting, unified Draw Things & Tiiny Kontext ref prep, unambiguous portrait/turnaround layout inference, cold-cache & QA reroll SDXL→Qwen upgrade, paused-plan banner hardening, markdown emphasis stripping in lettering, `is_non_human_subject()` cleanup.

### Round 2 (Waves 13–21)
- `602e898` — Wave 13: Self-healing Cast-Sheet QA in `render_cast_sheet()` + persisted `latest_sheet_qa` + `CastBibleModal` auto-heal badge, head-anchored & crop-remapped balloon geometry, and atomic persisted human-only Protected Node approval leases (`approvals.json`).
- `0392a9c` — Wave 13 Polish: Upward head-crown guard (`crown_pad`) for hats/crowns and upper-head peak isolation in merged skin+gold-shirt blobs (verified on all 3 Round 1 re-composited pages).
- `9f04501` — Wave 14: VLM `speaker_face_bboxes` multi-speaker attribution + opposite-side pre-render hint override, multi-character missing-cast prompt injection guardrail, batched `tiiny_art_mode()` across multi-slot renders, and Tiiny 2-ref/3-ref Qwen-Image budget scaling (`512/448/384px`, `9216/7680/6144` tokens, `540s` timeout).
- `1146b81` — Wave 15: Scan `default_wardrobe`/`sheet_notes` in `prefers_portrait_charsheet()` for hairless non-human characters (e.g. droids) and return `ok=False` (`ACTION REQUIRED`) when `write_page_panels` leaves empty `chunks`.
- `a0a1ad7` — Wave 16: Prioritize balloon-vs-caption non-overlap above eye-guard penalty and tighten compact-panel (`pw < 520`) caption width.
- `2b180dc` — Wave 17: Fix `staged_dup_streak` reset ordering so identical `duplicate_write_skipped` loops exit cleanly, and add inline JSON `chunks` example to `write_page_panels` docs.
- `c50466e` — Wave 18: Require `"chunks"` in `write_page_panels` `panels.additionalProperties` schema and remove quoted `'no humans'` from `negative_prompt` description.
- `aa9ce12` — Wave 19: Per-character mid-story wardrobe-swap `head_only` detection (expanded garment tokens, 1:1 `canonical_wardrobes` alignment, `832×1216` Hero Portrait crop support) + automatic `"Caption"`/`"Narrator"` balloon-to-caption routing in Showrunner.
- `894d899` — Wave 20: Enforce word-boundary matching on `_KONTEXT_EXPLICIT_ATTIRE_OVERRIDE_TOKENS` so `"vibrant"`, `"braided"`, `"brass"`, and `"library"` never false-match `"bra"`.
- `0ce18e6` — Wave 21: Honor `all_pages=True` in Showrunner `composite_page` across staging, execution, rollback, auto-composite, and dedup.
- Wave 22 (Round 2 Adversarial Hardening): Closed `granted_by` agent-boundary bypass (`403`) and 24h max-lease cap in `approvals.json` loader; fixed multi-character wardrobe-swap false-positive cropping (`surplus_garments` + `reference_labels` clause attribution) and `rags`→`gown` swaps; invalidated stale `latest_sheet_qa` on pin/unchecked-render/turnaround and in `CastBibleModal`; switched explicit `zimage_charsheet` Tiiny portrait fallback to `Tongyi-MAI/Z-Image-Turbo`; fixed title-stopword speaker collisions (`Lady`/`Captain`/`The`) and partial `speaker_face_bboxes` face reservation in `lettering.py`; fixed `_ensure_renders_before_composite(all_pages=True)`; added multi-character `speaker_faces` prompt enforcement and 1-retry recovery in `qa_service.py`.

All 4 `AGENTS.md` verification gates passed (`ruff`, `PANELPRESS_E2E_STRICT=1 pytest` **449/449** zero skips, `python -O` **101/101** suite, and frontend `typecheck` + **66/66** Vitest + `build`).
