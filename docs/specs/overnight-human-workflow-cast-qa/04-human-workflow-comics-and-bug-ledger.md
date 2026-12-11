# 04 — Human-Workflow Comic Dogfooding & Complete Bug / Regression Ledger

**Branch:** `feat/overnight-human-workflow-cast-qa`  
**Writer / VLM Engine:** Local Tiiny NPU running strictly abliterated `huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo`  
**Image Engines Tested:** Draw Things gRPC (Model & LoRA Shootout + A/B Cast-Sheet Shootout) and Tiiny NPU (`YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet`, `Qwen/Qwen-Image-2.1-Uncensored-Quantized`, `Tongyi-MAI/Z-Image-Turbo`)  
**Regression Test Suite:** `tests/test_overnight_regressions.py` (**43** backend tests) + `tests/test_protected_node_gate.py` (**1** lease persistence/boundary test) + `frontend/src/components/slice3Components.test.tsx` (**3** Cast-Sheet QA UI tests) = **47 automated regression tests**

---

## 1. Methodology: "Act Like a Dumb Human"

Every comic in this track was built **without** hand-crafted machine-grade prompts, manual JSON patches, or jargon-heavy slot definitions. Instead, every project started from casual, typo-laden, conversational human requests:
- Turn 1: Vague one-sentence premise asking for a pitch (*"yo can we make a funny 1 page comic of cinderella trying to catch an uber at 11:58pm..."*).
- Turn 2: Casual character tweaks + art style + *"make their cast sheets and write page 1"*.
- Turn 3+: Mid-stream mind changes (*"actually give deck a tiny neon umbrella too"* / *"make panel 4 have the pumpkin rolling away with a 1-star rating popup"*) + *"render page 1 and composite it!"*.

After every single comic, every generated cast sheet, rendered panel PNG, and composited B5 page was **visually inspected directly**, audited through the calibrated VLM QA gates, and any caught product defect was **fixed, locked into a permanent regression test, verified through all 4 `AGENTS.md` gates, and hot-deployed** before starting the next comic.

---

## 2. Live Showcase Comics & Iterative Learning Log

All test projects remain preserved in the live studio workspace for morning inspection.

### Baseline Diagnostic (Pre-Upgrade): `red-hood-neon-delivery-v1`
- **Premise:** Little Red Riding Hood as a stressed futuristic food-delivery courier dodging a wolf traffic cop.
- **What Broke Live (Proving 4 Major Baseline Bugs):**
  1. **Phantom `sheet_paths` 404s:** Showrunner invented `cast/red.png` and `cast/wolf.png` inside `manage_character_profile`, causing broken thumbnails in Cast Bible UI and bypassing cast-sheet generation checks.
  2. **Monolithic Turn Timeouts (6+ min):** Showrunner tried to cram cast setup + sheets + scripting + 4 renders into a single turn instead of conversational back-and-forth.
  3. **Unnecessary Re-Roll Waste:** Re-rolled Red's clean sheet unnecessarily during a subsequent turn.
  4. **Silent SDXL Cast-Reference Drop & Character Fusion:** Implicit default `nova_anime_xl_f16.ckpt` ignored both cast sheets on Draw Things gRPC (`supports_reference=False`) and fused Red + Wolf into a **wolf-eared girl hybrid** in `p1_s4`.
- **Product Iterations Triggered:** Waves 1–6 (`37e3653`, `7c8118e`) — human-first Rule 0 Showrunner, phantom `sheet_paths` blocker, SDXL→Qwen 2.1 auto-upgrade when cast sheets exist, `supports_reference` honesty, and `UNIVERSAL_NEGATIVE` hair-color ban removal.

### Upgraded Comic #1: `cinderella-midnight-rideshare`
- **Premise:** Cinderella panicking at 11:58 PM over a rideshare app whose driver is a grumpy raccoon in a flat cap while her carriage turns into a pumpkin.
- **Key Milestones Verified Live:**
  - **Turn 1 (25.97s, 0 tools):** Conversational pitch with 2 funny angles + 2 crisp choices (exact human-partner behavior!).
  - **Blonde Hair Fix Proven:** Cinderella's `832×1216` portrait rendered crisp bright blonde hair in a messy bun + sparkly light blue ballgown (**95 PASS**, 9.8/10 visual) — previously sabotaged by `blonde hair` in `UNIVERSAL_NEGATIVE`.
  - **Caught Bug #1 (Cast-Sheet QA 4-View Miss):** `marcus-raccoon` v1 (`1344×768`) rendered 4 raccoons + extra nose, and pre-Wave 7 VLM QA scored it `96 PASS`. Triggered **Wave 7** (`be377a9`) deterministic CV figure/row counter (`_count_studio_sheet_figures`), which immediately caught v1 as **`58 FAIL (cv=4, vlm=4, reroll=True)`**; v2 portrait scored **`95 PASS` (10/10 visual)**.
  - **Caught Bug #2 (5-Chunk Rejection & Empty Composite):** Showrunner sent a 5-element `chunks` list on Turn 3 and called `composite_page` without `render_slot`. Triggered **Wave 7** (`be377a9`): 5+ chunk normalization + `_ensure_renders_before_composite()`.
  - **Caught Bug #3 (Tiiny Qwen-Image 300s Read Timeout):** Triggered **Wave 8** (`9266f13`): capped Tiiny Qwen ref images to `512px`, tightened Qwen+ref latent budget to `9216` ceil32 tokens, raised timeout to `420s`, added fast `Z-Image-Turbo` timeout fallback + `mode="character"` prose template.
- **Final Result:** All 4 panels rendered cleanly (65–82s each) and composited into a hilarious finished B5 page (including the mid-stream prompt edit: one glass slipper + one furry raccoon paw + rolling pumpkin!).

### Upgraded Comic #2: `blade-runner-noodle-stand`
- **Premise:** Moody cyberpunk noir detective arguing with a glitchy cyan hologram chef with a floating mustache over extra-spicy ramen in the neon rain.
- **Causal Proof of Cast-Sheet Quality → Downstream Panel Adherence:**
  - **Caught Bug #4 (`Z-Image-Turbo-CharacterDesignSheet` Stretching at `1344×768`):** Both `detective_deck` and `holo_waiter` generated **5-view clone strips** when rendered at `1344×768` (3/3 failure rate at `1344×768` vs 3-view success at native `1024×1024`). Our Wave 7 CV counter immediately flagged both as **`50 FAIL (cv=5)`**.
  - **Direct Downstream Proof:** Passing the uncropped 5-view `detective_deck` sheet to Tiiny `Qwen-Image-2.1` directly caused **two identical cloned Detective Decks standing side-by-side** in `p1_s1`!
  - **Caught Bug #5 (VLM Missed Twin Clone):** Pre-Wave 9 Panel VLM QA scored the twin-cloned `p1_s1` **`92 PASS`**.
  - **Wave 9 Fix (`f447ab3`) Verified Live on the Exact Same Panel:**
    1. Kept `zimage_charsheet` turnaround sheets at native `1024×1024`.
    2. Added Tiiny Qwen-Image reference auto-cropping (extracts 1 clean Front figure whenever `cv_figure_count >= 4` or `cv_row_count >= 2`, or on close-ups / square grids).
    3. Added explicit `subject_count` + `twin_clone_detected` fields to Panel VLM QA.
    - Re-auditing old `p1_s1` flipped it from `92 PASS` → **`38 FAIL (duplicate_character_clone_detected, twin_clone_detected=True)`**.
    - Re-rendering `p1_s1` with Wave 9 auto-crop produced **ONE single moody Detective Deck** holding his tiny neon umbrella (**`92 PASS`, 9.8/10 graphic novel visual!**).
- **Final Result:** Consistent Detective Deck + glowing cyan Holo Waiter with floating mustache across all 4 panels (`p1_s1`..`p1_s4`) and a 9.8/10 composited B5 graphic novel page.

### Upgraded Comic #3: `three-pigs-hoa-inspection`
- **Premise:** Uptight HOA President Big Bad Wolf (navy polo, paint swatch fan, clipboard) fining Barnaby Pig (chubby pink pig, denim overalls, tiny yellow hardhat) because his brick cottage is "0.3% too warm" a shade of beige.
- **Key Milestones Verified Live:**
  - **Wave 9 `1024×1024` Fix Verified on `marcus_wolf`:** `marcus_wolf` rendered a Pixar-grade single-row 3-view turnaround at `1024×1024` (**`96 PASS, cv=3, vlm=3`**!).
  - **Short/Chubby Character 2-Row Failure Caught & Fixed:** `barnaby_pig` (`1024×1024`) stacked 2 rows of 3 chubby pigs (`6` total) — immediately caught by Cast-Sheet QA as **`58 FAIL (cv=2 rows/6 figs, vlm=2 rows/6 figs)`**. Adversarial post-audit review discovered that Wave 9's `extract_single_subject_ref_for_kontext()` only split horizontally (`350×1024` vertical strip with 2 stacked pigs); Wave 12 fixed this by adding horizontal row-gutter splitting so `2×3` grids now extract only the single Row-1 Col-1 figure (`<520px` tall) across both Draw Things and Tiiny!
  - **Caught Bug #6 (Zero-Tool Render Hallucination):** On Turn 3 (*"go ahead and render page 1 and composite it!"*), Showrunner called `0` tools and confidently replied *"All 4 panels rendered and composited into a finished page."* Triggered **Wave 10 (`db1ff8e`)** expanding `_UNEXECUTED_MUTATION_CLAIM_RE` to catch `"rendered and composited"` / `"fully rendered"` zero-tool hallucinations.
  - **Wave 10 Turn 4 Live Proof:** Re-sending the exact Turn 4 prompt triggered real execution of `render_slot` (all 4 panels on Tiiny `Qwen-Image-2.1`, ~295–307s/panel, zero timeouts!) + `composite_page`.
- **Final Result:** **10/10 composited B5 comic page!** All 4 panels passed Panel VLM QA (**92, 93, 92, 95 PASS**), zero cloning despite Barnaby's 2-row sheet, crisp consistent yellow hardhat + overalls + navy HOA polo + paint swatch fan + charming speech balloons.

### Upgraded Comic #4: `starship-coffee-mutiny-v2`
- **Premise:** Star Trek meets Office Space — sleep-deprived Captain Kirkwood (messy dark hair, dark circles, gold uniform shirt) desperate for coffee during red alert while boxy retro brass HR robot BEEP-9 (one glowing blue eye, tiny HR lanyard) cites Health Protocol 7-B.
- **Caught Bug #7 (Missing `default_image_engine` in System Prompt + Misleading Paused Plan Reply):**
  - On Turn 2, Showrunner did not see `default_image_engine` in `_build_system_prompt()` and explicitly passed a Protected Node Draw Things engine ID even though the project's default engine was Tiiny NPU. The plan correctly paused (`status="proposed"`, `protected_node_gate`), preserving the human-only security boundary, but Showrunner's prose opened with *"Done! ... is fully set up and rendered."*
  - Triggered **Wave 11 (`321eebe`)**: exposed `default_image_engine={project.default_image_engine_id or 'auto'}` in `_build_system_prompt()` with explicit guidance to prefer it, and prepended an unmistakable `⏸️ Plan staged & paused awaiting human approval (...)` banner whenever a turn pauses with `status="proposed"` at L3–L5 without mentioning approval.
- **Wave 11 Live Proof (`Turn 4`, 1439.4s, `auto_applied=True`):**
  - Sent a casual recovery turn *without* mentioning any engine ID. Showrunner read `default_image_engine` from the Wave 11 system prompt, routed cleanly to Tiiny NPU, generated **two flawless `1024×1024` 3-view turnarounds** (`kirkwood` **`96 PASS, cv=3/1, vlm=3/1`** and `beep9` **`96 PASS, cv=3/1, vlm=3/1`**), scripted all 4 panels, rendered all 4 panels on `Qwen-Image-2.1-Uncensored-Quantized` (**`92/92/92/92 PASS`**), and composited Page 1.
  - On Turn 5 (asking to render again), the Wave 10 verification check confirmed on disk that all 4 panels and `pages/page_001.png` were already rendered, avoiding a redundant 20-minute re-render.
  - **Visual Inspection Result (10/10 Graphic Novel Showcase):** Identical messy dark hair, dark circles, gold shirt, shoulder harness, and arm patch on Captain Kirkwood across `s1` and furious close-up `s3`; identical brass domed head, antennae, blue cyclops eye, and red `"HR"` lanyard badge on BEEP-9 across `s2` and `s4`. *(Wave 12 subsequently fixed the literal markdown `*BEEP.*` asterisk rendering in `sanitize_comic_text()`.)*

### Prior Diagnostic Re-Verified Live: `midnight-ramen-cat-test`
- Verified Cast-Sheet QA catches both broken prior sheets live (`grumpy_cat_chef` 2-row 6-cat grid → `58 FAIL`; `tired_ghost_guy` solid opaque man instead of translucent ghost → `58 FAIL`).
- Verified rendering `p1_s1` on Tiiny NPU now succeeds cleanly in `72.9s` (confirming the Wave 1 dual-role HTTP 400 chat-LLM-to-image-endpoint fix live).

### Round 2 Balloon-Geometry Re-Verification on Round 1 Pages (`Waves 13 & 13-Polish`)
Independent visual audit of Round 1 pages spotted misdirected tails and corner-parked balloons (`three-pigs-hoa-inspection` `p1_s2` Wolf knee balloon, `cinderella-midnight-rideshare` `p1_s1` bottom-left corner balloon, `starship-coffee-mutiny-v2` `p1_s1` Kirkwood empty-console tail).
- Rebuilt balloon placement in `koma.py` & `lettering.py` with `compute_fit_crop_window()` face remapping, head-adjacent candidates, anti-far-below-torso penalties, upward head-crown guards (`crown_pad`, fixing Barnaby's yellow hard hat on `three-pigs-hoa-inspection` `p1_s1`), and upper-head peak isolation in merged skin+gold-shirt blobs (fixing Kirkwood on `starship-coffee-mutiny-v2` `p1_s1`).
- Re-composited and visually verified **all 3 Round 1 pages (`12/12` balloons)**: every single balloon now sits head-anchored with clean non-overlapping tails.

### Round 2 Comic #1: `beauty-beast-library-fine` (2-Character Shared Dialogue Stress Test)
- **Template & Scope:** `dialogue_duel_5panel` (1 page, 5 panels, **3 shared 2-character interaction panels** `s3`, `s4`, `s5`).
- **Premise:** Belle slapping an overdue library-fine slip onto the Beast's massive furry paw while he argues about bookmark dog-ears across a towering candlelit library desk.
- **Live Self-Healing & Multi-Character Findings:**
  - **Self-Healing Cast-Sheet QA Live Proof #1:** `beast` initially rendered a defective 2-row sheet; `render_cast_sheet()` caught it automatically and healed it via `Tongyi-MAI/Z-Image-Turbo` `832×1216` portrait (**`96 PASS`, `auto_healed=True`**); `belle` scored **`96 PASS`**.
  - **Caught Bugs (Wave 14 `9f04501`):**
    1. When Showrunner updated `character_profile_ids` on `s4` without rewriting `chunks`, Belle was omitted from the rendered two-shot → fixed with multi-character missing-cast prompt injection in `render_service.py` + multi-ref anti-omission framing in `tiiny.py` (re-rendered `s4` → **`93 PASS`**, both Beast + Belle in frame!).
    2. Diffusion swapped left/right character positions on `s3`, `s4`, `s5` relative to pre-render `left`/`right` balloon hints → fixed via VLM `speaker_face_bboxes` extraction + opposite-side pre-render hint override in `lettering.py`, snapping all 3 multi-speaker panels to their exact true speakers!
    3. Unbatched 1-ref/2-ref Tiiny renders spent ~50s/panel swapping Chat LLM ↔ Qwen Art Mode → added batched `tiiny_art_mode()` across multi-slot renders (`showrunner.py`) and scaled multi-ref Tiiny budgets (`512/448/384px`, `9216/7680/6144` tokens, `540s` timeout for 2+ refs).
- **Final Visual Result:** 10/10 composited `dialogue_duel_5panel` page (`s3` `92 PASS`, `s4` `93 PASS`, crisp Beast + Belle identity lock and dead-on speaker tails).

### Round 2 Comic #2: `cantina-bounty-handoff` (3-Character Shared Booth Stress Test)
- **Template & Scope:** `establishing_5panel` (1 page, 5 panels, **shared 3-character cantina booth `s1`** + **shared 2-character standoff `s4`**).
- **Premise:** Armored bounty hunter Kira Vance, green alien smuggler Zel, and boxy astromech droid CRUMB-4 negotiating a glowing data-cube handoff in a smoky neon spaceport cantina.
- **Live Self-Healing, 3-Ref NPU Scaling & Compact Lettering Findings:**
  - **Self-Healing Cast-Sheet QA Live Proof #2:** `crumb-4` initially generated a broken `2×3` 6-droid grid; Wave 13 self-healing immediately fell back to `Tongyi-MAI/Z-Image-Turbo` `832×1216` portrait (**`96 PASS`, `auto_healed=True`**), alongside clean `1024×1024` 3-view turnarounds for `kira_vance` (**`96 PASS`**) and `zel` (**`96 PASS`**).
  - **3-Character Shared Panel Proof (`s1`):** Passed all **3** cast reference sheets simultaneously at Wave 14's scaled `384px` / `6144`-token / `540s` Tiiny budget on `Qwen-Image-2.1` → **`93 PASS`** with all three distinct species (armored human + green alien + dome droid) clearly in the booth, **zero species fusion, zero identity bleed, zero clones!** `s4` 2-char standoff scored **`92 PASS`** with VLM `speaker_face_bboxes` snapping Kira/Zel tails cleanly.
  - **Caught Bugs (Waves 15–16 `1146b81`, `a0a1ad7`):**
    1. Hairless droid `CRUMB-4` had empty `canonical_hair_lock`, bypassing `prefers_portrait_charsheet()` → updated helper to also scan `default_wardrobe`/`sheet_notes`.
    2. `write_page_panels` silently succeeded even when updated slots still had empty `chunks` → now returns `ok=False` with `ACTION REQUIRED`.
    3. On compact `468×406` panel `s3`, the speech balloon overlapped the bottom caption box → raised `placed_boxes` overlap cost (`14000 * p_ov + 700`) above eye-guard penalty and tightened compact-panel (`pw < 520`) caption max-width (`min(300, 0.68 * pw)`), visually verified zero overlap on re-composite.
- **Final Visual Result:** Print-ready 10/10 `establishing_5panel` sci-fi page.

### Round 2 Comic #3: `cinderella-gala-infiltration` (2-Page Continuity + Mid-Story Wardrobe Swap + 300 DPI Tankobon PDF)
- **Templates & Scope:** **2-page mini-issue** — Page 1 `turning_point_4panel` (Ella in soot-smudged brown kitchen apron sneaking past Lady Tremaine in the mansion hallway, shared 2-char `p1_s2`) + Page 2 `climax_resolution_spread` (**mid-story wardrobe swap**: Ella crashing the royal ballroom in a shimmering midnight-silver evening gown with sapphire sash and silver opera gloves, shared 2-char `p2_s1` & `p2_s4`) + **Tankobon PDF export**.
- **Live Self-Healing & Multi-Page / Wardrobe-Swap Findings:**
  - **Self-Healing Cast-Sheet QA Live Proof #3:** `lady_tremaine` failed initial check (`non_studio_background_corners`); `render_cast_sheet()` automatically executed `reroll_seed` → **`95 PASS`, `auto_healed=True`**; `ella` scored **`96 PASS`** on first attempt (`832×1216` portrait).
  - **Caught Bugs (Waves 17–21 `2b180dc`, `c50466e`, `aa9ce12`, `894d899`, `0ce18e6`):**
    1. `staged_dup_streak` was reset to `0` before `duplicate_write_skipped` incremented it, letting empty-chunk retries loop; fixed streak reset ordering, added `"required": ["chunks"]` to `write_page_panels` schema, and removed quoted `'no humans'` from `negative_prompt` description (which MoE writers copied verbatim onto human panels).
    2. Writer placed narrator boxes in `balloons` with `"speaker": "Caption"` → Showrunner now automatically routes `"Caption"`/`"Narrator"`/`"Narration"`/`"Voiceover"` balloons into `slot.captions`.
    3. **3 Interlocking Mid-Story Wardrobe-Swap Defects Caught & Fixed Pre-Render:** (a) `_KONTEXT_ORDINARY_WARDROBE_TOKENS` lacked `gown`, `apron`, `spacesuit`, `tuxedo`, `suit`, `armor`, `robe`, `cape`, etc.; (b) global `canonical_blob` checking let Lady Tremaine's `"gown"` mask Ella's swap to `"evening gown"` on 2-character panels → switched to 1:1 aligned per-character swap detection cropping `head_only=True` ONLY for the swapping character; (c) `extract_single_subject_ref_for_kontext()` bailed out on `832×1216` Hero Portraits (`0.684 < 0.75` and `not has_col_split`) → lowered aspect floor to `0.50` and permitted `head_only`/`portrait_only` crops on single-figure portraits; and (d) `_KONTEXT_EXPLICIT_ATTIRE_OVERRIDE_TOKENS` matched `"bra"` as a raw substring inside `"vibrant"`, `"braided"`, `"brass"`, and `"library"` → enforced word-boundary regex matching on all explicit & ordinary attire tokens!
    4. `composite_page` ignored `all_pages=True` on multi-page issues (only compositing Page 1) → updated staging, execution, rollback, auto-composite, and dedup to honor `all_pages=True`.
- **Final Visual & Export Verification (10/10 Two-Page Mini-Issue):**
  - All 8 panels rendered in a single batched `tiiny_art_mode()` session (`40m 21s`, zero timeouts/errors).
  - All 5 VLM-audited panels (`p1_s2`, `p2_s1`, `p2_s2`, `p2_s3`, `p2_s4`) passed at **`92/100 PASS`**, with `speaker_face_bboxes` snapping every 2-speaker balloon (`p1_s2`, `p2_s1`, `p2_s4`) to the true speaker and moving `SHIMMER` SFX cleanly off Lady Tremaine's hairline on `p2_s1`.
  - **Mid-Story Wardrobe Swap Verified Visually:** Ella's golden-blonde braided updo, teal ribbon, freckles, and warm brown eyes remained 100% locked across all 8 panels while cleanly transforming from soot-smudged brown apron (Page 1) to shimmering midnight-silver evening gown + sapphire sash + silver opera gloves (Page 2), alongside identical Lady Tremaine in her plum velvet Victorian gown + emerald brooch!
  - **300 DPI Tankobon PDF Verified:** `exports/cinderella-gala-infiltration_tankobon.pdf` (`726,698` bytes, **2 pages**, `307.20 × 435.84 pt` = exact **`300.0 × 300.0 DPI`** for `1280×1816` RGB B5 pages).

---

## 3. Complete Bug & Permanent Regression Ledger (46 Bugs Fixed, 47 Automated Regression Tests)

Every bug caught during the model/LoRA shootout, A/B cast-sheet shootout, VLM calibration, Round 1 + Round 2 dumb-human comic runs, and adversarial review is locked into permanent tests (`tests/test_overnight_regressions.py` [43] + `tests/test_protected_node_gate.py` [1] + `frontend/src/components/slice3Components.test.tsx` [3]).

| # | Bug / Root Cause | Commit | Modules Modified | Regression Test(s) |
|---|---|---|---|---|
| 1 | `UNIVERSAL_NEGATIVE` hardcoded `blonde hair, pink hair, blue hair`, breaking cast traits like blonde Cinderella | `37e3653` | `src/panelpress/models.py` | `test_universal_negative_does_not_ban_hair_colors` |
| 2 | Dual-role Tiiny engine sent chat LLM (`Huihui-Ornith`) to `/v1/images/generations` → HTTP 400 | `37e3653` | `src/panelpress/adapters/tiiny.py`, `src/panelpress/render_service.py` | `test_tiiny_dual_role_never_sends_chat_model_to_image_endpoint` |
| 3 | Tiiny chat/VLM preferred already-loaded non-abliterated model over configured abliterated `default_model` | `37e3653` | `src/panelpress/adapters/tiiny.py`, `src/panelpress/qa_service.py` | `test_tiiny_chat_prefers_abliterated_default_model` |
| 4 | Draw Things `dmd2` / `lightning` LoRA knob guards caused CFG fry; SDXL LoRAs leaked into Qwen/Z-Image renders; transient gRPC probe flake | `37e3653` | `src/panelpress/adapters/drawthings_client.py` | `test_drawthings_dmd2_and_lightning_lora_knob_guards_and_sdxl_lora_filtering` |
| 5 | `extract_single_subject_ref_for_kontext` skipped `1344×768` / `1920×1024` turnarounds (`aspect > 1.65`) and choked on header/footer bands | `37e3653` | `src/panelpress/adapters/drawthings_grpc.py` | `test_kontext_turnaround_crop_handles_1344x768_and_1920x1024_stitched_sheets` |
| 6 | Explicit `slot.reference_images` + `character_profile_ids` attached duplicate cast sheets for the same character | `37e3653` | `src/panelpress/render_service.py` | `test_resolve_slot_reference_images_dedupes_explicit_cast_sheet` |
| 7 | Non-human cast sheets got `1girl` tags + human OpenPose skeletons; `supports_reference` lied (`True`) for SDXL on Draw Things gRPC | `37e3653` | `src/panelpress/charsheet_kit.py`, `src/panelpress/render_service.py` | `test_non_human_cast_sheet_disables_human_openpose_and_1girl_tag` |
| 8 | Panel VLM QA only attached 1 ref sheet, omitted Cast Bible traits, and allowed self-contradictory `pass=True` with critical defects | `37e3653` | `src/panelpress/qa_service.py` | `test_vlm_qa_multi_character_refs_cast_bible_and_contradiction_enforcement` |
| 9 | No Cast-Sheet QA gate existed to catch broken sheets before rendering panels | `37e3653` | `src/panelpress/qa_service.py`, `src/panelpress/api/projects.py`, `CastBibleModal.tsx` | `test_cast_sheet_qa_audit_endpoint_and_cv_checks` + Vitest `CastBibleModal` audit test |
| 10 | Showrunner failed on 1–3/string `chunks` and allowed phantom `sheet_paths` to bypass cast-sheet generation | `37e3653`, `7c8118e` | `src/panelpress/showrunner.py` | `test_showrunner_partial_chunks_and_phantom_sheet_guard`, `test_manage_character_profile_rejects_phantom_sheet_paths_and_preserves_real_sheets` |
| 11 | Mentioning canonical garments (`jacket`, `hoodie`) falsely triggered `head_only=True` cropping on 3-view turnarounds, destroying side-profile adherence | `7c8118e` | `src/panelpress/adapters/base.py`, `render_service.py`, `drawthings_client.py` | `test_kontext_ref_preserves_3view_turnaround_for_canonical_wardrobe_and_crops_real_overrides` |
| 12 | Implicit SDXL default (`nova_anime_xl`) silently dropped cast sheets on Draw Things instead of upgrading to installed `qwen_image_2.1_turbo` | `7c8118e` | `src/panelpress/render_service.py`, `src/panelpress/adapters/drawthings_client.py` | `test_render_slot_auto_upgrades_sdxl_default_to_qwen_when_cast_sheets_exist` |
| 13 | Cast-Sheet QA falsely failed Stage-2 `1920×1024` turnarounds when `sheet_layout="portrait"` and missed 4-view/2-row sheets | `be377a9` | `src/panelpress/qa_service.py`, `src/panelpress/api/projects.py` | `test_cast_sheet_qa_cv_figure_counter_catches_4view_and_2row_and_passes_stitched_turnaround` |
| 14 | Showrunner rejected 5+ `chunks` and called `composite_page` without `render_slot` on unrendered pages | `be377a9` | `src/panelpress/showrunner.py` | `test_showrunner_normalizes_5_chunks_and_prepends_render_before_empty_composite` |
| 15 | Tiiny `Qwen-Image-2.1` hit 300s read timeouts with large ref images / latent tokens, and fallback used `"background art"` environment template | `9266f13` | `src/panelpress/adapters/tiiny.py` | `test_tiiny_qwen_reference_timeout_falls_back_to_zimage_and_uses_character_mode` |
| 16 | `Z-Image-Turbo-CharacterDesignSheet` cloned 4–5 views at `1344×768`; defective multi-view sheets caused twin clones in Tiiny Qwen panels; VLM missed twin clones; Showrunner hallucinated renders with 0 tools & missed `default_image_engine` | `f447ab3`, `db1ff8e`, `321eebe` | `render_service.py`, `tiiny.py`, `qa_service.py`, `showrunner.py` | `test_zimage_charsheet_turnaround_stays_1024x1024_and_tiiny_crops_5view_ref_sheets`, `test_showrunner_catches_hallucinated_rendered_and_composited_claims`, `test_showrunner_system_prompt_exposes_default_image_engine_and_paused_plan_banner` |
| 17 | `extract_single_subject_ref_for_kontext()` only split horizontally, leaving 2 stacked figures (`350×1024`) on `2×3` grids | `3bf60af` | `src/panelpress/adapters/drawthings_grpc.py` | `test_kontext_crop_splits_2row_grid_to_single_top_left_figure_and_shared_helper_parity` |
| 18 | Divergent Kontext ref-prep left Draw Things passing defective 5-view landscape sheets uncropped and Tiiny ignoring `canonical_wardrobes` / `head_only` attire swaps | `3bf60af` | `drawthings_grpc.py`, `drawthings_client.py`, `tiiny.py` | `test_kontext_crop_splits_2row_grid_to_single_top_left_figure_and_shared_helper_parity` |
| 19 | `_infer_cast_sheet_layout()` & `CastBibleModal` falsely failed `832×1216` Hero Portraits when stale `member.sheet_layout='turnaround'` | `3bf60af` | `qa_service.py`, `CastBibleModal.tsx`, `client.ts` | `test_cast_sheet_qa_portrait_geometry_overrides_stale_turnaround_layout` |
| 20 | Cold probe cache in `render_slot()` and `run_slot_qa()` auto-reroll skipped SDXL→Qwen upgrade before `_compile_prompts()`, feeding Danbooru tags into Qwen-Image | `3bf60af` | `render_service.py`, `qa_service.py` | `test_drawthings_auto_reference_upgrade_works_on_cold_probe_cache_and_qa_reroll` |
| 21 | Paused-plan `⏸️` banner was suppressed whenever Showrunner prose contained generic story words like `"approval"` (e.g. HOA approval) | `3bf60af` | `src/panelpress/showrunner.py` | `test_paused_plan_banner_not_bypassed_by_story_word_approval` |
| 22 | Speech balloons rendered literal markdown emphasis (`*BEEP.*`, `**STOP!**`) from Showrunner dialogue | `3bf60af` | `src/panelpress/compositor/lettering.py` | `test_compositor_strips_markdown_emphasis_in_balloons_without_breaking_censors` |
| 23 | Hardcoded test name `"jessica"` in `_FEMALE_RE` and `is_non_human_subject()` missed raccoons/rabbits (returning `False` for `Marcus Raccoon`) | `3bf60af` | `src/panelpress/charsheet_kit.py` | `test_non_human_subject_handles_raccoons_rabbits_and_human_surnames` |
| 24 | Human-granted Protected Node approval leases lived only in RAM and were wiped by container restarts/hot-deploys | `602e898` | `src/panelpress/approval_gate.py`, `adapters/registry.py`, `app.py`, `.gitignore` | `test_approval_lease_persistence_expiry_purge_and_agent_boundary_integrity` (`test_protected_node_gate.py`) |
| 25 | Broken cast sheets were saved as active sheets during normal Showrunner turns without auto-QA or self-healing, and UI lacked persisted QA/auto-heal badges | `602e898` | `models.py`, `render_service.py`, `api/projects.py`, `showrunner.py`, `CastBibleModal.tsx`, `types/api.ts`, `api/client.ts` | `test_render_cast_sheet_auto_qa_self_heals_broken_2x3_grid_and_persists_report` + Vitest `CastBibleModal` persisted badge test |
| 26 | Compact/short non-human characters repeatedly collapsed into `2×3` grids on `zimage_charsheet` square turnarounds | `602e898` | `src/panelpress/charsheet_kit.py`, `src/panelpress/render_service.py` | `test_prefers_portrait_charsheet_auto_selects_portrait_for_compact_non_humans` |
| 27 | Speech balloons parked in far corners or over knees/torsos with misdirected tails; panel crop windows did not remap normalized face coordinates | `602e898` | `src/panelpress/compositor/koma.py`, `src/panelpress/compositor/lettering.py`, `src/panelpress/qa_service.py` | `test_balloon_placement_stays_near_speaker_head_and_separates_two_speakers`, `test_vlm_panel_qa_preserves_multi_character_face_bboxes` |
| 28 | Top-center balloons covered tall hats/crowns (`Barnaby Pig` hard hat) and merged skin+gold-shirt blobs pulled face center onto torso (`Captain Kirkwood`) | `0392a9c` | `src/panelpress/compositor/lettering.py` | `test_balloon_placement_stays_near_speaker_head_and_separates_two_speakers` |
| 29 | Diffusion flipped left/right speaker positions on 2-character panels relative to pre-render balloon hints, swapping speech attribution | `9f04501` | `models.py`, `qa_service.py`, `koma.py`, `lettering.py` | `test_speaker_face_bboxes_override_swapped_prerender_left_right_balloons` |
| 30 | Multi-character slots dropped Character 2 when Showrunner updated `character_profile_ids` without rewriting `chunks`, and Tiiny multi-ref Qwen renders hit Art-Mode swap overhead & timeout pressure | `9f04501` | `render_service.py`, `adapters/tiiny.py`, `showrunner.py` | `test_multichar_missing_cast_injected_and_tiiny_multiref_budget_scales` |
| 31 | Hairless non-human characters (e.g. droids with empty `canonical_hair_lock`) bypassed `prefers_portrait_charsheet()` | `1146b81` | `src/panelpress/charsheet_kit.py` | `test_prefers_portrait_charsheet_auto_selects_portrait_for_compact_non_humans` |
| 32 | `write_page_panels` returned `ok=True` even when updated slots still had empty visual `chunks` | `1146b81` | `src/panelpress/showrunner.py` | `test_showrunner_write_page_panels_flags_empty_chunks_and_breaks_duplicate_loop` |
| 33 | Compact panels (`pw < 520`) let speech balloons overlap bottom narration caption boxes | `a0a1ad7` | `src/panelpress/compositor/lettering.py` | `test_compact_panel_balloon_never_overlaps_caption_text` |
| 34 | `staged_dup_streak` was reset to `0` before `duplicate_write_skipped` incremented it, allowing identical failed tool calls to loop | `2b180dc` | `src/panelpress/showrunner.py` | `test_showrunner_write_page_panels_flags_empty_chunks_and_breaks_duplicate_loop` |
| 35 | `write_page_panels` schema did not mark `chunks` required and quoted `'no humans'` inside `negative_prompt` description (causing 35B MoE writers to copy `"no humans"` onto human panels) | `c50466e` | `src/panelpress/showrunner.py` | `test_write_page_panels_schema_requires_chunks_and_avoids_negative_prompt_quoting` |
| 36 | Mid-story wardrobe swaps missed `gown`/`apron`/`spacesuit`/etc., let Character 2's canonical garment mask Character 1's swap, and skipped `head_only` cropping on `832×1216` Hero Portraits (`w/h < 0.75` and single-figure bailout) | `aa9ce12` | `src/panelpress/adapters/drawthings_grpc.py`, `src/panelpress/render_service.py` | `test_per_character_wardrobe_swap_crops_only_swapping_character_to_head_only` |
| 37 | Writer LLMs emitting `{"speaker": "Caption"/"Narrator"}` inside `balloons` rendered narrator boxes as speech bubbles with tails | `aa9ce12` | `src/panelpress/showrunner.py` | `test_showrunner_routes_caption_and_narrator_speaker_balloons_to_captions` |
| 38 | `_KONTEXT_EXPLICIT_ATTIRE_OVERRIDE_TOKENS` matched `"bra"` as a raw substring inside `"vibrant"`, `"braided"`, `"brass"`, and `"library"`, silently triggering `head_only=True` on non-swap panels | `894d899` | `src/panelpress/adapters/drawthings_grpc.py` | `test_per_character_wardrobe_swap_crops_only_swapping_character_to_head_only` |
| 39 | Showrunner `render_and_composite(action="composite_page", all_pages=True)` ignored `all_pages=True` and only composited Page 1 on multi-page issues | `0ce18e6` | `src/panelpress/showrunner.py` | `test_showrunner_composite_page_honors_all_pages_true` |
| 40 | `POST /api/engines/{id}/approval` accepted agent-identified `granted_by` (`"showrunner"`/`"agent"`) with HTTP 200 instead of 403, and `_load_persisted_unlocked()` loaded unbounded multi-year `expires_at` from `approvals.json` | Wave 22 | `src/panelpress/approval_gate.py`, `src/panelpress/api/engines.py` | `test_approval_lease_persistence_expiry_purge_and_agent_boundary_integrity` (`test_protected_node_gate.py`) |
| 41 | Multi-character wardrobe-swap detection false-cropped Character 1 (`head_only=True`) on normal non-swap scenes mentioning only Character 2's canonical coat, and missed `rags`→`gown` swaps masked by Character 2's gown | Wave 22 | `src/panelpress/adapters/drawthings_grpc.py`, `drawthings_client.py`, `tiiny.py` | `test_wardrobe_swap_avoids_non_swap_false_positive_and_detects_rags_to_gown` |
| 42 | Stale `latest_sheet_qa` persisted and rendered in `CastBibleModal` after pinning a different sheet, running `auto_qa=False`, or building a stitched 3-view turnaround | Wave 22 | `src/panelpress/api/projects.py`, `src/panelpress/render_service.py`, `frontend/src/components/CastBibleModal.tsx` | `test_cast_sheet_stale_qa_cleared_on_pin_or_unchecked_render_and_explicit_charsheet_heals` + Vitest stale QA hide test |
| 43 | `render_cast_sheet()` retained turnaround-tuned `Z-Image-Turbo-CharacterDesignSheet` during portrait auto-heal fallback whenever explicitly selected on Tiiny | Wave 22 | `src/panelpress/render_service.py` | `test_cast_sheet_stale_qa_cleared_on_pin_or_unchecked_render_and_explicit_charsheet_heals` |
| 44 | Multi-speaker `speaker_face_bboxes` matching collided on shared title stopwords (`"Lady"`, `"Captain"`, `"The"`), and explicit matches failed to mark their face index used (causing both speakers to target Face 0 on partial maps) | Wave 22 | `src/panelpress/compositor/lettering.py` | `test_speaker_face_matching_ignores_title_stopwords_and_reserves_used_face_index` |
| 45 | `_ensure_renders_before_composite()` ignored `composite_page(all_pages=True)` and only prepended `render_slot` for Page 1, leaving Page 2+ unrendered | Wave 22 | `src/panelpress/showrunner.py` | `test_ensure_renders_before_composite_all_pages_prepends_every_unrendered_page` |
| 46 | Multi-character Panel VLM QA omitted explicit required `speaker_faces` keys in prompt and had no retry recovery when 35B MoE VLMs dropped `speaker_faces` + missed a pale/secondary face | Wave 22 | `src/panelpress/qa_service.py` | `test_vlm_panel_qa_retries_missing_multichar_speaker_faces` |
