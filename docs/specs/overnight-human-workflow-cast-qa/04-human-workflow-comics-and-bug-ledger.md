# 04 — Human-Workflow Comic Dogfooding & Complete Bug / Regression Ledger

**Branch:** `feat/overnight-human-workflow-cast-qa`  
**Writer / VLM Engine:** Local Tiiny NPU running strictly abliterated `huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo`  
**Image Engines Tested:** Draw Things gRPC (Model & LoRA Shootout + A/B Cast-Sheet Shootout) and Tiiny NPU (`YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet`, `Qwen/Qwen-Image-2.1-Uncensored-Quantized`, `Tongyi-MAI/Z-Image-Turbo`)  
**Regression Test Suite:** `tests/test_overnight_regressions.py` (26 backend tests) + `frontend/src/components/slice3Components.test.tsx` (Cast-Sheet QA UI button test)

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

---

## 3. Complete Bug & Permanent Regression Ledger (23 Bugs Fixed, 27 Automated Regression Tests)

Every bug caught during the model/LoRA shootout, A/B cast-sheet shootout, VLM calibration, and dumb-human comic runs is locked into permanent tests (`tests/test_overnight_regressions.py` + `frontend/src/components/slice3Components.test.tsx`).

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
| 17 | `extract_single_subject_ref_for_kontext()` only split horizontally, leaving 2 stacked figures (`350×1024`) on `2×3` grids | Wave 12 | `src/panelpress/adapters/drawthings_grpc.py` | `test_kontext_crop_splits_2row_grid_to_single_top_left_figure_and_shared_helper_parity` |
| 18 | Divergent Kontext ref-prep left Draw Things passing defective 5-view landscape sheets uncropped and Tiiny ignoring `canonical_wardrobes` / `head_only` attire swaps | Wave 12 | `drawthings_grpc.py`, `drawthings_client.py`, `tiiny.py` | `test_kontext_crop_splits_2row_grid_to_single_top_left_figure_and_shared_helper_parity` |
| 19 | `_infer_cast_sheet_layout()` & `CastBibleModal` falsely failed `832×1216` Hero Portraits when stale `member.sheet_layout='turnaround'` | Wave 12 | `qa_service.py`, `CastBibleModal.tsx`, `client.ts` | `test_cast_sheet_qa_portrait_geometry_overrides_stale_turnaround_layout` |
| 20 | Cold probe cache in `render_slot()` and `run_slot_qa()` auto-reroll skipped SDXL→Qwen upgrade before `_compile_prompts()`, feeding Danbooru tags into Qwen-Image | Wave 12 | `render_service.py`, `qa_service.py` | `test_drawthings_auto_reference_upgrade_works_on_cold_probe_cache_and_qa_reroll` |
| 21 | Paused-plan `⏸️` banner was suppressed whenever Showrunner prose contained generic story words like `"approval"` (e.g. HOA approval) | Wave 12 | `src/panelpress/showrunner.py` | `test_paused_plan_banner_not_bypassed_by_story_word_approval` |
| 22 | Speech balloons rendered literal markdown emphasis (`*BEEP.*`, `**STOP!**`) from Showrunner dialogue | Wave 12 | `src/panelpress/compositor/lettering.py` | `test_compositor_strips_markdown_emphasis_in_balloons_without_breaking_censors` |
| 23 | Hardcoded test name `"jessica"` in `_FEMALE_RE` and `is_non_human_subject()` missed raccoons/rabbits (returning `False` for `Marcus Raccoon`) | Wave 12 | `src/panelpress/charsheet_kit.py` | `test_non_human_subject_handles_raccoons_rabbits_and_human_surnames` |
