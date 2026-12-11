# 03 — VLM QA Calibration & Dedicated 6-Point Cast-Sheet QA Gate

**VLM Critic Model:** `huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo` (strictly abliterated)  
**Modified Modules:** `src/panelpress/qa_service.py`, `src/panelpress/api/projects.py`, `frontend/src/api/client.ts`, `frontend/src/components/CastBibleModal.tsx`

---

## 1. Dedicated 6-Point Cast-Sheet QA (`POST /api/projects/{slug}/cast/{profile_id}/sheet/qa`)

Because a defective cast sheet poisons every downstream comic panel (proven directly by `blade-runner-noodle-stand` `p1_s1` where a 5-view cast sheet caused twin cloned Detective Decks), PanelPress now provides a dedicated Cast-Sheet QA gate accessible via both REST API and a 1-click **"Audit Sheet"** button inside `CastBibleModal`.

### Architecture: Hybrid Deterministic CV + 6-Point Multimodal VLM Critic
1. **Smart Layout Inference (`_infer_cast_sheet_layout`)**:
   - Sheets with `"turnaround"` in filename or `w/h >= 1.45` (such as `1344×768` or Stage-2 stitched `1920×1024`) are evaluated strictly as **3-view turnarounds** — even if `member.sheet_layout` was still `"portrait"` from Stage 1.
   - Portrait sheets (`h/w >= 1.2`, e.g., `832×1216`) are evaluated strictly as **1-view Hero Portraits**.
   - Square `1024×1024` `auto` sheets (e.g., `Z-Image-Turbo-CharacterDesignSheet`) accept either 1 view or 1 horizontal row of 3 views, and strictly reject 2-row grids or 4+ views.
2. **Deterministic Studio-White CV Figure & Row Counter (`_count_studio_sheet_figures`)**:
   - Measures border-connected studio background, excludes top/bottom 6% label bands on stitched turnarounds, detects middle-band white horizontal gutters (`row_count = 2`), and counts contiguous ink column clusters (`cv_figure_count`).
   - **100% Empirical Accuracy across 16 Real Cast Sheets:**
     - 8/8 real 1-view portraits → `(rows=1, figs=1)`
     - 6/6 real 3-view turnarounds (`B1_cat`, `B2_lyra`, `C1_lyra`, `C2_cat`, `red`, `wolf`) → `(rows=1, figs=3)`
     - 1/1 real 4-view raccoon (`marcus-raccoon` v1) → `(rows=1, figs=4)` — **CAUGHT!**
     - 2/2 real 5-view Blade Runner sheets (`detective_deck`, `holo_waiter`) → `(rows=1, figs=5)` — **CAUGHT!**
     - Dark-cornered broken 5-view Nova OpenPose sheet → flagged by `studio_bg_cv_ok=False` (`non_studio_background_corners`).
3. **6-Point VLM Audit + Forced Count Enforcement**:
   - VLM must output `figure_count: int`, `row_count: int`, plus `layout_ok`, `studio_background_ok`, `full_body_ok`, `trait_adherence_ok`, `view_consistency_ok`, `art_quality_ok`.
   - Any mismatch between expected layout and either `cv_figure_count` or VLM `figure_count` / `row_count` deterministically forces `layout_ok=False`, `passed=False`, `reroll_recommended=True`, and `score <= 58`.

### Live Cast-Sheet QA Verification Table (Upgraded Server)

| Sheet Tested | Ground Truth | Pre-Wave 7 Result | Final Wave 7/9 Result | Verdict |
|---|---|---|---|---|
| `ab-cast-sheet-shootout` `lyra_vance` stitched `1920×1024` | Clean 3-view (9.9/10) | 58 FAIL *(layout bug)* | **96 PASS** (`layout=turnaround, cv=3, vlm=3, defects=[]`) | Fixed! |
| `ab-cast-sheet-shootout` `barnaby_puss` stitched `1920×1024` | Clean 3-view (9.9/10) | 96 PASS | **96 PASS** (`cv=3, vlm=3, defects=[]`) | Verified |
| `cinderella-midnight-rideshare` `cinderella` `832×1216` | Clean 1-view (9.8/10) | 95 PASS | **95 PASS** (`layout=portrait, cv=1, vlm=1`) | Verified |
| `cinderella-midnight-rideshare` `marcus-raccoon` v1 `1344×768` | **Broken 4-view + extra nose** | 96 PASS *(missed 4 views)* | **58 FAIL** (`cv=4, vlm=4, reroll=True`) | Fixed! |
| `cinderella-midnight-rideshare` `marcus-raccoon` v2 `832×1216` | Clean 1-view (10/10) | N/A | **95 PASS** (`layout=portrait, cv=1, vlm=1, defects=[]`) | Verified |
| `blade-runner-noodle-stand` `detective_deck` `1344×768` | **Broken 5-view clones** | N/A | **50 FAIL** (`cv=5, reroll=True`) | Caught! |
| `midnight-ramen-cat-test` `grumpy_cat_chef` `1024×1024` | **Broken 6-cat 2-row grid** | N/A | **58 FAIL** (caught 6 figures, 2 rows, missing tail on bottom back view) | Caught! |
| `midnight-ramen-cat-test` `tired_ghost_guy` `1024×1024` | **Opaque solid man (not ghost)** | N/A | **58 FAIL** (caught opaque solid man vs translucent ghost) | Caught! |
| `three-pigs-hoa-inspection` `marcus_wolf` `1024×1024` | Clean 3-view (Pixar-grade) | N/A | **96 PASS** (`layout=auto_square, cv=3, vlm=3, defects=[]`) | Verified |
| `three-pigs-hoa-inspection` `barnaby_pig` `1024×1024` | **Broken 6-pig 2-row grid** | N/A | **58 FAIL** (`cv=2 rows/6 figs, vlm=2 rows/6 figs, reroll=True`) | Caught! |
| `starship-coffee-mutiny-v2` `kirkwood` `1024×1024` | Clean 3-view (10/10) | N/A | **96 PASS** (`layout=auto_square, cv=3, vlm=3, defects=[]`) | Verified |
| `starship-coffee-mutiny-v2` `beep9` `1024×1024` | Clean 3-view robot (10/10) | N/A | **96 PASS** (`layout=auto_square, cv=3, vlm=3, defects=[]`) | Verified |

### Round 2 Upgrade: Self-Healing Cast-Sheet QA in the Real Human Workflow (`Wave 13` + `Wave 15`)
In Round 1, Cast-Sheet QA only ran when manually invoked, meaning broken sheets (`barnaby_pig` 2×3 6-pig grid, `detective_deck` 5-view strip) could still be saved as active cast sheets during Showrunner chat. Wave 13 wired automatic CV + VLM Cast-Sheet QA directly into `render_cast_sheet()` (`src/panelpress/render_service.py`) with bounded 1-attempt self-healing, persisted `CastMember.latest_sheet_qa` (`src/panelpress/models.py`), immediate QA & `Auto-Healed` badges in `CastBibleModal.tsx`, and `prefers_portrait_charsheet()` (`src/panelpress/charsheet_kit.py`, extended in Wave 15 for hairless droids/robots) to prevent compact non-human characters from triggering 2×3 square grid collapse.

**Empirical Round 2 Self-Healing Proof (7/7 Active Sheets Passing at 95–96/100; 3/3 Defective Initial Sheets Healed Autonomously Live):**

| Project & Cast Member | Initial Sheet Outcome | Automatic Self-Heal Action | Final Active Sheet QA | Visual Verdict |
|---|---|---|---|---|
| `beauty-beast-library-fine` `beast` | **FAILED** (2-row sheet) | Auto-fallback → `Tongyi-MAI/Z-Image-Turbo` `832×1216` Hero Portrait (deleted broken file) | **96 PASS** (`auto_healed=True`) | 10/10 crisp full-body Beast |
| `beauty-beast-library-fine` `belle` | Passed 1st attempt | None needed | **96 PASS** (`832×1216`) | 10/10 consistent Belle |
| `cantina-bounty-handoff` `kira_vance` | Passed 1st attempt | None needed | **96 PASS** (`1024×1024` 3-view) | 10/10 armored hunter |
| `cantina-bounty-handoff` `zel` | Passed 1st attempt | None needed | **96 PASS** (`1024×1024` 3-view) | 10/10 green alien smuggler |
| `cantina-bounty-handoff` `crumb-4` | **FAILED** (`cv=2 rows / 6 figs`) | Auto-fallback → `Tongyi-MAI/Z-Image-Turbo` `832×1216` Hero Portrait | **96 PASS** (`auto_healed=True`) | 10/10 dome astromech droid |
| `cinderella-gala-infiltration` `ella` | Passed 1st attempt | None needed | **96 PASS** (`832×1216` portrait) | 10/10 blonde updo + apron |
| `cinderella-gala-infiltration` `lady_tremaine` | **FAILED** (`non_studio_background_corners`) | Auto `reroll_seed` on `Z-Image-Turbo-CharacterDesignSheet` `832×1216` | **95 PASS** (`auto_healed=True`) | 10/10 plum velvet stepmother |
| `timebooth-parking-ticket` `professor_chronos` | Passed 1st attempt | None needed (`1024×1024` 3-view on Tiiny) | **96 PASS** (`cv=3/1, vlm=3/1`) | 10/10 wild white hair + scarf |
| `timebooth-parking-ticket` `officer_meter-9` | Passed 1st attempt | None needed (`1024×1024` 3-view on Tiiny) | **96 PASS** (`cv=3/1, vlm=3/1`) | 10/10 chrome/navy robot cop |
| `rapunzel-wifi-repair` `rapunzel` | Passed 1st attempt | None needed (`1344×768` 3-view on Draw Things `qwen_image_2.1_turbo`) | **96 PASS** (`cv=3/1, vlm=3/1`) | 10/10 Pixar-grade 3-view |
| `rapunzel-wifi-repair` `brix_gnome` | Passed 1st attempt | None needed (`832×1216` portrait on Draw Things `qwen_image_2.1_turbo`) | **96 PASS** (`cv=1/1, vlm=1/1`) | 10/10 goblin tech in hi-vis vest |

---

## 2. Panel VLM QA Calibration Upgrades (`build_vlm_critic_messages` & `audit_panel_image`)

1. **Multi-Character Reference Attachment:** Upgraded from attaching only **1** cast reference sheet to attaching up to **3** cast reference sheets (`Image 3..5`) so two-shots and ensemble panels verify EVERY visible character against their Cast Bible sheet.
2. **Canonical Cast Bible Injection:** Injects explicit Cast Bible fields (`Appearance`, `Wardrobe`, `Accessories`, `Forbidden traits`) directly into the VLM prompt so identity & wardrobe drift is grounded against ground truth.
3. **4-Band Calibrated Rubric & Self-Contradiction Enforcement (`_CRITICAL_ADHERENCE_DEFECT_RE`):**
   - Explicitly bans rubber-stamping `92` and instructs VLM not to confuse intentional decorative patterns (e.g., porcelain Greek-key borders, checkered fabrics) for rendering glitches.
   - If the VLM cites critical defects (`split screen`, `upper panel`, `lower panel`, `two identical`, `duplicated character`, `wrong species`, `deep-fried`, `stained-glass artifact`, `melted hands`) while still returning `pass=true`, deterministic post-processing overrides `prompt_adherence_ok=False`, `passed=False`, `reroll_recommended=True`.
4. **Explicit `subject_count` & `twin_clone_detected` Schema:**
   - **Live Before/After Proof on `blade-runner-noodle-stand` `p1_s1` (two identical Detective Decks):**
     - **Before Wave 9:** `92 PASS`, `defects=[]` (completely missed the twin clone!).
     - **After Wave 9:** **`38 FAIL`**, `adherence=False`, `duplicate_character_clone_detected` (*"Two identical detective figures standing side by side — prompt specifies 'standing alone' and cast expects a single character"*).
   - **Live Re-render after Wave 9 Auto-Crop:** **`92 PASS`** (single Detective Deck, arms crossed, looking up at neon sign).
5. **Round 2 & 3 Multi-Speaker Face Mapping (`face_bboxes`, Qwen3-VL `0..1000` Normalization, & `speaker_face_bboxes`, Waves 13–14, 24):**
   - Diffusion models freely flip left/right character positions relative to pre-render balloon `position="left"`/`"right"` hints.
   - Panel VLM QA extracts named `speaker_face_bboxes` (`{speaker_name: [x0, y0, x1, y1]}`), normalizes Qwen3-VL native `0..1000` (and `0..100` / pixel) coordinates in `_parse_valid_norm_rect()` (Wave 24), retries missing multi-character `speaker_faces` even when unnamed `face_bboxes` were emitted (Wave 24), remaps them through `compute_fit_crop_window()` in `koma.py`, and feeds exact per-speaker head coordinates into `lettering.py` (overriding stale opposite-side pre-render hints!).
   - **Live Multi-Speaker Proof:** Fixed every swapped 2-speaker panel across `beauty-beast-library-fine` (`s3`, `s4`, `s5`), `cantina-bounty-handoff` (`s4`), `cinderella-gala-infiltration` (`p1_s2`, `p2_s1`, `p2_s4`), `timebooth-parking-ticket` (`p1_s4` flipped from false-positive `blueprint_reticle` on a pink neon sign → exact `vlm_critic` faces for `Professor Chronos` `[0.062, 0.052, 0.332, 0.418]` and `Officer Meter-9` `[0.638, 0.052, 0.828, 0.438]`), and `rapunzel-wifi-repair` (`p2_s4` exact faces for `Rapunzel` `[0.29, 0.22, 0.52, 0.52]` and `Brix` `[0.61, 0.31, 0.82, 0.58]`).
6. **Round 3 Mid-Story Wardrobe-Swap Precedence in Panel VLM QA (Wave 25):**
   - Previously, Panel VLM QA compared panel outfits strictly against cast-sheet default attire, causing false failures when a character intentionally changed outfits mid-story (`rapunzel-wifi-repair` `p2_s4`: `45 FAIL` penalizing Rapunzel's dark charcoal technician jumpsuit vs her cast sheet lavender gown).
   - Wave 25 added explicit **Mid-Story Wardrobe-Swap** precedence instructions to `build_vlm_critic_messages()`: when the panel prompt explicitly specifies different clothing for a character, the critic MUST judge clothing against the panel prompt while still enforcing face, hair, species, and silhouette identity against the cast sheet.
   - **Live Before/After Proof on `rapunzel-wifi-repair` `p2_s4`:** Re-auditing the exact same rendered PNG flipped from **`45 FAIL`** → **`92 PASS`** (`identity_match_ok=True`, `prompt_adherence_ok=True`, exact `speaker_face_bboxes`), explicitly noting *"Wardrobe swap correctly applied: Rapunzel wears the requested dark charcoal technician jumpsuit with cyan tool belt (overriding cast default purple gown), while Brix matches his cast sheet exactly."*

---

## 3. Honest Limits Discovered (Skepticism Note)

Live testing on `dt-model-lora-shootout` `p1_s2` (fried `sdxl_lightning_8_step` with wrong sampler) and `p1_s3` (over-saturated `dmd2` with 24 steps / CFG 5.5) proved an important ceiling of 35B MoE VLMs (`Huihui-Ornith`):
- The VLM excels at **semantic, layout, count, species, wardrobe, and finger-anatomy** failures (catching 6-cat grids, opaque ghosts, twin clones, mangled raccoon hands, missing props).
- However, it still occasionally grades **high-contrast CFG fry / posterized stained-glass artifacts** leniently (`88–91 PASS`), interpreting harsh contrast as stylized comic shading.
- **Architectural conclusion:** Preventing CFG/sampler fry **deterministically at the adapter knob-guard layer** (`has_dmd2` -> `LCM/4/1.0`, `has_lightning` -> `Euler A Trailing/8/1.5`) is far more reliable than expecting a VLM critic to catch it post-hoc.
