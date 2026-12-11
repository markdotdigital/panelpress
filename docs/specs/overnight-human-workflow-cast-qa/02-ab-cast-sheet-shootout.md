# 02 — A/B/C Cast-Sheet Shootout & Downstream Adherence Analysis

**Project Showcase Slug:** `ab-cast-sheet-shootout` (12 cast sheets + 12 clean unconfounded Qwen 2.1 Kontext panels across 3 composited B5 pages)  
**Test Subjects:**
1. **Sci-Fi Human with Asymmetric Traits:** *Captain Lyra Vance* — auburn braided ponytail, amber eyes, faint scar over right eyebrow, crimson cropped leather flight jacket with gold collar insignia, dark charcoal ribbed flightsuit, scuffed boots, brass goggles on forehead, **titanium silver cybernetic LEFT forearm only** (natural right arm).
2. **Fairy-Tale Non-Human:** *Sir Barnaby Puss* — ginger tabby cat with bright green eyes, white muzzle/paws, bushy striped tail, emerald green velvet cape with gold clasp, wide-brimmed dark brown feathered cavalier hat, cuffed brown leather boots, silver-hilted rapier in red sash belt.

---

## 1. Phase A — Cast Sheet Generation Across Checkpoints & Strategies (12 Sheets Audited)

| Strategy | Character | Model & Geometry | Visual Grade | Key Findings |
|---|---|---|---:|---|
| SDXL Portrait | Lyra Vance | `nova_anime_xl` `832×1216` | 6.5/10 | Made **BOTH** arms cybernetic (failed left-only asymmetry); turned charcoal flightsuit into glossy black latex. |
| SDXL Portrait | Lyra Vance | `wai_shuffle_noob` `832×1216` | 7.0/10 | Better linework, still failed left-only cyber arm symmetry & flightsuit fabric. |
| SDXL Portrait + OpenPose | Sir Barnaby Puss | `nova_anime_xl` + human OpenPose | **3.0/10** | Human OpenPose skeleton stretched the cat into awkward humanoid proportions; turned brown cavalier hat into a green wizard hat. |
| SDXL 1-Pass Turnaround + OpenPose | Lyra Vance | `nova_anime_xl` `1344×768` | **2.5/10** | Duplicated side profile into **5 views**, lost cybernetic arm completely, lost crimson jacket. |
| **Strategy A: 1-View Hero Portrait** | Lyra / Barnaby | `qwen_image_2.1_turbo` `832×1216` (~45s) | **9.8 / 9.8** | Exact left-only cyber arm, scar, goggles, emerald cape, brown feathered hat, pure white studio bg. |
| **Strategy B: 1-Pass 3-View Turnaround** | Lyra / Barnaby | `qwen_image_2.1_turbo` `1344×768` (~65s) | **9.2 / 9.4** | Clean 3-view Front/Side/Back in 1 shot; slight Back-view drift on asymmetric arm. |
| **Strategy C: 2-Stage Stitched Turnaround** | Lyra / Barnaby | `qwen_image_2.1_turbo` Hero -> Side + Back -> `1920×1024` (~160s) | **9.9 / 9.9** | Studio-grade 100% consistency across Front, Side, and Back — even the Back view preserves Lyra's exact left-only cyber arm and Barnaby's exact cape/tail/boots. |

---

## 2. Phase B — Unconfounded Downstream Panel Shootout (12 Panels on Qwen 2.1 Kontext)

All 3 strategies were evaluated on the exact same 4-panel test battery (solo action, tight close-up, solo non-human action, and side-profile two-shot interaction) using fixed seeds and clean single-reference resolution:

| Panel Test | Strategy A: 1-View Hero Portrait (`p1`) | Strategy B: 1-Pass 3-View Turnaround (`p2`) | Strategy C: 2-Stage Stitched `1920×1024` (`p3`) |
|---|---:|---:|---:|
| **S1 — Solo Lyra Bridge Action** | **9.5/10** (107.6s, VLM 95) | **9.6/10** (88.1s, VLM 95) | **9.7/10** (85.1s, VLM 94) |
| **S2 — Tight Close-Up Lyra** | **9.0/10** (94.9s, VLM 96, scar flipped left) | **9.8/10** (91.2s, VLM 92) | **9.6/10** (84.4s, VLM 92) |
| **S3 — Solo Barnaby Puss Action** | **9.8/10** (114.3s, VLM 96) | **9.8/10** (110.6s, VLM 96) | **9.2/10** (106.2s, VLM 96, dual rapiers) |
| **S4 — Side-Profile Two-Shot (Lyra + Barnaby)** | **8.5/10** (85.0s, VLM 96 — **Front-Pose Lock**: Barnaby stares forward at camera instead of facing Lyra!) | **9.5/10** (85.1s, VLM 96 — **True 3D Side Profile** of BOTH characters facing each other!) | **9.3/10** (81.7s, VLM 94 — True 3D side profile + exact asymmetric cyber arm) |
| **Mean Human Visual Score** | **9.20 / 10** | **9.68 / 10 (BEST SPEED/QUALITY)** | **9.45 / 10 (BEST SHEET CONSISTENCY)** |

### Core Takeaway: Why 3-View Turnarounds Beat 1-View Portraits Downstream
1. **1-View Hero Portraits cause Front-Pose Camera Lock** in two-shots and dynamic angles (`p1_s4`): Qwen has only ever seen the character facing straight forward, so it resists turning them into clean 90-degree profiles.
2. **3-View Turnarounds teach Qwen 3D side & back silhouettes** (`p2_s4` & `p3_s4`): when passed uncropped on wide/medium canonical-wardrobe shots, BOTH characters naturally turn to face each other in crisp side profile while preserving asymmetric props and outfits!
3. **Strategy B (1-Pass Turnaround on Qwen 2.1, `1344×768`, ~65s)** offers the best default speed/quality ratio; **Strategy C (2-Stage Stitched `1920×1024`, ~160s)** is the gold standard for hero leads with asymmetric limbs, tattoos, or intricate rear silhouettes.

---

## 3. Five Critical Cast-Adherence Bugs Discovered & Permanently Fixed

### 3.1 Duplicate Cast Sheet Reference Bug (`src/panelpress/render_service.py`)
- **Discovery:** In the initial shootout pass, passing both `slot.reference_images=[sheet]` and `character_profile_ids=[member_id]` caused `resolve_slot_reference_images()` to attach the **same sheet twice** (`[sheet, sheet]`), triggering twin clone cats in `p1_s3` and a 2-panel horizontal split-screen in `p1_s4`.
- **Fix:** Deduplicated explicit `slot.reference_images` against every member's `sheet_paths` and `variant_sheets` so an explicit sheet replaces rather than duplicates the member's default sheet.

### 3.2 Implicit SDXL Default Silently Dropping All Cast Sheets (`src/panelpress/render_service.py`, `src/panelpress/adapters/drawthings_client.py`)
- **Discovery:** On baseline `red-hood-neon-delivery-v1`, PanelPress spent 3.5 minutes generating cast sheets for Red and Wolf, then rendered all 4 panels using `engine.default_model` (`nova_anime_xl_f16.ckpt`) — which ignores `reference_images` on Draw Things gRPC! Result: Wolf's neon lime vest turned orange in `p1_s3`, and Red + Wolf **merged into a single wolf-eared anime girl hybrid** in `p1_s4`!
- **Fix:** Added `model_explicit` tracking so when a user/slot has NOT explicitly locked a model and cast reference sheets are attached on Draw Things, PanelPress automatically upgrades from non-reference SDXL defaults to an installed reference-capable model (`qwen_image_2.1_turbo_q8p.ckpt` / FLUX Kontext). Explicit model choices remain 100% respected.

### 3.3 `has_attire_change` False-Positive Head-Only Cropping (`src/panelpress/adapters/base.py`, `src/panelpress/adapters/drawthings_client.py`)
- **Discovery:** `DrawThingsGrpcAdapter.render_panel()` scanned `req.prompt` for `"wearing "`, `"jacket"`, `"hoodie"`, `"dress"`, `"coat"`, etc., and triggered `head_only=True` cropping — throwing away a character's entire body, wardrobe, cyber arm, and 3-view turnaround whenever their canonical outfit was described in the panel prompt!
- **Fix:** Passed `canonical_wardrobes` on `AdapterRenderRequest`, removed bare `"wearing "` as a trigger, and only crop to `head_only=True` on explicit undressed/override tokens or genuine wardrobe swaps (garment noun absent from canonical wardrobe). On wide/medium canonical-wardrobe shots, full single-row landscape 3-view turnarounds (`1.5 <= w/h <= 2.35`) are preserved uncropped for 3D side/back pose freedom; close-ups crop to upper bust (`portrait_only=True`), and legacy square sheets crop to a single front figure.

### 3.4 `extract_single_subject_ref_for_kontext()` Ceiling & Stitcher Hairlines (`src/panelpress/adapters/drawthings_grpc.py`)
- **Discovery:** The aspect ratio ceiling (`1.65`) silently rejected both `1344×768` (`1.75`) and `1920×1024` (`1.875`) stitched turnarounds; header/footer text banners and `(230,232,236)` stitcher divider lines also broke vertical gutter detection.
- **Fix:** Raised aspect ratio ceiling to `2.35`, excluded top/bottom `5.5%` label bands on wide turnarounds, and raised the ink delta threshold (`22.0 -> 28.0`) to ignore subtle divider hairlines cleanly.

### 3.5 `Z-Image-Turbo-CharacterDesignSheet` Aspect-Ratio Cloning + Tiiny Reference Cropping (`src/panelpress/render_service.py`, `src/panelpress/adapters/tiiny.py`, `src/panelpress/charsheet_kit.py`)
- **Discovery:** Empirical live comics (`cinderella-midnight-rideshare` & `blade-runner-noodle-stand`) proved `YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet` produces **3 clean views at `1024×1024`** (`red`, `wolf`), but **4–5 duplicate views 100% of the time (3/3) when stretched to `1344×768`** (`marcus-raccoon` 4 views, `detective_deck` 5 views, `holo_waiter` 5 views). Passing that 5-view sheet uncropped to Tiiny `Qwen-Image-2.1` directly caused **twin cloned Detective Decks** in `blade-runner-noodle-stand` `p1_s1`!
- **Fix:**
  1. Kept `zimage_charsheet` turnaround sheets at native `1024×1024` (preventing 4–5 clone stretching) while keeping `1344×768` for Qwen/SDXL/FLUX.
  2. Added single-subject auto-cropping in `TiinyAdapter.render_panel()` whenever a reference sheet is a close-up, square grid, or detected by CV as having `>= 4` figures or `>= 2` rows. Re-rendering `blade-runner-noodle-stand` `p1_s1` immediately eliminated the twin clone and turned it into a single moody Detective Deck (92 PASS, 9.8/10 visual).
  3. Added `is_non_human_subject()` in `charsheet_kit.py`, auto-disabled human OpenPose ControlNet for animals/robots/creatures unless explicitly requested, removed `"1girl"` / forced `"shoes"` from non-human cast sheet prompts, and corrected `supports_reference` honesty (`False` for SDXL on Draw Things gRPC).
