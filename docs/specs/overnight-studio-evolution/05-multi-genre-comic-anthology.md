# Complete 4-Issue Multi-Genre Comic Anthology (05)

## 1. Anthology Overview

To prove PanelPress on **real full-length comic *issues*** rather than single-page demos, we froze feature code at `86d9e96` and produced a **4-Issue Multi-Genre Comic Anthology** spanning **28 total composited B5 pages**, **20 completely unique interior Koma-Wari templates (zero template reuse)**, **4 distinct flagship image models across cloud CUDA and local Apple Silicon**, **both LTR and RTL reading directions**, **3-engine mixed voice casts** (local Chatterbox + local Kokoro + live NPU `Qwen/Qwen3-TTS-12Hz-1.7B-Base` zero-shot voice cloning), **5 verified binary export formats per issue**, and a **6m 39s stitched 4-Issue Anthology Episode Reel**.

Every single issue achieved **`100/100 READY` Unified Diagnostics**, **`0` diagnostics warnings**, **`0` Tiiny `PP-OCRv6` baked-text warnings**, **`28/28` pages VLM Hybrid Page Critic PASS**, and **`0` Chrome CDP desktop/mobile console or layout errors**.

| Issue | Title & Slug | Genre / Style / Flow | Flagship Model | Pages & Unique Interior Templates | VLM Hybrid Critic (P1..P7) | Readiness |
| :-: | :--- | :--- | :--- | :--- | :--- | :---: |
| **#01** | ***THE GLASS OBSERVATORY: MERIDIAN FRACTURE***<br>`issue01-glass-observatory` | Retro 90s OVA Steampunk<br>`retro_ova_anime` · `sleek_editorial` · **LTR** | **NVIDIA SANA 1.5 1.6B** (RunPod A40) + Qwen 2.1 Turbo Bibles | 7p (23 slots): `establishing_5panel`, `dialogue_duel_5panel`, `turning_point_4panel`, `climax_resolution_spread`, `widescreen_3tier_cinema` | **7/7 PASS:** `100, 84, 92, 100, 100, 84, 100` | **`100/100`** |
| **#02** | ***CRIMSON LANTERN SCROLL: THE FOX OF RAIN BRIDGE***<br>`issue02-crimson-lantern-scroll` | Edo Woodblock Spirit Fantasy<br>`ukiyoe_woodblock` · `woodblock_double` · `ukiyoe_washi` · **RTL** | **Animagine XL 4.0** (RunPod A40, 21/21 panels pure) | 7p (21 slots): `l_shape_anchor_4panel`, `diagonal_shonen_clash_5panel`, `manga_action_slash_4panel`, `full_bleed_splash_1panel`, `panorama_and_beats_5panel` | **7/7 PASS:** `100, 100, 84, 92, 92, 92, 84` | **`100/100`** |
| **#03** | ***THE AZURE ZEPHYR CIPHER: CAPE MERIDIAN MYSTERY***<br>`issue03-azure-zephyr-cipher` | Franco-Belgian Adventure Mystery<br>`ligne_claire_euro` · `european_clean` · **LTR** | **Alpha-VLLM Lumina-Image-2.0** (RunPod A40, 21/23 + 2 local heals) | 7p (23 slots): `escalation_hero_insets`, `cinematic_flashback_4panel`, `dual_parallel_split_6panel`, `dramatic_reveal_triptych_3panel`, `silent_decompression_4panel` | **7/7 PASS:** `100, 92, 84, 100, 84, 100, 100` | **`100/100`** |
| **#04** | ***THE ASHEN RELIQUARY: BELLS OF THE SUNKEN ABBEY***<br>`issue04-ashen-reliquary` | Gothic Gouache Dark Fantasy<br>`gouache_impasto_epic` · `gallery_matte` · `gouache_canvas` · **LTR** | **Playground v2.5 EDM** (Local Apple Silicon Draw Things, **\$0.00 cloud**) | 7p (25 slots): `spotlight_center_5panel`, `radial_impact_5panel`, `cinema_anamorphic_4tier`, `character_spotlight_3panel`, `kinetic_shatter_6panel` | **7/7 PASS:** `100, 84, 84, 100, 92, 92, 100` | **`100/100`** |

## 2. Verified 5-Format Binary Export Receipts (All 4 Issues + 4-Issue Episode Reel)

Every issue was exported via `POST /api/projects/{slug}/export/all` with full binary verification (`300.00 DPI` PDF MediaBox `[0 0 307.2 435.84]`, CBZ `ComicInfo.xml` XML tags + 7/7 SHA-256 image parity, Webtoon `800px` slice widths, `24 kHz` 2-channel Stereo Audio Drama WAV, and `1280×720 @ 24fps` H.264/AAC Motion Comic MP4 + `.srt`/`.vtt`):

| Issue | 7p PDF (`300.00 DPI`) | CBZ (`ComicInfo.xml`) | Webtoon ZIP (`800px`) | Stereo Audio WAV (`24 kHz 2ch`) | Motion Comic MP4 (`1280×720 24fps`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **#01** | `3,123,636 B` (7p) | `24,971,335 B` (`FrontCover`+5+`BackCover`) | `20,302,678 B` (`19` slices) | `10,853,316 B` (`113.05s`, 34 beats, 9 SFX) | `35,274,267 B` (`115.47s`, `25` cues) |
| **#02** | `2,428,029 B` (7p) | `21,361,369 B` (`Manga=YesAndRightToLeft`, 7/7 SHA) | `17,617,614 B` (`19` slices) | `8,418,268 B` (`87.69s`, `edo_shamisen`, 5 SFX) | `19,772,318 B` (`90.11s`, `19` cues) |
| **#03** | `2,764,443 B` (7p) | `22,430,773 B` (`Manga=No`, 7/7 SHA) | `18,893,140 B` (`20` slices) | `8,779,912 B` (`91.46s`, `art_deco_jazz`, 5 SFX) | `26,880,649 B` (`93.87s`, `20` cues) |
| **#04** | `2,547,080 B` (7p) | `21,000,594 B` (`Manga=No`, 7/7 SHA) | `21,316,794 B` (`23` slices) | `9,478,176 B` (`98.73s`, `gothic_cathedral`, 6 SFX) | `26,790,357 B` (`101.15s`, `20` cues) |
| **4-Issue Reel** | — | — | — | — | **`103,804,825 B` (`398.93s` / `6m 39s`, `84` unified cues, 4 chapters)** |

## 3. Empirical Perceptual QA Lessons Learned (Audible + High-Res Visual Audit)

Going beyond automated tests to **actually listen to the rendered Audio Drama WAVs** and inspect all **28 composited pages at high resolution** surfaced four critical real-world production lessons that automated checks alone would have missed:

1. **Voice Engine Gender Calibration (Issue #02):** Assigning a Kokoro male token (`am_michael`) to a local Chatterbox endpoint caused male protagonist Renji Takahashi to speak in Chatterbox's default female voice (with a short-clip EOS hallucination). Reassigning Renji to Kokoro `am_michael`, Lady Koyuki to Chatterbox `af_aoede` (`exaggeration=0.30, cfg_weight=0.70`), and Magistrate Kurogane to live NPU `Qwen3-TTS` zero-shot cloning resolved gender accuracy cleanly while keeping all 3 live TTS engines active.
2. **ALL-CAPS Captions Trigger TTS Acronym Spelling (Issues #02–#04):** Storing captions in ALL-CAPS caused Kokoro TTS to spell out proper nouns letter-by-letter (`"C-A-P A-Z-U-R"`, `"V-A-L-M-O-N-T"`, `"Saint V-E-R-A's"`). Because `lettering.py` uppercases captions visually on the B5 canvas automatically, storing narration in natural Sentence/Title case guarantees both authentic comic lettering and fluent TTS pronunciation.
3. **Acoustic Semantic Mismatch on `HUM!` SFX (Issue #04):** Using `"HUM!"` for a gothic abbey reliquary lantern routed to `sfx_synth.py`'s `tech_ping` category (a sci-fi sonar/boing). Swapping to `"CRACKLE!"` (`fire_sizzle`) immediately aligned the acoustic cue with the medieval candlelit scene. *(Future post-freeze improvement: split `"HUM"` into an organic low-drone category separate from `"SONAR"`/`"RADAR"`.)*
4. **Prompt & Continuity Discipline Across Models:**
   - **SANA 1.5 1.6B (Issue #01):** Fastest cloud throughput (`~3s`/panel), zero baked text, vibrant 90s cel OVA consistency when paired with Cast/Location Bibles.
   - **Animagine XL 4.0 (Issue #02):** Unrivaled Edo woodblock inkwork and RTL manga framing (`5–6s`/panel); occasionally paints traditional red Edo chop seals that add authentic woodblock flair.
   - **Lumina-Image-2.0 (Issue #03):** Gallery-grade sunlit Franco-Belgian Ligne Claire architecture and clean vehicle rendering (`6–12s`/panel); multi-character cockpit close-ups benefit from Kontext reference locking (`qwen_image_2.1_turbo`) to prevent facial-hair drift across pages.
   - **Playground v2.5 EDM (Issue #04, Local Apple Silicon):** Lush gallery-matte impasto gouache lighting (`\$0.00` cloud cost); requires concrete visual locks (avoiding ambiguous phrases like `"knotted linen wrapped across his brow"`, which triggers turbans/bandages) and concrete architectural nouns instead of abstract `"impasto vortex"` prompts.

## 4. Known Post-Freeze Follow-Ups
- **Episode Reel Per-Chapter Music Override (`score_synth.py:118`):** Individual Audio Drama WAVs & Motion Comic MP4s for Issues #03 and #04 use their explicit `art_deco_jazz` and `gothic_cathedral` scores, while `POST /export/episode-reel` currently passes `music_theme=None` per chapter (falling back to `quiet_melancholy` for `ligne_claire_euro` and `gouache_impasto_epic`). Persisting a project-level `default_music_theme` field or per-chapter theme map in `EpisodeReelExportRequest` will unify standalone and stitched scores.
- **Separate `"HUM"` from `tech_ping` in `sfx_synth.py`:** Route `"HUM"` / `"DRONE"` to a warm resonant low harmonic hum rather than `"SONAR"`/`"RADAR"` pings.
- **Auto-normalize ALL-CAPS narration before TTS synthesis in `audio_service.py`:** Automatically title/sentence-case ALL-CAPS caption strings right before sending to TTS engines so human authors or agents can never accidentally trigger letter-by-letter acronym spelling.
