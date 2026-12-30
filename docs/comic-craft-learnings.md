# Comic Craft Learnings & Production Architecture

Concise empirical benchmarks and engineering craft rules distilled from PanelPress's clean-room comic craft study and multi-genre anthology production pipeline (`craft_recipes.yaml`, `writers_room.py`, `script_lint.py`, `compositor/koma.py`, `compositor/lettering.py`, `page_critic.py`, `score_synth.py`, `audio_service.py`, `compositor/video_export.py`).

---

## 1. Empirical Graphic-Novel Benchmarks

Measured across a curated reference corpus (`30` volumes · `4,360` pages · `277` VLM-audited pages · `636` extracted craft principles) and validated across PanelPress's 4-issue (`28`-page, `20`-template) multi-genre anthology:

| Craft Metric | Corpus Benchmark | PanelPress Target / Gate |
| :--- | :---: | :--- |
| **Words per Speech Balloon** | `6` median · `7.9` mean · `13` p90 | Target `5–8` median; warn `>= 15` (`overlong_balloon`) and `> 22` (`overwordy_balloon`) |
| **Silent Breathing Room** | `33.1%` silent pages / beats | `30–40%` wordless interior panels (`low_silent_panel_ratio` below `25%`) |
| **Gutter-Bridging Eye-Lead** | `51.8%` cross-gutter rate | `dynamic_gutter_crossing: true` + selective `cross_gutter` balloons/captions/SFX |
| **Color Script Discipline** | `91.3%` 2-tone analogous restraint | Two harmonious dominant hues + neutral ink/paper; single temperature turn on final panel |
| **Panel Density** | `3.7` mean · `4` median panels/page | Oscillate dense `5–6` panel pages with `1–3` panel widescreen/splash breathers (`20.0%` full-bleed) |

---

## 2. Visual Composition, Eye-Lead & Recessed-Frame Breakouts

### 2.1 Recessed-Frame Genuine-Artwork Pop-Outs (vs. Mirror-Extrusion)
- **Failure Mode (Mirror-Extrusion):** Synthesizing gutter overhang by mirroring border pixels (`strip_rgb[:ext][::-1]`) produces kaleidoscope smearing on textured backgrounds and incoherent blobs when applied to full-bleed scenery (e.g., gears, beams, or dense architecture).
- **Production Pattern (`_composite_panel_breakout` in `src/panelpress/compositor/koma.py`):**
  1. **Zero Mirrored RGB Pixels:** Every pixel painted in the breakout zone comes strictly from the native fitted artwork at its true, un-mirrored spatial coordinates.
  2. **Recessed Border Geometry:** Along active `breakout_edges` (`top`, `bottom`, `left`, `right`), recess the panel boundary inward by `ext` px (`14–40` px scaled by `breakout_strength`, clamped within `band <= slot_dim // 3` and page safe bounds `x >= 14`, `y >= 60`, `x <= PAGE_W - 14`, `y <= PAGE_H - 14`), fill the exposed perimeter band with `gutter_color` (`#F4F5F8`), build `recessed_poly`, and redraw full closed frame chrome via `_draw_panel_border_chrome()` so corners and multi-rule borders stay crisp.
  3. **Foreground Silhouette Isolation:** Composite only a cohesive foreground subject silhouette (via explicit `breakout_mask_path` or Lab/connected-component isolation touching both the interior and outer breakout zone), explicitly rejecting full-width scenery slabs (`comp_span > 0.72 * span`) and skipping `is_inset` floating panels so inset mattes/drop shadows remain intact.

### 2.2 Cross-Gutter Lettering & Neighbor Face Safety
- **Eye-Lead Placement (`_apply_cross_gutter_nudge` in `src/panelpress/compositor/lettering.py`):** When `dynamic_gutter_crossing` or item-level `cross_gutter` is enabled, balloons, captions, and SFX may step `16–36` px across interior panel borders (`y0 >= 84`, `y1 <= PAGE_H - 52`, `x0 >= 44`, `x1 <= PAGE_W - 44`) while keeping at least `~45%` of the bubble anchored over its home panel.
- **Page Critic Invariants (`src/panelpress/page_critic.py`):**
  - Interior pages enforce `_INTERIOR_SAFE_BOUNDS = (6.0, 58.0, PAGE_W - 6, PAGE_H - 6)` so cross-gutter lettering never overlaps the `y = 0..55` folio header bar.
  - Intentional `cross_gutter` items waive `outside_slot` clipping checks while enforcing safe trim AND checking face/eye collisions (`eye > 2%`, `face > 15%`) against **both** the home slot and **neighbor** panels (`neighbor_eye_guards_canvas`).

### 2.3 Camera & Color Craft Rules
- Compose wide/anchor panels with calm negative-space pockets in upper corners (`negative_space_profile`) so balloons never collide with eyes or mouths.
- Replace consecutive talking-head close-ups (`monotonous_shot_scale`) with `three_plane_ots` depth staging, `ecu_micro_insert` hand/object beats, `scale_dwarfing_extreme_wide` architectural shots, and `silent_beat_breathing_room`.
- Canonical print geometry renders at `1280x1816` RGB (`ImageOps.fit(..., LANCZOS)`), with `512x512` native-pixel audit crops and `300.0` DPI Tankobon PDF export.

---

## 3. Decoupled 4-Pass Writers' Room & Anti-Slop Engine

Separating narrative craft from image-prompt engineering prevents plot exposition from leaking into artwork or speech balloons (`src/panelpress/writers_room.py`, `src/panelpress/script_lint.py`).

### 3.1 Four Decoupled Passes
1. **Pass 1 — Story Spine (`WritersRoomSpine`):** Lock `premise`, `human_conflict`, `protagonist_flaw`, `antagonist_logic`, `irreversible_turn`, and `ending_resonance` before generating balloons or art prompts.
2. **Pass 2 — Silent-First Visual Beat Sheet (`VisualBeatSpec`):** Assign `30–40%` of interior panels as `silent: true` (art + optional crisp SFX only), reserve captions for sparse time/place anchors or ironic counterpoint (`<= 2–3` per issue), and mark `cross_gutter_lettering` / `breakout_edges` deliberately.
3. **Pass 3 — Subtext Dialogue Pass:** Write voice-fingerprinted lines (`5–8` words median, `<= 13` words) where characters talk around what hurts, interrupt, and deflect rather than reciting plot mechanics.
4. **Pass 4 — Ruthless Line Editor + Anti-Slop Gate (`deterministic_line_editor` + `audit_dialogue_slop`):** Eliminate structural defects and trim filler without touching rendered panel images.

### 3.2 Cast Voice Fingerprints & Anti-Slop Banlist
- **Cast Voice Fingerprints (`CastMember`):** Anchor each speaker with `cadence`, `subtext_avoidance` (what they talk around), `verbal_habits`, `never_says` (hard-enforced by `never_says_violation`), and `sample_lines`. Prevent `voice_homogeneity` across main speakers.
- **Anti-Slop Gate (`SLOP_LINT_CODES`):**
  - `ai_slop_antithesis`: Blocks `"Not X, [Name] -- Y"`, `"It's not X -- it's Y"`, and `"You think X, but Y"` crutches.
  - `ai_slop_cliche`: Blocks stock melodrama (`"You dare..."`, `"Too late, [Name]"`, `"Enjoy the dark"`, `"Time's up, [Name]"`, `"Impossible...!"`, `"pays empires for..."`).
  - `ellipsis_split_balloon`: Merges consecutive same-speaker balloons split across `...` / `...` into a single tight beat.
  - `narrator_dialogue_leak` & `redundant_narrator_caption`: Converts `"SPEAKER: ..."` caption leaks into speech balloons and flags captions exceeding `18` words or repeating `>= 60%` of the panel's spoken content words.
- **Natural-Case Storage for TTS Safety:** Store captions and balloons in natural Sentence/Title case (the B5 compositor uppercases lettering visually on render) so TTS engines never spell proper nouns letter-by-letter as acronyms.

### 3.3 Cold-Reader Clarity & Any-Brain Director Scaffold
- **Empirical Failure Mode (Cryptic Telegram Over-Compression & Sample-Line Parroting):** Gating strictly on shortness (`audit_dialogue_slop`) without gating on narrative comprehension causes LLMs — especially small local models — to collapse dialogue into unexplained 3–5 word fragments and copy-paste Cast Bible `sample_lines` verbatim out of context, leaving a first-time reader confused about concrete stakes, villain motives, and page-to-page movement.
- **Any-Brain Director Architecture (`plan_story_spine`, `audit_story_coherence`, `rewrite_dialogue_writers_room` `pipeline_mode="full_4pass"`):**
  1. **Durable Story Spine (`ProjectState.story_spine`)**: Locks plain-English `concrete_stakes`, `protagonist_goal`, `antagonist_plan`, `climax_mechanism`, and `setup_payoff_chain` before dialogue is drafted.
  2. **Causal Beat Sheet (`ProjectState.page_beats`)**: Explicitly records `entering_from -> page_goal -> conflict_turn -> exiting_to` per interior page so no scene teleports across locations without a 3–7 word bridge caption or orienting opening line.
  3. **Scene-by-Scene Writing**: Pass 3 writes one interior page at a time with previous-page carry-over and `visible_characters` per slot, keeping small 7B–35B brains focused on local conversational cause-and-effect (6–12 words/balloon alongside 25–35% silent beats).
  4. **Deterministic Coherence + Cold-Reader Blind Table Read (`audit_story_coherence`)**: Flags `sample_line_parroting`, `speaker_not_in_panel`, `cryptic_telegram_dialogue`, `thin_issue_narrative`, `unbridged_scene_jump`, `repeated_line_across_issue`, and `missing_story_spine`, then runs an optional blind LLM Cold-Reader audit (deliberately hiding `synopsis` and `story_spine`) scoring 5 axes (`clarity_and_stakes`, `causal_continuity`, `character_motivation`, `dialogue_naturalness`, `setup_and_payoff`) and feeding exact confusions back into Pass 4 line edits.

---

## 4. Audio Drama & Motion Comic Mastering

### 4.1 Expressive Acting & Multi-Engine Voice Casting
- **Acting Direction (`build_expressive_tts_instructions`, `derive_default_voice_instruct`):** Combine Cast Voice Fingerprints (`cadence`, `speech_style`, `personality`, `subtext_avoidance`) with punctuation-derived micro-acting cues (dash beat-pauses, upward tension on `?`, trailing hesitation on `...`) and prestige-drama realism instructions (`openai_tts` `gpt-4o-mini-tts` and `gemini_tts` `gemini-2.5-flash-preview-tts`).
- **VoiceDesign Prompt Hygiene:** Strip codec-degrading texture adjectives (`"gravelly"`, `"raspy"`, `"smoky"`, `"hoarse"`, `"creaky"`) before sending prompts to VoiceDesign models, and match cast gender/register strictly to each engine's native voice pool.
- **Style DSP & Spatialization (`audio_service.py`):** Pan dialogue/SFX in `[-0.65, +0.65]` from B5 panel/balloon coordinates, apply subtle early reflections (`reverb_amount = 0.18`), and shape delivery per balloon style (`whisper`: `320 Hz` HPF; `thought`: `150 Hz` HPF + soft reflections; `shout`: soft saturation + presence lift; `radio` cues: `320–3200 Hz` bandpass).

### 4.2 Musical Underscore & Loudness Telemetry
- **Loop-Seamless Scoring (`score_synth.py`):** Lock sustained pad/drone partials to integer cycles (`_lock_freq`), wrap decaying tails cyclically (`_add_cyclic`), and roll off harsh upper harmonics (`> 7.5 kHz`) so underscores sit warmly behind `2–4 kHz` speech formants without masking dialogue.
- **Sidechain Ducking & Closed-Loop Balance:** Smoothly duck ambient beds (`0.40x`) and musical score (`0.46x`) under active speech, then run closed-loop stem analysis (`analyze_audio_mix`) to auto-trim score gain toward a `-13.0 dB` score-to-dialogue ratio (`-16` to `-10 dB` target window).
- **Broadcast Mastering Targets (`video_export.py`):**
  - Integrated loudness target: **`-14` LUFS** (pass band `-16` to `-12` LUFS, `0` clipping samples).
  - Final MP4 AAC mux: resample to **`48 kHz`** with `alimiter=limit=0.82:attack=3:release=50:level=disabled`, guaranteeing **`dBTP <= -0.3`** verified via `ffmpeg -af ebur128=peak=true`.
