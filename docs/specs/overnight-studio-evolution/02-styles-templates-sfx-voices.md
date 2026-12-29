# Styles, Templates, Sound Effects, Music & Voices Architecture (02)

## 1. Visual Style System (13 → 31 Presets, 7 → 24 Borders, 0 → 16 Physical Print Finishes)

PanelPress expanded from 13 static style presets to **31 full genre presets** (`src/panelpress/style_presets.py`), paired with **24 procedural panel-chrome borders** and **16 deterministic NumPy/Pillow physical print finishes** (`apply_style_print_finish()` in `src/panelpress/compositor/koma.py`). Every preset preserves canonical `"gutter_color": "#F4F5F8"` (`(244, 245, 248)`) to honor `AGENTS.md` §4 print invariants while expressing paper character via `paper_tint_hint` and per-panel finishing passes applied **after** `harmonize_page_panel_tones()`.

### 18 New Style Presets Added (Waves 1–12)
- **Wave 1 (`4ea61f7`):** `ligne_claire_euro` (`european_clean`), `ukiyoe_woodblock` (`woodblock_double`, RTL), `retro_ova_anime` (`sleek_editorial`), `risograph_zine` (`riso_offset`), `vintage_pulp_halftone` (`vintage_ink`), `gouache_impasto_epic` (`gallery_matte`), `sumie_brush_scroll` (`brush_raw`, B&W RTL).
- **Wave 8 (`38e5ff7`):** `art_nouveau_mucha` (`nouveau_gilded`, Auto-LoRA `ccxl_mucha_art_style_lora_f16.ckpt`), `pixel_art_16bit` (`pixel_bevel`, Auto-LoRA `pixel_art_xl_v1.1_lora_f16.ckpt`), `papercut_diorama` (`shadowbox_cut`, Auto-LoRA `papercut_sdxl_lora_f16.ckpt`).
- **Wave 9 (`9bdc938`):** `stained_glass_gothic` (`stained_glass_lead`, `cathedral_glow`), `blueprint_cyber_manual` (`cyanotype_grid`, `cyanotype_print`).
- **Wave 10 (`44fe631`):** `woodcut_linocut_noir` (`woodcut_carved`, `woodcut_relief`), `claymation_stopmotion` (`clay_diorama`, `miniature_tiltshift`).
- **Wave 11 (`15b4543`):** `art_deco_gilded_noir`, `chiaroscuro_charcoal_sketch`.
- **Wave 12 (`55a0773`):** `vaporwave_dreamscape` (`vaporwave_chrome`, `vhs_chromatic_bloom`), `botanical_illuminated_codex` (`codex_filigree`, `gilded_parchment`).

### Auto-LoRA Style-Lock & Prompt Compiler Fixes
- `_resolve_style_preset_loras()` in `src/panelpress/render_service.py` auto-binds probe-verified, architecture-compatible style LoRAs (including on `environment` establishing shots while keeping character LoRAs excluded there) with automatic cold-cache warming and trigger-prefix injection.
- `strip_negated_photoreal_phrases()` in `src/panelpress/adapters/drawthings_client.py` fixed a latent bug where `"NOT photorealistic"` triggered `photoreal_requested=True` and banned 2D lineart on modern DiT checkpoints.
- `effective_has_refs` gating protects `max_refs=0` DiT models (`anima_*`, `krea_2*`, `z_image*`) so Cast Bible `canonical_hair_lock` DNA is preserved instead of emitting hallucinated reference-portrait instructions, plus real `CastMember` gender field inspection (`archetype`, `personality`, `sheet_notes`, `voice_description`) so male/neutral characters stop defaulting to `1girl, solo` on SDXL.

## 2. Koma-Wari Page Layouts (16 → 32 Templates, 39 → 73 Aliases)

Sixteen new B5 (`1280x1816` RGB) panel compositions were added across `src/panelpress/templates_meta.py` and `src/panelpress/models.py`, complete with `is_cover_page()` / `is_hidden_cover_inset_slot()` helpers, `STORY_TEMPLATE_GUIDE`, and `recommend_template_for_beat()`:

- **Wave 1 (16 → 24):** `full_bleed_splash_1panel`, `manga_4koma_strip`, `diagonal_shonen_clash_5panel`, `cinematic_9panel_grid`, `l_shape_anchor_4panel`, `panorama_and_beats_5panel`, `dual_parallel_split_6panel`, `spotlight_center_5panel`.
- **Wave 9 (24 → 26):** `manga_action_slash_4panel`, `character_spotlight_3panel`.
- **Wave 10 (26 → 28):** `dramatic_reveal_triptych_3panel`, `kinetic_shatter_6panel` (hardened to uniform 24px parallel diagonal gutters).
- **Wave 11 (28 → 30):** `cinematic_flashback_4panel`, `golden_spiral_5panel`.
- **Wave 12 (30 → 32):** `cinema_anamorphic_4tier` (four stacked 2.39:1 letterbox tiers), `radial_impact_5panel` (symmetrically centered at `X=640`, uniform 28px gutters).

## 3. Advanced Comic Typography (`src/panelpress/compositor/lettering.py`)

- **Connected Double Balloons (`Balloon.linked_to`):** Seamless two-pass `draw_balloon_bridge()` fusing speech, shout (with deeper starburst valley penetration), thought clouds, and dashed `_draw_dashed_polyline()` whisper necks, suppressing duplicate tails on same-speaker linked secondary balloons.
- **Curved / Arced Dynamic Visual SFX (`SfxItem.sfx_style`, `angle`, `scale`, `curve` in `[-1.0, 1.0]`):** Six visual styles (`classic_burst`, `impact_burst`, `kinetic_slant`, `neon_glow`, `noir_ink`, `whisper_float`) with tangent-rotated per-character arch placement, `font.getbbox(ch)` ink-centering, and accurate slot-clamped `canvas_bbox` tracking.
- **Saliency-Aware Auto-Placement & Stage-Cue Sync:** `_score_corner_collision()` uses 2D Laplacian detail energy + perimeter background contrast plus extra horizontal clearance on ultra-wide anamorphic strips (`aspect >= 2.1`); shared `parse_dialogue_stage_cues()` strips both `(...)` and `[...]` stage cues (`(whispering)`, `[shouting]`, `(urgently)`) visually and in TTS while auto-upgrading default `"speech"` balloons to dashed whisper, starburst shout, or thought cloud outlines.

## 4. 4-Channel Audio Engine: Foley SFX, Ambient Beds, Adaptive Musical Score & 3-Engine Voices

### 20-Category Physical-Modeling Foley (`sfx_synth.py` v3) & 16 Ambient Beds
- Upgraded to 20 deterministic SHA-256-varied acoustic categories (`target_rms=0.125`, `peak_ceiling=0.68`, ~`5.2 ms`/cue, `0 MiB` VRAM — ~850× faster than `cvssp/audioldm2`), synced with `src/panelpress/sfx_lexicon.py` (`SHIMMER`, `SPARKLE`, `APPLAUSE`, `ARCANE`, `PORTAL`, etc.), plus 16 seamless procedural ambient beds and optional `_try_synthesize_external_sfx()` hook.

### Adaptive Procedural Musical Scene Score (`src/panelpress/score_synth.py` v1)
- Ten seamless phase-locked 24 kHz stereo cyclic themes (`noir_detective`, `art_deco_jazz`, `shonen_heroic`, `cyber_synthwave`, `edo_shamisen`, `whimsical_storybook`, `gothic_cathedral`, `chiptune_16bit`, `quiet_melancholy`, `tense_thriller`) running in `20.9 ms` avg per 8s loop (~229× faster than `facebook/musicgen-small`, `0 MiB` VRAM), with style auto-mapping, smoothed `0.28×` speech ducking, outgoing crossfade tails eliminating scene-switch clicks, `GET /api/audio/catalog`, and optional `extra.music_endpoint` neural score hook.

### Mixed-Engine Expressive Voices, Zero-Shot Cloning & Spatial Stereo Mastering
- Per-character `voice_id`, `voice_speed` (`0.7–1.4×`), `voice_engine_id`, `voice_exaggeration` (`0.25–2.0`), `voice_cfg_weight` (`0.0–1.0`), and uploaded `voice_ref_audio_path` / `voice_ref_text` (auto-transcoded via ffmpeg to 24 kHz mono PCM WAV and copied across `clone_next_chapter`).
- Shared `resolve_beat_tts_engine_id()` routes mixed casts cleanly across local OpenAI-compat Kokoro, expressive Chatterbox, and live NPU `Qwen/Qwen3-TTS-12Hz-1.7B-Base` zero-shot cloning (base64 data-URI `ref_audio`/`ref_text` + content/transcript SHA-256 cache fingerprinting).
- True **2-channel Spatial Stereo Audio Drama WAV** (`POST /api/projects/{slug}/playback/export-mix`) with constant-power B5 coordinate panning (`[-0.65, +0.65]`), scene-aware room acoustics + `thought` Haas shimmer, +1.8 dB presence shelf, 320–3200 Hz radio/comms bandpass DSP, non-harmonic stereo ambient decorrelation, and sample-accurate `beat_timings` driving Motion Comic MP4 and `.srt`/`.vtt` sidecar exports.
