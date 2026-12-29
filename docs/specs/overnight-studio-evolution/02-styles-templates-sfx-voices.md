# Styles, Templates, Sound Effects & Voices Architecture (02)

## 1. Visual Style System (13 → 20 Presets, 7 → 13 Border Chromes)

Seven new genre presets were added in `src/panelpress/style_presets.py`, paired with six new procedural panel-chrome renderers in `src/panelpress/compositor/koma.py` and matching camera/lighting entries in `src/panelpress/data/craft_recipes.yaml`:

| Preset ID | Label | Border Chrome | Mode / Flow | Default SFX Style | Paper Tint Hint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ligne_claire_euro` | Ligne Claire (Euro) | `european_clean` | Color · LTR | `kinetic_slant` | `#F7F3E9` |
| `ukiyoe_woodblock` | Ukiyo-e Woodblock | `woodblock_double` | Color · RTL | `noir_ink` | `#F5EFE0` |
| `retro_ova_anime` | Retro 90s OVA Cel | `sleek_editorial` | Color · LTR | `neon_glow` | `#F4F1F8` |
| `risograph_zine` | Risograph Indie Zine | `riso_offset` | Color · LTR | `kinetic_slant` | `#F6F2EB` |
| `vintage_pulp_halftone` | Vintage Pulp & Silver Age | `vintage_ink` | Color · LTR | `impact_burst` | `#F3EBD8` |
| `gouache_impasto_epic` | Gouache Impasto Epic | `gallery_matte` | Color · LTR | `whisper_float` | `#F4F0E8` |
| `sumie_brush_scroll` | Sumi-e Ink Wash Manga | `brush_raw` | B&W · RTL | `noir_ink` | `#F2F0EC` |

### Preserved Print Invariant
Every preset keeps canonical `"gutter_color": "#F4F5F8"` (`(244, 245, 248)`) to preserve full B5 compositor invariant compatibility (`AGENTS.md` §4). Warm archival/paper tones are exposed via `paper_tint_hint` for UI swatch cards and optional stylistic hints without breaking gutter assertions.

## 2. Koma-Wari Page Layouts (16 → 24 Templates, 39 → 51 Aliases)

Eight new B5 (`1280x1816` RGB) panel compositions were added in `src/panelpress/templates_meta.py` and `src/panelpress/models.py`:

1. `full_bleed_splash_1panel` — Monumental single-frame opener/climax splash.
2. `manga_4koma_strip` — Classic vertical 4-beat comedic/slice-of-life strip.
3. `diagonal_shonen_clash_5panel` — Angled dynamic gutters built for combat exchanges.
4. `cinematic_9panel_grid` — Precision 3×3 Watchmen-style dramatic pacing grid.
5. `l_shape_anchor_4panel` — Tall anchor column paired with stacked narrative beats.
6. `panorama_and_beats_5panel` — Sweeping upper/horizon panorama over 4 sequential beats.
7. `dual_parallel_split_6panel` — Symmetrical left/right parallel timeline cross-cutting.
8. `spotlight_center_5panel` — Central focal hero framed by four perimeter reaction beats.

`STORY_TEMPLATE_GUIDE`, `_INTERIOR_ROTATION_*`, and `recommend_template_for_beat()` were updated with specific priority checks ahead of generic keyword matches so single-splash and panorama prompts resolve deterministically.

## 3. Foley SFX Engine (`v2`) & Dynamic Visual SFX Typography

### 18-Category Physical-Modeling Synthesizer (`src/panelpress/sfx_synth.py`)
Replaced coarse synthesis with 18 distinct acoustic/physical-modeling categories with deterministic per-word SHA-256 pitch & duration variation (`SFX_SYNTH_VERSION = "v2"`, mastered to `target_rms=0.125`, `peak_ceiling=0.68`):

`explosion`, `glass_shatter`, `blade_metal`, `electric_zap`, `thunder`, `engine_roar`, `whoosh_speed`, `comic_hit`, `heavy_impact`, `water_liquid`, `fire_sizzle`, `tear_cloth`, `mech_click`, `creak_scrape`, `chime_bell`, `tech_ping`, `footstep_patter`, `breath_vocal`.

### Ambient Beds (7 → 12) & External Neural SFX Hook
Added 5 new procedural ambient beds (`cyber_rain_alley`, `space_station`, `subway_train`, `tavern_crowd`, `ocean_waves`) with priority ordering so orbital/space cues never collide with transit cues. Added `_try_synthesize_external_sfx()` supporting ElevenLabs `/sound-generation` (`extra.enable_sfx: true`) or custom HTTP `extra.sfx_endpoint`, always failing back gracefully to `sfx_synth.py` v2.

### Visual SFX Lettering (`src/panelpress/compositor/lettering.py`)
Extended `SfxItem` with `sfx_style`, `angle`, and `scale`. `draw_sfx()` now renders onto a padded RGBA patch supporting:
- `classic_burst` — Crisp stroked comic display text.
- `impact_burst` — Procedural multi-point starburst polygon behind heavy impact text.
- `kinetic_slant` — Italicized horizontal shear with directional speed-echo offset.
- `neon_glow` — Multi-pass colored halo bloom for cyber/synth scenes.
- `noir_ink` — High-contrast monochrome ink block framing.
- `whisper_float` — Airy tracked muted styling for quiet ticking/ambient SFX.

## 4. Cast Voice Assignment, DSP & Mastered Audio Drama WAV Export

- **Per-Character Voice Control:** Added `voice_id: str | None = None` and `voice_speed: float = Field(default=1.0, ge=0.7, le=1.4)` to `CastMember` and `CastMemberUpsertRequest`.
- **Probed Voice Selection:** Upgraded `select_openai_compat_voice()` and `OpenAITTSAdapter.synthesize_speech()` to match against probed `/v1/audio/voices` lists (including gender prefix matching for Kokoro voices: `af_`/`bf_` vs `am_`/`bm_`) while keeping `instructions` strictly opt-in (`extra.send_instructions`) for OpenAI-compatible local servers.
- **Distinct Auto-Casting:** `assign_distinct_project_voices()` prevents two characters from colliding on the same voice ID whenever sufficient voices exist; `auto_cast_project_voices()` returns `cast_voice_ids`.
- **Delivery Speed & DSP:** Calibrated speed multipliers (`whisper: 0.91`, `thought: 0.94`, `speech: 1.0`, `shout: 1.08`), gentle `+1.8 dB` presence shelf (~2.8 kHz) for crisp dialogue intelligibility, and `320–3200 Hz` bandpass radio/comms filter automatically triggered on `radio`/`comms`/`intercom`/`helmet`/`broadcast` cues.
- **Mastered Audio Drama WAV Export:** Added `POST /api/projects/{slug}/playback/export-mix` (`export_audio_drama_mix()`) rendering crossfaded ambient beds, moving-average sidechain ducking under speech, SFX stingers, and dialogue mastered into `exports/{slug}_audio_drama.wav`.
