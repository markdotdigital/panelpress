# PanelPress Overnight Studio Evolution & Multi-Genre Anthology — Overview (00)

## Executive Summary

Across a 15+ hour overnight and anthology production run on branch `feat/overnight-studio-evolution` (29 commits branched from `main` at `3f8f302`, frozen at `86d9e96`), PanelPress evolved across all seven creative and engineering pillars and proved end-to-end comic book production through a **4-Issue Multi-Genre Comic Anthology (28 total pages, 20 unique interior Koma-Wari templates, 4 distinct flagship models, 3-engine voice casts, 5 binary deliverables per issue, and a stitched 6m 39s Episode Reel)**.

| Pillar | Before (`3f8f302`) | After (`86d9e96`) | Key Commits |
| :--- | :--- | :--- | :--- |
| **Models & Compute** | No `cosmos2.5_2b` (Anima) spec; no executable open-model Diffusers worker | 17 local Draw Things assets downloaded & verified; executable `panelpress diffusers-worker` proven live on CUDA (`SANA 1.5 1.6B` `~3s`/panel, `Lumina-Image-2.0`, `Animagine XL 4.0` NF4 + `1.12s` live GPU inpaint, `Playground v2.5`, `PixArt-Sigma 1024`), `--quantize nf4|int8`, sharded `hub/blobs` eviction | `cee7937`, `38e5ff7`, `44fe631`, `15b4543`, `f5d5063`, `9913bf4`, `ab01376`, `71aa603` |
| **Styles, Borders & Print Finishes** | 13 styles, 7 borders, 0 print finishes | **31** style presets, **24** border chromes, **16** physical print finishes (`apply_style_print_finish()`), Auto-Style-LoRA binding, negated-photoreal & `max_refs=0` DNA fixes | `4ea61f7`, `38e5ff7`, `b1f0250`, `9bdc938`, `44fe631`, `15b4543`, `55a0773` |
| **Koma-Wari Layouts & Typography** | 16 templates (39 aliases), flat SFX | **32** Koma-Wari templates (**73** aliases), **Connected Double Balloons** (`linked_to`), **Curved/Arced SFX** (`curve`), 6 visual SFX styles, saliency-aware auto-placement, stage-cue auto-styling | `4ea61f7`, `4be8e3c`, `9bdc938`, `1c3c54b`, `44fe631`, `15b4543`, `55a0773`, `f5d5063`, `9913bf4` |
| **Sound Effects & Adaptive Music** | Basic SFX synth, 7 ambient beds, no score | **20**-category physical-modeling foley (`sfx_synth.py` v3, synced with `sfx_lexicon.py`), **16** ambient beds, **10**-theme seamless stereo musical score (`score_synth.py` v1, ~229× faster than MusicGen-small, sidechain-ducked, smooth outgoing crossfade tails) | `4be8e3c`, `15b4543`, `fbdf80b`, `55a0773`, `6754fd9` |
| **Voices, Audio Drama & Video** | Shared voices, mono playback, no video export | Mixed-engine expressive voices (`chatterbox` + `kokoro` + live NPU `Qwen3-TTS-12Hz-1.7B-Base` zero-shot cloning from uploaded WAV/MP3/M4A), **2ch Spatial Stereo Audio Drama** with room acoustics & live `StereoPannerNode`, **Async Motion Comic MP4** (subpixel `AFFINE` Ken Burns, animated title card, `.srt`/`.vtt`), **Multi-Chapter Episode Reel Stitcher** | `c21bcb0`, `38e5ff7`, `9bdc938`, `1c3c54b`, `44fe631`, `fa95031`, `15b4543`, `fbdf80b`, `55a0773`, `6754fd9` |
| **QA, Critic & Agentic / MCP** | 52 MCP tools, no Resources/Prompts, no OCR QA or auto-polish | **70** MCP tools (zero engine CRUD/approval tools), **5** Resources, **4** Prompts; NPU `PP-OCRv6` (`use_layout=False`) baked-text QA + async OCR self-healing; cover-aware VLM Page Critic; `auto_polish_page` / `auto_polish_issue`; `export_all_issue_formats`; `script_to_storyboard`; `run_slot_shootout` | `5fb64bb`, `38e5ff7`, `9bdc938`, `1c3c54b`, `44fe631`, `15b4543`, `55a0773`, `ab01376`, `b055ce9`, `86d9e96` |
| **Studio UI/UX** | Select-only menus, basic Watch HUD, single-page view | 31-card `StylePresetGallery`, 32-layout SVG `TemplateMiniPreview`, `StyleShootoutModal`, `StoryboardWizardModal`, 3-tab **Studio Cockpit** (`Diagnostics` / `Live Stream` / `Activity Log`), 1-click Open Diffusers preset, 25-step Letter Mode Undo/Redo + Live Print-Finish Preview, **2-Page Spread Reader** (LTR/RTL + mobile single-page flipbook), 4-channel Watch Mixer & Episode Reel player | `1dfe12c`, `38e5ff7`, `9bdc938`, `44fe631`, `15b4543`, `55a0773`, `f5d5063`, `ab01376`, `b055ce9`, `86d9e96` |

## Compute & Budget Ledger

- **Local Apple Silicon Workstation (36 GB RAM, 24h human approval lease):** Downloaded and verified 17 Draw Things models/LoRAs across Waves 1–11 (then froze local downloads); maintained **`28 GiB` free** disk space (well above the `15 GiB` safety floor) after `uv cache prune`; locally produced Anthology Issue #04 (7 pages, `\$0.00` cloud spend) plus multi-issue visual healing passes.
- **Ephemeral Cloud GPU Labs & Anthology (`runpod-e2ee`, 1x NVIDIA A40, 48 GB VRAM, `/dev/shm` only, zero public ports, zero persistent storage):** Executed 6 cloud benchmark labs + 3 full 7-page anthology issues (`SANA 1.5 1.6B`, `Animagine XL 4.0`, `Lumina-Image-2.0`). Every pod terminated cleanly (`Active Pods: 0`, burn rate `\$0.000/hr`). **Total cloud spend across the entire 15+ hour run + 4-issue anthology: `\$1.22`** (balance `\$8.75 → \$7.53`, well under the `\$3.50` cap).
- **Local Edge NPU & TTS Stack:** Hosted `Qwen4-35B` VLM critic, `PaddlePaddle/PP-OCRv6-Medium` baked-text QA, and `Qwen/Qwen3-TTS-12Hz-1.7B-Base` zero-shot voice cloning alongside 24-voice local Kokoro + Chatterbox TTS backends. Node-free Docker studio container rebuilt cleanly with the active 24h human lease preserved throughout.

## Document Index

- `00-overview.md` — Executive summary, compute ledger, and complete 29-commit map.
- `01-models-and-style-shootout.md` — All 17 local Draw Things assets, Anima `cosmos2.5_2b` & Playground v2.5 EDM fixes, local 9-style shootout, RunPod A40 Labs #1–#6 (`Animagine XL 4.0`, `NoobAI XL 1.1`, `AudioLDM2`, `Playground v2.5`, `PixArt-Sigma 1024`, `Lumina-Image-2.0`, `MusicGen-small`, `SANA 1.5 1.6B`, live NF4 CUDA quantization & `from_pipe` GPU inpaint).
- `02-styles-templates-sfx-voices.md` — 31 styles, 24 border chromes, 16 physical print finishes, 32 Koma-Wari templates (73 aliases), connected double balloons & curved SFX, 20-category foley synth, 16 ambient beds, 10-theme adaptive musical score, and 3-engine spatial stereo voice pipeline.
- `03-mcp-and-ui-evolution.md` — 70-tool MCP server (5 Resources, 4 Prompts), Studio Cockpit Diagnostics/SSE, A/B Shootout Lab, Storyboard Wizard, Letter Mode Undo/Redo, Live Print-Finish Preview, 2-Page Spread Reader (LTR/RTL + mobile flipbook), and headless Chrome CDP verification.
- `04-verification-and-showcases.md` — Early Showcases #01–#15, Waves 1–15 bug-catch highlights, and full `AGENTS.md` §5 merge gate receipts (`946/946` strict E2E, `123/123` `python -O`, `166/166` Vitest).
- `05-multi-genre-comic-anthology.md` — Complete 4-Issue Multi-Genre Comic Anthology (28 pages, 20 unique interior templates, 4 flagship models, 5 binary exports per issue + 6m 39s Episode Reel, full audible & visual QA scorecard, and model comparison findings).

## Complete Commit History (`feat/overnight-studio-evolution`, 29 Commits)

- `4ea61f7` — `feat(styles,templates): add 7 comic styles, 6 border chromes, craft recipes, and 8 Koma-Wari templates (20 styles / 24 layouts)`
- `4be8e3c` — `feat(sfx): 18-category physical-modeling foley synth, 12 ambient beds, neural SFX hook & dynamic visual SFX typography`
- `c21bcb0` — `feat(voices): distinct cast voice assignment, Timbre/Chatterbox speed wiring, radio/presence DSP & Audio Drama WAV export`
- `5fb64bb` — `feat(mcp): expand to 60 tools plus MCP Resources, Prompts, and /api/styles alias`
- `cee7937` — `feat(models): register Anima & style LoRAs, add 7-style genre weights and ?style_preset= recommendations`
- `1dfe12c` — `feat(ui): style gallery, SVG template previews, audio drama mixer/export, voice & SFX controls, keyboard shortcuts`
- `a32901e` — `fix(tests,hygiene): update stale template/style count assertions and scrub engine ID examples`
- `ccb8bf5` — `fix(ui): align ExportAudioDramaResponse fields (audio_path/audio_url/spoken_count/sfx_count)`
- `52028f9` — `docs(skill): use exact panelpress://catalog/* MCP resource URIs`
- `aabb1c9` — `docs(dossier): add unabridged overnight studio evolution specs (00..04)`
- `38e5ff7` — `feat(wave8): print-finish compositor, Auto-LoRA style-lock, spatial stereo audio drama & self-healing auto-polish`
- `b1f0250` — `fix(wave8): resolve negated-photoreal trap, max_refs=0 DNA loss, VLM auto-polish preservation, print-finish pipeline & spatial stereo DSP`
- `9bdc938` — `feat(wave9): Motion Comic MP4 export, Tiiny PP-OCRv6 baked-text QA, SDXL gender/subtitle fixes, Qwen 2.1 LoRA compat, 25 styles & 26 templates`
- `1c3c54b` — `fix(wave9): disable Tiiny OCR doc-layout skip, fix tall-panel MP4 clipping & cache ownership, strip balloon/subtitle stage cues, fix CastMember gender fields & speed cache key`
- `44fe631` — `feat(wave10): A/B shootout lab, Chatterbox expressive voices, OCR self-heal, async MP4 title card, 27 styles & 28 templates`
- `f338d3a` — `fix(cast): persist voice_id, voice_speed, voice_engine_id, voice_exaggeration, voice_cfg_weight in PUT cast & MCP upsert_cast`
- `7cf3432` — `fix(lettering): strip square-bracket stage cues like [whispering]/[shouting] alongside parentheticals`
- `fa95031` — `fix(wave10): harden A/B shootout rollback/cancel/approval, Watch Mode Chatterbox routing, async OCR auto-polish, shatter gutter, modal polling & clean-room hygiene`
- `15b4543` — `feat(wave11): Playground v2.5 EDM, 29 styles, 30 templates, 20 foley, 16 ambient beds, voice-ref upload, .srt/.vtt sidecars, expression sliders, async Auto-Polish UI & 66 MCP tools`
- `fbdf80b` — `fix(wave11): wire UI auto-polish heal_ocr_baked_text, Tiiny Qwen3-TTS Base voice cloning + WAV transcode, SFX v3 lexicon sync, woodcut OCR calibration, subtitle/storyboard hardening`
- `55a0773` — `feat(wave12): adaptive music score, 31 styles, 32 templates, storyboard wizard, episode reel stitcher & Lumina 2.0 lab`
- `96fafd0` — `fix(storyboard): normalize list SFX, prompt/style aliases, and explicit balloons in _build_slot_for_beat`
- `6754fd9` — `fix(wave12): isolate episode reel staging & probe durations, smooth music crossfades & synthwave loop seam, harden storyboard parser, fix gilded skin-clone exemption & Watch Mode UX`
- `f5d5063` — `feat(wave13): open-model diffusers HTTP worker, connected double balloons, curved SFX, letter undo/redo, live print-finish preview & centered radial_impact_5panel`
- `9913bf4` — `fix(wave13): harden diffusers worker (Directive 5, n, model safety, cache eviction, aspect-fit mask), fix balloon bridge & curved SFX bounds, fix Letter Mode undo/redo & debounced print-finish preview`
- `ab01376` — `feat(wave14): Studio Diagnostics/SSE Cockpit, SANA 1.5 & from_pipe/shared-blob Diffusers worker, 1-click Open Diffusers preset, Enhanced Episode Reel UI & RunPod Lab #5`
- `71aa603` — `fix(wave14): harden diffusers worker NF4 CUDA / noexec /dev/shm / sharded blob eviction, fix diagnostics sfx_cue_count / slot order / OCR ready gate, fix stale Cockpit diagnostics, Engines preset reset & Episode Reel auto-hydration`
- `b055ce9` — `Wave 15: Multi-page comic issue hardening, 2-Page Spread Reader, Issue Auto-Polish & Export-All`
- `86d9e96` — `fix(wave15): fix buried spread scrubber & mobile single-page flipbook, zoom overflow, spreadOverridePage & RTL reset, Cockpit async polling & stale-slug guard, B5Canvas/Render-Page/chapter hidden cover inset parity, and VLM empty-JSON/drift critic guards`
