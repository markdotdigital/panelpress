# PanelPress Overnight Studio Evolution — Overview (00)

## Executive Summary

During the overnight evolution sprint on branch `feat/overnight-studio-evolution` (branched from `main` at `3f8f302`), PanelPress was upgraded end-to-end across all seven creative and engineering pillars: **new models**, **new styles**, **new templates**, **better sound effects**, **better voices**, **better agentic support**, and **better UI/UX**.

| Pillar | Before (`3f8f302`) | After (`feat/overnight-studio-evolution`) | Key Commit |
| :--- | :--- | :--- | :--- |
| **Models & Adapters** | No `cosmos2.5_2b` (Anima) spec; 5 style LoRAs absent from Zoo metadata | 7 new local assets downloaded & verified, full Anima (`cosmos2.5_2b`) gRPC + knob guards, Animagine XL 4.0 & NoobAI XL 1.1 benchmarked, `?style_preset=` ranking | `cee7937` |
| **Visual Styles & Chrome** | 13 style presets, 7 border chrome styles | **20** style presets, **13** border chrome styles, SFX/paper-tint hints, expanded craft recipes | `4ea61f7` |
| **Koma-Wari Templates** | 16 templates, 39 aliases | **24** templates, **51** aliases, updated story guide & beat recommendations | `4ea61f7` |
| **Sound Effects (SFX)** | Basic synth, 7 ambient beds, flat SFX text | 18-category physical-modeling foley synth (`v2`, peak `<= 0.68`, ~`5.2 ms`/cue), **12** ambient beds, optional external neural SFX hook, dynamic visual SFX (`angle`, `sfx_style`, `scale`) | `4be8e3c` |
| **Voices & Audio Drama** | Shared/fallback voice assignment, no WAV mix export | Distinct cast `voice_id` & `voice_speed`, `/v1/audio/voices` probing, delivery speed multipliers, +1.8 dB presence shelf, 320–3200 Hz radio/comms DSP, sidechain-ducked WAV export | `c21bcb0` |
| **Agentic / MCP** | 52 tools, no Resources or Prompts | **60** tools (zero engine CRUD/approval tools), 4 static Resources + project template, 4 Prompts, `/api/styles` alias, updated `SKILL.md` | `5fb64bb` |
| **Studio UI/UX** | Select-only style & template menus, basic Watch HUD | 20-card `StylePresetGallery`, 24-layout SVG `TemplateMiniPreview` grid, native `<dialog>` `KeyboardShortcutsModal`, 3-channel Watch mixer + timeline scrubber + WAV export, Cast `Voice ID`/speed, live SFX transforms, global shortcuts | `1dfe12c` |

## Compute & Budget Ledger

- **Local Workstation (Apple Silicon, 36 GB RAM, 24h human lease):** Downloaded and verified 7 new Draw Things model/LoRA assets; ran 2 full 9-style shootouts plus Anima `v2` verification while maintaining `29 GiB` free disk space (well above the `15 GiB` safety floor).
- **Ephemeral Cloud GPU Lab (`runpod-e2ee`, 1x NVIDIA A40, 48 GB VRAM, zero public ports, zero persistent volume, `/dev/shm` only):** Provisioned for a focused ~2-minute burst evaluating `Animagine XL 4.0 Opt`, `NoobAI XL 1.1`, and `cvssp/audioldm2` neural SFX. Immediately terminated and verified `Active Pods: 0`. Total cloud spend: **\$0.07** (balance `\$8.75 -> \$8.68`, burn rate `\$0.000/hr`, well below the `\$3.50` cap).
- **Edge TTS & Studio Server:** Local OpenAI-compatible TTS backend online with 24 selectable voices (`kokoro` and `chatterbox`). Studio container rebuilt cleanly (Node-free Dockerfile) and restarted with the active 24h human approval lease preserved untouched.

## Document Index

- `00-overview.md` — Executive summary, compute ledger, and milestone map.
- `01-models-and-style-shootout.md` — Model downloads, Anima `cosmos2.5_2b` gRPC fix, local 9-style shootout, RunPod A40 image shootout, and AudioLDM2 vs procedural foley benchmark.
- `02-styles-templates-sfx-voices.md` — 20 style presets, 13 border chromes, 24 Koma-Wari templates, 18-category foley synth, 12 ambient beds, distinct cast voices, DSP, and Audio Drama WAV export.
- `03-mcp-and-ui-evolution.md` — 60-tool MCP server, Resources, Prompts, Wave 7 UI/UX architecture, Modern Web Guidance compliance, and audit notes.
- `04-verification-and-showcases.md` — Three live showcase issues (styles, templates, Audio Drama WAVs, 300 DPI PDFs, critic scores) and full `AGENTS.md` §5 verification receipts.

## Commit History

- `4ea61f7` — `feat(styles,templates): add 7 comic styles, 6 border chromes, craft recipes, and 8 Koma-Wari templates (20 styles / 24 layouts)`
- `4be8e3c` — `feat(sfx): 18-category physical-modeling foley synth, 12 ambient beds, neural SFX hook & dynamic visual SFX typography`
- `c21bcb0` — `feat(voices): distinct cast voice assignment, Timbre/Chatterbox speed wiring, radio/presence DSP & Audio Drama WAV export`
- `5fb64bb` — `feat(mcp): expand to 60 tools plus MCP Resources, Prompts, and /api/styles alias`
- `cee7937` — `feat(models): register Anima & style LoRAs, add 7-style genre weights and ?style_preset= recommendations`
- `1dfe12c` — `feat(ui): style gallery, SVG template previews, audio drama mixer/export, voice & SFX controls, keyboard shortcuts`
- `a32901e` — `fix(tests,hygiene): update stale template/style count assertions and scrub engine ID examples`
- `ccb8bf5` — `fix(ui): align ExportAudioDramaResponse fields (audio_path/audio_url/spoken_count/sfx_count)`
- `52028f9` — `docs(skill): use exact panelpress://catalog/* MCP resource URIs`
