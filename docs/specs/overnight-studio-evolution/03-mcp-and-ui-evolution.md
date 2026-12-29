# Agentic MCP Expansion & Studio UI/UX Evolution (03)

## 1. MCP Server Upgrade (52 → 60 Tools + Resources + Prompts)

PanelPress's built-in Model Context Protocol server (`src/panelpress/mcp_server.py` and `src/panelpress/api/mcp.py`) was expanded while strictly preserving the Protected Node human-only security boundary (zero engine CRUD or approval tools exposed).

### 8 New Tools (60 Total)
- **Catalog & Discovery (placed above `validate_slug` guard):**
  - `list_styles()` — returns all 20 presets (also exposed via REST alias `GET /api/styles`).
  - `get_craft_recipes(style_preset?)` — returns camera, shot framing, and lighting guidance.
  - `list_engine_models(engine_id, style_preset?)` — lists installed models ranked for a style preset.
- **Direct Authoring, Rendering & Diagnostics:**
  - `apply_style_preset(slug, style_preset)` — applies palette, chrome border, fonts, and SFX defaults across a project.
  - `render_page(slug, page_number, ...)` — renders unlocked slots on a page and composites.
  - `preview_voice(slug, voice_id?, text, speed?)` — auditions voices against the active TTS backend.
  - `export_audio_drama(slug, ...)` — masters and writes `exports/{slug}_audio_drama.wav`.
  - `get_project_diagnostics(slug)` — summarizes render coverage, locks, QA warnings, voice assignments, and export readiness.

### MCP Resources & Prompts
- **Resources (`resources/list`, `resources/templates/list`, `resources/read`):**
  - `panelpress://catalog/styles`
  - `panelpress://catalog/templates`
  - `panelpress://catalog/craft`
  - `panelpress://projects`
  - Resource template: `panelpress://projects/{slug}` (returns `-32002` when missing)
- **Prompts (`prompts/list`, `prompts/get`):**
  - `create_comic_issue`
  - `visual_style_shootout`
  - `audit_and_polish_issue`
  - `produce_audio_drama`

Updated `/mcp` discovery payload (`tools_count: 60`, `resources_count: 4`, `prompts_count: 4`), `build_llms_txt()`, `README.md`, and `skills/panelpress/SKILL.md`.

## 2. Wave 7 Studio UI/UX Evolution

Implemented with **Modern Web Guidance** (`dialog`, `slider`, and `accessibility` guides): native `<dialog>` with `showModal()`, labeled `<input type="range">` controls with `aria-valuetext` and `:focus-visible` outlines, `role="img"` + `<title>` on non-decorative SVGs, and `prefers-reduced-motion`-safe animation (`motion-safe:animate-pulse`).

### New Components
- **`frontend/src/components/StylePresetGallery.tsx`**: Visual 20-card style picker with category filter tabs (`All`, `Color`, `B&W / Manga`, `Print & Retro`, `Painterly`), mini swatch bar (`header_bg_color`, `header_accent_color`, `border_color`, `paper_tint_hint`), border-style/color/RTL badges, and 1-click apply.
- **`frontend/src/components/TemplateMiniPreview.tsx`**: Lightweight proportional B5 SVG (`viewBox="0 0 1280 1816"`) layout preview rendering slot polygons/rects with highlighted amber strokes on floating insets and cover badge cues.
- **`frontend/src/components/KeyboardShortcutsModal.tsx`**: Native `<dialog>` modal opened via `?`, closed via `Esc` or backdrop light-dismiss, documenting `?`, `←`/`→`, `1`/`2`/`3`, `Space`, and `C`.

### Upgraded Existing Components (100% Existing `data-testid` Compatibility Preserved)
- **`ProjectModal.tsx`**: Synced all 20 backend presets verbatim (`gutter_color: "#F4F5F8"` invariant preserved), expanded `BORDER_STYLE_OPTIONS` to 13, and embedded `<StylePresetGallery />` in both New Project and Metadata tabs.
- **`PageStrip.tsx`**: Retained `template-switcher-select` `<select>` alongside a new filterable visual SVG template grid (`All`, `1–3`, `4–5`, `6+`, `Covers`).
- **`ComicPlayerModal.tsx`**: Added 3-channel mixer (`Voice`, `SFX`, `Ambient` — preserving `AMBIENT_BED_VOLUME = 0.1` default), clickable color-coded Beat Timeline Scrubber (`watch-timeline-scrubber`), **"Export Audio Drama (.wav)"** button (`export-audio-drama-btn`) with direct download link, and kinetic SFX pulse badge (`motion-safe:animate-pulse`).
- **`CastBibleModal.tsx`**: Added per-character `Voice ID` input with `<datalist>` suggestions for local Kokoro/Timbre voices and `Voice Speed` slider (`0.70×–1.40×`), wired to cast save and `previewVoice()`.
- **`B5Canvas.tsx`**: Added Letter Mode inline controls for `sfx_style` (6 styles), `angle` (`-45°..45°`), and `scale` (`0.5×..2.0×`) with live CSS transform/glow/outline preview.
- **`App.tsx`**: Added global keyboard shortcuts (`?`, `←`/`→`, `1`/`2`/`3`, `Space`, `C`) safely ignoring `INPUT`, `TEXTAREA`, `SELECT`, `contentEditable`, and modifier-key chords.
- **`types/api.ts` & `api/client.ts`**: Extended TypeScript types for all 24 templates, 13 borders, `SfxStyle`/transforms, `voice_id`/`voice_speed`, style SFX/paper hints, `exportAudioDrama()`, and extended `previewVoice()`.

## 3. UI Verification & Live Browser Audit Status

- **Vitest + Production Build:** `15/15` test files (`134/134` tests including 6 new tests in `StudioEvolutionWave7.test.tsx`), `tsc --noEmit` clean, Vite bundle built into `src/panelpress/static/` (`assets/index-Dp99Bgu7.js`, `assets/index-CgckKfhe.css`, aligned with `ExportAudioDramaResponse` in `ccb8bf5`).
- **Live Server Verification:** Deployed container serves `HTTP 200` for `/`, `/assets/index-Dp99Bgu7.js`, `/assets/index-CgckKfhe.css`, `/api/health` (`24` templates), `/api/styles` (`20` styles), and `/mcp` (`60` tools, `4` resources, `4` prompts).
- **Interactive Browser Subagent Note:** The automated Chrome DevTools subagent encountered a local macOS sandbox permission error reading `~/Library/Application Support/Google/Chrome/DevToolsActivePort` (`EPERM: operation not permitted`). No sandbox bypass was attempted. Recommended follow-up for Mark: verify the new modals interactively once in Chrome at desktop & mobile widths (or grant remote-debugging access if desired for future headless UI audits).
