---
name: panelpress
description: Drive PanelPress Studio officially via MCP (`panelpress mcp` or `POST /mcp`, 76 tools + Resources + Prompts) to discover 31 comic styles (with 16 Print Finishes & Auto-LoRA binding), 32 Koma-Wari templates, 10 adaptive musical scene score themes, and craft recipes, compile scripts into pages (`script_to_storyboard`), apply SDXL expression/speed sliders (`apply_slot_expression_preset`), create/update/delete projects, manage Cast Bibles & turnaround character sheets (plus zero-shot voice-clone reference clips), orchestrate the Longform Chapter Engine, coordinate with the built-in Director, run async renders/batch pages/A-B style-model shootouts & masked inpaints (with `region`/`region_box`/`dry_run` preview), audit/autofix/auto-polish/lock/crop slots (with Tiiny NPU PP-OCRv6 baked-text QA & self-healing), manage critic/lint waivers (`manage_waivers`), nudge lettering (`nudge_lettering`), swap slots (`swap_slots`), match scene tones (`match_scene_tones`), synthesize distinct-voice spatial stereo Audio Dramas (20 foley categories, 16 ambient beds, 10 adaptive musical underscores, per-character Chatterbox/Kokoro routing) & export mastered WAV mixes, synced Motion Comic MP4 videos with animated title cards & `.srt`/`.vtt` sidecars, and multi-chapter Episode Reel MP4s (`export_episode_reel`), visually QA every cell via `inspect_image` / `inspect_page_panels` / `ask_vlm_about_image`, and export 300 DPI Tankobon PDFs, CBZs, and Webtoons.
---

# PanelPress Studio Agent Skill

Use this skill when driving a local or networked **PanelPress** server via its built-in **Model Context Protocol (MCP)** interface (`panelpress mcp` over stdio or `POST /mcp` over Streamable HTTP with `Mcp-Session-Id`) or REST API (`GET /llms.txt`, `GET /openapi.json`).

---

## 1. Connecting to PanelPress

- **Option A — Stdio MCP targeting a running studio server (recommended so the human sees live updates in the browser UI):**
  ```json
  {
    "mcpServers": {
      "panelpress": {
        "command": "uv",
        "args": ["--directory", "/path/to/panelpress", "run", "panelpress", "mcp", "--url", "http://127.0.0.1:8090"]
      }
    }
  }
  ```
- **Option B — Embedded Stdio MCP (auto-loads local studio without a separate server process):**
  ```bash
  uv --directory /path/to/panelpress run panelpress mcp
  ```
- **Option C — Streamable HTTP MCP endpoint:**
  Point your agent at `http://<host>:8090/mcp` (and read `http://<host>:8090/llms.txt` for live tool & workflow discovery). HTTP `/mcp` supports `Mcp-Session-Id` session management (`initialize` -> `Mcp-Session-Id` header -> `DELETE /mcp`) and LAN/Tiiny-safe `Origin` checks.
- **Optional Bearer Auth (`PANELPRESS_API_TOKEN`):**
  Off by default for zero-config local/Tiiny use. If the server sets `PANELPRESS_API_TOKEN`, pass `Authorization: Bearer <token>` on `/mcp` and `/api/*` requests (except `/api/health`); `panelpress mcp --url ...` forwards `PANELPRESS_API_TOKEN` automatically from the environment.

---

## 2. Two Official Workflows

### Mode A — Agent-to-Director (Co-Direct with the Local Showrunner)
Use when the user already has a local Writer/VLM engine configured (`LM Studio`, `Ollama`, `Apple MLX`, `OpenRouter`, or `Tiiny AI Pocket Lab`):
1. Inspect available engines and project state (`list_engines`, `list_projects`, `get_project`).
2. Brainstorm beats cleanly without mutating slots via `director_chat`.
3. Issue structured creative directives via `director_turn` (abort an in-flight turn anytime with `cancel_director_turn(slug, turn_id?)`).
4. Review proposed actions via `manage_plan(action="list")` and execute or cancel via `manage_plan(action="approve" | "reject" | "cancel")`.

### Mode B — Agent-as-Showrunner (Direct Studio Control + Multimodal Visual QA)
Use when you (a vision-capable frontier or local agent) act directly as writer, art director, and QA critic:
1. **Check Engines & Templates:** Call `list_engines(probe=true)` (or `probe_engine`) if any enabled backend reads `status='unknown'`, and `list_templates` to inspect exact slot IDs, roles, and floating insets.
2. **Initialize or Update Project:** Call `create_project` (set `render_mode="bw_manga"` & `reading_direction="rtl"` for monochrome right-to-left manga, or `"color"` & `"ltr"`) or `load_sample_issue`. Adjust project-wide metadata, fonts, autonomy, or default engines anytime via `update_project`. Remove unwanted pages with `delete_page(slug, page_number)` or clean up finished projects with `delete_project(slug)` (blocked with `409` if a render/chapter/Showrunner job is still running).
3. **Lock the Cast Bible First:** Call `upsert_cast` (backed by atomic `PUT /api/projects/{slug}/cast/{profile_id}`) for every recurring character with explicit `canonical_hair_lock`, `default_wardrobe`, `accessories`, `art_style`, and `voice_description`. Call `render_cast_sheet` (pass `async_mode=true` on slow local/Tiiny NPU devices) and inspect each sheet with `inspect_image` before rendering story panels.
4. **Author Page Layouts, Slots & Lettering (`update_page_slots`):**
   - `panel_type`: `'character'` (default — required to apply Cast Bible reference sheets & LoRAs) or `'environment'` (disables character locks).
   - `shot_scale`: `'wide_shot' | 'medium_shot' | 'medium_close_up' | 'close_up' | 'extreme_close_up'`.
   - `chunks`: 4-element prompt list `[subject_pose, wardrobe_props, lighting_mood, medium_camera]`.
   - `character_profile_ids`: list of Cast Bible IDs to reference in that panel.
   - `balloons`: `[{"speaker": "Name", "text": "Line", "style": "speech|thought|shout|whisper", "position": "auto|top_left|top_right|bottom_left|bottom_right|top_center|bottom_center", "coords": [x0, y0, x1, y1], "tail_target": [x, y]}]` (optional normalized `0..1` coords).
   - `captions`: `[{"text": "Narration", "position": "auto|top|bottom|top_left|top_right|bottom_left|bottom_right", "coords": [x0, y0, x1, y1]}]`.
   - `sfx`: `[{"text": "CRASH!", "position": "auto|top_left|top_right|bottom_left|bottom_right", "coords": [x, y], "color": "#fd79a8", "outline_color": "#10131a"}]`.
   - Do **not** place speech balloons on `front_cover_hero` or `back_cover_dossier`.
   - Keep `scene_header` clean without redundant `PAGE N -- Scene N:` prefixes.
   - For RTL manga (`reading_direction="rtl"`), put opening beats in top-right (`s2`) ahead of top-left (`s1`).
   - Run `lint_script(slug, auto_clean=true, strict=false)` before batch rendering to catch and normalize formatting/prompt issues.
5. **Async Jobs (`render_slot`, `inpaint_slot`, `render_cast_sheet`, `render_location_sheet`, `run_page_critic`):**
   - Pass `page_number` whenever using `'s1'` etc.
   - For slow single-device NPU / character-locked operations (e.g., 5–6 min `Qwen-Image-2.1` or `CharacterDesignSheet` on Tiiny, which temporarily swaps co-resident chat models and restores them afterward), set `async_mode=true` on `render_slot`, `inpaint_slot`, `render_cast_sheet`, or `render_location_sheet`.
   - `run_page_critic` also supports `async_mode=true` (recommended whenever `use_vlm=true`, since the online VLM call is slow): it returns a `job_id` immediately, and the completed job's `result` is the critic report plus a small page pointer (MCP strips the full page to keep polls small; use `get_project` for full state).
   - Poll `get_job_status(job_id)` until `status` is `"completed"`, `"failed"`, `"approval_needed"`, or `"cancelled"`.
   - Cancel any running job immediately via `cancel_job(job_id)` (REST: `DELETE /api/jobs/{job_id}`), and use `switch_take` anytime to roll back a panel render cleanly.
6. **Composite, Granular QA & Visual Inspection (Never Skip):**
   - Run per-slot QA and fixes when needed: `run_slot_qa`, `autofix_slot`, `crop_slot` (re-center `512×512` audit crop), and `lock_slot` (approve/freeze finished cells against accidental re-renders).
   - Call `composite_page(slug, page_number)` and `run_page_critic(slug, page_number)` (pass `async_mode=true` with `use_vlm=true`, then poll `get_job_status`).
   - Call **`inspect_page_panels(slug, page_number)`** first for a one-call contact sheet of every panel's current take (labelled by `slot_id`; unrendered slots show a grey "no take" tile), then **`inspect_image`** on `pages/page_00N.png` and on individual panel `rel_path`s from the sheet's tile list when diagnosing small details. `inspect_image` returns compact JPEG by default (capped by `max_bytes`, default 400000, so MCP clients with tool-result size limits still see the image); pass `format="png"` for lossless pixel-peeping. Look directly at every cell for character/hair/wardrobe drift, extra limbs/accessories, baked-in AI text typos, RTL reading bugs, or balloon-over-face overlaps.
   - **If your client shows no image** (some MCP clients silently drop image blocks): re-call `inspect_image` / `inspect_page_panels` with `image_block="resource"` (returns an MCP embedded resource with a base64 blob and a `panelpress://projects/<slug>/...` URI; `"both"` returns image + resource and doubles the payload), or call **`ask_vlm_about_image(slug, rel_path | page_number + slot_id, question, crop_box?)`** to have the server's own vision model answer one focused question in text (`{answer, observations, confidence, issues}`). It is read-only, uses the same VLM engine resolution as `run_page_critic(use_vlm=true)`, and may incur per-call cost on paid engines, so ask one focused question per call (it is also rate-limited per project, 30 accepted calls per rolling 60 minutes by default: over the limit you get an error `{error: "vlm_ask_rate_limited", limit, window_s, retry_after_s}` / HTTP 429 - wait `retry_after_s` instead of retrying, batch your questions; operators tune it via `server.vlm_ask_hourly_limit` / `PANELPRESS_VLM_ASK_HOURLY_LIMIT`, `0` = unlimited) and use `crop_box=[x0,y0,x1,y1]` (normalized 0..1) to zoom on hands, glyphs/lettering, or door gaps. Pass `async_mode=true` and poll `get_job_status` for slow local models. It returns a clear 409 naming the config to set when no vision engine is enabled and online.
   - Fix localized flaws with `inpaint_slot` or redraft copy/balloons with `update_page_slots`, then re-composite and re-inspect until publication quality. For small fixes (garbled glyph, door gap) pass `region_box=[x0,y0,x1,y1]` (normalized 0..1 of the active render) instead of hand-building a mask: first call with **`dry_run=true`** to get the active render with the mask tinted red plus `{mask_active_pixels, mask_bbox_px, aligned_size, would_pass_directive5, region_resolved}` (nothing is rendered, queued, or approval-gated), tighten the box, then repeat without `dry_run` using `strength` ~0.35–0.55 and `async_mode=true`. Named areas are available via `region` (`face`, `hands`, `upper_half`, `lower_half`, `full_img2img`); `mask_b64` / `mask_path` take precedence over `region` / `region_box`. Explicit masks must still be `>=64x64` with `>=100` white `>127` pixels (Directive 5).
   - **Waivers for intentional findings:** if Page Critic or `lint_script` flags something on purpose (e.g. a deliberate `HSSSS-THUNK!` SFX), record it with `manage_waivers(slug, action="add", scope="critic"|"lint", code=..., match=..., reason=...)` (optional `page_number` / `slot_id` narrow the scope; `action="list"` / `"remove"` + `waiver_id` manage them). Waived findings move to `waived_issues` / `waived_count`, stop affecting `passed`/`score`/blocking counts, and a lint waiver on `non_canonical_sfx` also stops `auto_clean` from rewriting that SFX. `non_ascii_leak` cannot be waived.
   - **Lettering tweaks:** lettering coords are normalized `0..1` *within the panel* (balloon/caption rect `[x0,y0,x1,y1]`, sfx center `[x,y]`, balloon `tail_target` `[x,y]`). Supplying `coords` in `update_page_slots` pins the item (`lock_coords` is auto-set to true unless you pass it explicitly); `coords: null` returns it to automatic placement. To move or resize ONE item without resending the slot's lettering lists, use **`nudge_lettering(slug, page_number, slot_id, kind, item_id|index, dx/dy | coords | unpin, tail_target?)`** — relative `dx`/`dy` nudges of an unpinned item need a prior `composite_page` (or pass absolute `coords`). Works on locked slots.
   - **Reorder panels without re-rendering:** `swap_slots(slug, page_number, slot_a, slot_b)` swaps the content (takes, prompts, lettering) of two slots; it refuses locked slots unless `allow_locked=true`, snapshots the page first, clears the stale composite/critic report, and returns `aspect_warnings` when an image no longer matches its new slot shape (fix via `crop_slot` or a re-render). Re-run `composite_page` afterwards.
   - **Fix `cross_panel_consistency_drift` without rerolling:** when Page Critic reports one panel of the same character/scene brighter or off-color, call `match_scene_tones(slug, page_number=N)` with `dry_run=true` first (reports per-group before/after `luma_spread` / `rgb_spread` / `max_hue_diff_deg` / `diverged`, writes nothing), then again with `dry_run=false`. It grades drifting panels toward the group median (or a pinned `reference_panel`) as **new takes** (`postprocess="tone_match"`, `derived_from=<old render_id>`), skips locked slots (unless `include_locked=true`) and blueprint placeholders, and keeps the old take: undo per slot with `switch_take(old_render_id)`. **Only diverged groups are graded by default** (`only_diverged=true`, also for explicit `panels`): groups the critic would not flag get `skipped_reason="group_not_diverged"` and no takes; pass `only_diverged=false` to force. Each group reports `graded`, `resolved` (null if not graded; false = still diverged) and, when unresolved, a `hint` naming the metric still tripping (luma/rgb/hue); the response has `unresolved_groups`. A hue/lighting clash (e.g. cyan vs amber) cannot be fixed by mean/std grading: pick a `reference_panel` with the intended lighting, re-render that panel with `reference_images` / an adjusted lighting prompt, or waive via `manage_waivers` if intentional. If grading would make a group worse on luma, rgb and hue spread alike it is refused (`skipped_reason="would_worsen"`, `graded=false`). Then `composite_page` + `run_page_critic` to confirm. The compositor's gentle page-level harmonizer still runs on top; that is expected.
   - **Identity locks:** set `reference_images` on a slot (project-relative cast-sheet / location-sheet paths) via `update_page_slots`; multi-reference-capable models receive them first (before auto-resolved sheets, up to the model's cap), others ignore them. A take's `reference_images_used` records exactly what was passed.
7. **Publish:** Call `export_issue` for `pdf` (`1280×1816` RGB print canvas tagged at `300 DPI`), `cbz` (`ComicInfo.xml`), and/or `webtoon` (`800px` scroll strips).

---

## 3. Longform Chapter Engine

Use these tools to produce multi-page chapters with persistent locations, scene outlines, and continuity tracking:
1. **Location Bible:** Manage recurring environments with `list_locations`, `upsert_location` (description, lighting/ambient mood, art style), `delete_location`, and `render_location_sheet` (supports `async_mode=true` + `get_job_status` / `cancel_job`).
2. **Outline & Continuity:** Author scene beats via `get_chapter_outline` / `put_chapter_outline` (`scenes=[...]`) and track time of day, weather, active location, character states, and plot facts via `get_chapter_continuity` / `put_chapter_continuity`.
3. **Chapter Runner Lifecycle:**
   - Start autonomous multi-page production with `start_chapter(slug, routing_mode=..., greenlight_checkpoint=..., run_qa=..., run_audio=..., export_pdf=...)`.
   - Monitor progress with `get_chapter_status(slug)`.
   - Control execution with `greenlight_chapter(slug)` (when paused at greenlight checkpoint), `pause_chapter(slug)`, `resume_chapter(slug)`, or `cancel_chapter(slug)`.
4. **Sequel Branching:** Call `clone_chapter(slug, new_slug=..., carry_character_states=true, wardrobe_updates=...)` to spin up the next issue/chapter preserving cast and continuity.

---

## 4. Audio Drama Playback

Turn any scripted comic issue into an interactive voice-acted audio drama:
1. **Auto-Cast Voices:** Call `auto_cast_voices(slug, overwrite=false)` to assign expressive `voice_description` profiles to cast members lacking one.
2. **Compile Playback Script:** Call `get_playback_script(slug, voice_mode="cast", include_sfx=true, start_page=1)` to retrieve ordered dialogue, narration, SFX, and ambient mood beats.
   - Synthesize Stems: Call `synthesize_playback(slug, beat_id=... | beat_ids=[...])` to generate cached TTS dialogue, SFX stingers, and ambient beds.
   - Preview Voices & Export Mastered Mix / Motion Comic: Call `preview_voice(slug, voice_id=..., text=..., speed=...)` to audition voices on the active TTS engine, `export_audio_drama(slug, stereo=true, reverb_amount=0.18, ...)` to render a spatial stereo WAV mix (`exports/{slug}_audio_drama.wav`), and `export_motion_comic_video(slug, aspect_ratio="landscape"|"portrait"|"square", ...)` to encode an H.264/AAC Motion Comic MP4 video synced to the audio drama.

---

## 5. Discovery Tools, Resources & Prompts (76 Tools Total)

- **Catalog, Storyboard, Expression, Polish, Shootout, Episode Reel & Diagnostics Tools:**
  - `list_styles()` (REST: `GET /api/styles` or `GET /api/style-presets`) — inspect all 31 comic style presets, 24 border chromes, 16 print finishes, Auto-LoRA bindings, SFX defaults, and paper tint hints.
  - `list_audio_catalog()` (REST: `GET /api/audio/catalog`) — discover all 20 foley SFX categories, 16 ambient beds, and 10 adaptive musical score themes.
  - `script_to_storyboard(slug, scenes?, script_text?, style_preset?, dry_run?)` (REST: `POST /api/projects/{slug}/storyboard`) — compile a structured multi-scene outline or raw screenplay text into Koma-Wari pages in one call with pacing-matched template selection, 4-chunk prompts, balloons, captions, and SFX.
  - `export_episode_reel(slug, chapter_slugs?, aspect_ratio?, include_chapter_bumpers?, include_music?, ...)` (REST: `POST /api/projects/{slug}/export/episode-reel`) — stitch multiple chapters into one continuous H.264/AAC Motion Comic Episode Reel MP4 with animated chapter bumpers and unified time-shifted `.srt`/`.vtt` subtitles.
  - `apply_slot_expression_preset(slug, slot_id, smile?, surprise?, age?, fix_hands?, hyper_8step?)` — attach or adjust bipolar SDXL expression/speed slider LoRAs on a slot while preserving other custom LoRAs.
  - `get_craft_recipes(style_preset?)` — read camera, lighting, and shot-framing recipes.
  - `list_engine_models(engine_id, style_preset?)` — inspect installed models and style-matched recommendations on an engine.
  - `apply_style_preset(slug, style_preset)` — apply a preset's palette, chrome border, print finish, fonts, and SFX defaults across a project.
  - `render_page(slug, page_number, ...)` — render all unrendered/unlocked slots on a page and composite.
  - `run_slot_shootout(slug, slot_id, candidates, ...)` & `promote_shootout_winner(slug, slot_id, render_id, ...)` — compare 2–4 styles or checkpoints side-by-side on a slot with shared seed and 1-click promote the winning take/style.
  - `auto_polish_page(slug, page_number, heal_ocr_baked_text=...)` — snapshot, optionally auto-erase Tiiny OCR baked subtitles via targeted inpaint/reroll, deterministically repair Page Critic lettering/SFX/bounds/reading-order defects, re-composite, and return before/after critic scores.
  - `get_project_diagnostics(slug)` — summarize slot render coverage, lock state, QA warnings, cast voice assignments, and export readiness.
- **MCP Resources (`resources/list`, `resources/read`):**
  - `panelpress://catalog/styles`, `panelpress://catalog/templates`, `panelpress://catalog/craft`, `panelpress://catalog/audio`, `panelpress://projects`, and template `panelpress://projects/{slug}`.
- **MCP Prompts (`prompts/list`, `prompts/get`):**
  - `create_comic_issue`, `visual_style_shootout`, `audit_and_polish_issue`, `produce_audio_drama`.

---

## 6. Protected Node Human-Only Safety Boundary

- PanelPress enforces human-only UI approval for protected local GPUs and paid cloud engines (`X-Agent-Caller` / `X-Tool-Caller` calls to `/api/engines/{id}/approval`, `POST/PATCH/DELETE /api/engines`, and `POST /api/onboarding/apply` return HTTP `403`, and MCP never exposes engine CRUD or approval tools).
- If `render_slot`, `render_cast_sheet`, `render_location_sheet`, or `inpaint_slot` returns `status="approval_needed"`:
  1. **Stop** retrying that engine.
  2. Ask the human user to open the **PanelPress UI -> Engines** drawer and grant a timed approval lease (`60m`, `8h`, or `24h`).
  3. Resume rendering only after the user confirms.
- Never fabricate approval headers or bypass headroom checks.
