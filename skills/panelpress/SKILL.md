---
name: panelpress
description: Drive PanelPress Studio officially via MCP (`panelpress mcp` or `POST /mcp`) to create projects, manage Cast Bibles & turnaround character sheets, coordinate with the built-in Director (`director_chat` / `director_turn`), render & masked-inpaint panels, visually QA every cell via `inspect_image`, run Page Critic, and export 300 DPI Tankobon PDFs, CBZs, and Webtoons.
---

# PanelPress Studio Agent Skill

Use this skill when driving a local or networked **PanelPress** server via its built-in **Model Context Protocol (MCP)** interface (`panelpress mcp` over stdio or `POST /mcp` over Streamable HTTP) or REST API (`GET /llms.txt`, `GET /openapi.json`).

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
  Point your agent at `http://<host>:8090/mcp` (and read `http://<host>:8090/llms.txt` for live tool & workflow discovery).

---

## 2. Two Official Workflows

### Mode A — Agent-to-Director (Co-Direct with the Local Showrunner)
Use when the user already has a local Writer/VLM engine configured (`LM Studio`, `Ollama`, `Apple MLX`, `OpenRouter`, or `Tiiny AI Pocket Lab`):
1. Inspect available engines and project state (`list_engines`, `list_projects`, `get_project`).
2. Brainstorm beats cleanly without mutating slots via `director_chat`.
3. Issue structured creative directives via `director_turn`.
4. Review proposed actions via `manage_plan(action="list")` and execute or cancel via `manage_plan(action="approve" | "reject" | "cancel")`.

### Mode B — Agent-as-Showrunner (Direct Studio Control + Multimodal Visual QA)
Use when you (a vision-capable frontier or local agent) act directly as writer, art director, and QA critic:
1. **Check Engines & Templates:** Call `list_engines(probe=true)` (or `probe_engine`) if any enabled backend reads `status='unknown'`, and `list_templates` to inspect exact slot IDs, roles, and floating insets.
2. **Initialize Project:** Call `create_project` (set `render_mode="bw_manga"` & `reading_direction="rtl"` for monochrome right-to-left manga, or `"color"` & `"ltr"`) or `load_sample_issue`.
3. **Lock the Cast Bible First:** Call `upsert_cast` for every recurring character with explicit `canonical_hair_lock`, `default_wardrobe`, `accessories`, and `art_style`. Call `render_cast_sheet` and inspect each sheet with `inspect_image` before rendering story panels.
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
5. **Render Panels (`render_slot`):** Pass `page_number` whenever using `'s1'` etc. For slow single-device NPU / character-locked renders (e.g. 5–6 min Qwen-Image-2.1 on Tiiny, which temporarily swaps co-resident chat models and restores them afterward), set `async_mode=true` and poll `get_job_status(job_id)` to avoid client timeouts. Use `switch_take` anytime to roll back cleanly.
6. **Composite & Audit Visually (Never Skip):**
   - Call `composite_page(slug, page_number)` and `run_page_critic(slug, page_number)`.
   - Call **`inspect_image`** on `pages/page_00N.png` (and individual panels if diagnosing small details). Look directly at every cell for character/hair/wardrobe drift, extra limbs/accessories, baked-in AI text typos, RTL reading bugs, or balloon-over-face overlaps.
   - Fix localized flaws with `inpaint_slot` (supplying a valid `>=64x64` PNG mask with `>=100` white `>127` pixels) or redraft copy/balloons with `update_page_slots`, then re-composite and re-inspect until publication quality.
7. **Publish:** Call `export_issue` for `pdf` (`1280×1816` RGB print canvas tagged at `300 DPI`), `cbz` (`ComicInfo.xml`), and/or `webtoon` (`800px` scroll strips).

---

## 3. Protected Node Human-Only Safety Boundary

- PanelPress enforces human-only UI approval for protected local GPUs and paid cloud engines (`X-Agent-Caller` calls to `/api/engines/{id}/approval` return HTTP `403`).
- If `render_slot`, `render_cast_sheet`, or `inpaint_slot` returns `status="approval_needed"`:
  1. **Stop** retrying that engine.
  2. Ask the human user to open the **PanelPress UI -> Engines** drawer and grant a timed approval lease (`60m`, `8h`, or `24h`).
  3. Resume rendering only after the user confirms.
- Never fabricate approval headers or bypass headroom checks.
