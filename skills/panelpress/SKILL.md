---
name: panelpress
description: Drive PanelPress Studio officially via MCP (`panelpress mcp` or `POST /mcp`) to create projects, manage Cast Bibles & turnaround character sheets, coordinate with the built-in Director (`director_chat` / `director_turn`), render & masked-inpaint panels, visually QA every cell via `inspect_image`, run Page Critic, and export 300 DPI B5 Tankobon PDFs, CBZs, and Webtoons.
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
        "args": ["run", "panelpress", "mcp", "--url", "http://127.0.0.1:8090"]
      }
    }
  }
  ```
- **Option B — Embedded Stdio MCP (auto-loads local studio without a separate server process):**
  ```bash
  uv run panelpress mcp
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
1. **Initialize Project:** Call `create_project` (set `render_mode="bw_manga"` & `reading_direction="rtl"` for monochrome right-to-left manga, or `"color"` & `"ltr"` for B5 Tankobon issues) or `load_sample_issue`.
2. **Lock the Cast Bible First:** Call `upsert_cast` for every recurring character with explicit `canonical_hair_lock`, `default_wardrobe`, `accessories`, and `art_style`. Call `render_cast_sheet` and inspect each sheet with `inspect_image` before rendering story panels.
3. **Author Page Layouts & 4-Chunk Prompts:** Call `update_page_slots` to set `scene_header`, `cover_meta` (for `front_cover_hero` / `back_cover_dossier`), and per-slot `chunks` (`[Subject/Pose, Wardrobe/Props, Expression/Lighting, Medium/Camera]`), `character_profile_ids`, `balloons`, `captions`, and `sfx`.
   - Do **not** place speech balloons on `front_cover_hero` or `back_cover_dossier`.
   - Keep `scene_header` clean without redundant `PAGE N -- Scene N:` prefixes.
   - For RTL manga (`reading_direction="rtl"`), put opening beats in top-right (`s2`) ahead of top-left (`s1`).
4. **Render Panels:** Call `render_slot` per slot (passing `page_number`). Use `switch_take` anytime to roll back cleanly.
5. **Composite & Audit Visually (Never Skip):**
   - Call `composite_page(slug, page_number)` and `run_page_critic(slug, page_number)`.
   - Call **`inspect_image`** on `pages/page_00N.png` (and individual panels if diagnosing small details). Look directly at every cell for character/hair/wardrobe drift, extra limbs/accessories, baked-in AI text typos, RTL reading bugs, or balloon-over-face overlaps.
   - Fix localized flaws with `inpaint_slot` (supplying a valid `>=64x64` PNG mask with `>=100` white `>127` pixels) or redraft copy/balloons with `update_page_slots`, then re-composite and re-inspect until publication quality.
6. **Publish:** Call `export_issue` for `pdf` (`300 DPI` B5 Tankobon), `cbz` (`ComicInfo.xml`), and/or `webtoon` (`800px` scroll strips).

---

## 3. Protected Node Human-Only Safety Boundary

- PanelPress enforces human-only UI approval for protected local GPUs and paid cloud engines (`X-Agent-Caller` calls to `/api/engines/{id}/approval` return HTTP `403`).
- If `render_slot`, `render_cast_sheet`, or `inpaint_slot` returns `status="approval_needed"`:
  1. **Stop** retrying that engine.
  2. Ask the human user to open the **PanelPress UI -> Engines** drawer and grant a timed approval lease (`60m`, `8h`, or `24h`).
  3. Resume rendering only after the user confirms.
- Never fabricate approval headers or bypass headroom checks.
