# PanelPress

**Turn ideas into print-ready comics, manga, and audio dramas — right from your laptop, phone, or pocket NPU.**

PanelPress is an open-source, mobile-first comic studio built with FastAPI, Koma-Wari print compositing, and a pre-built React SPA. Start **zero-GPU offline** with the built-in Blueprint engine, run **100% locally** on **Apple Silicon** or a **Tiiny AI Pocket Lab**, or connect **ComfyUI** and BYO cloud API keys.

---

## Showcase: 100% Local on Apple Silicon

*NEON CIRCUIT* (Issue #01) was drafted, cast-sheeted, rendered, lettered, Page-Critic-verified (`100/100`), and composited at `1280×1816` (`300 DPI` Tankobon PDF export) entirely on Apple Silicon ([Apple Silicon field-test dossier](docs/specs/mac-native-field-test/08-mac-native-launch-field-test.md)).

| **Cover** · B5 Tankobon + floating inset | **Page 2** · Diagonal Koma-Wari & inpaint | **Page 3** · Skybridge climax & AR visor | **Back Cover** · Archive dossier & barcode |
| :---: | :---: | :---: | :---: |
| ![NEON CIRCUIT Cover](docs/assets/neon-circuit-cover.webp) | ![NEON CIRCUIT Page 2](docs/assets/neon-circuit-page2.webp) | ![NEON CIRCUIT Page 3](docs/assets/neon-circuit-page3.webp) | ![NEON CIRCUIT Back Cover](docs/assets/neon-circuit-backcover.webp) |

![Cast Bible Turnaround Character Sheets](docs/assets/cast-bible-turnarounds.webp)

*Front, profile, and back Cast Bible turnaround character sheets used for multi-reference identity locking across spreads.*

---

## What You Can Do

- **Mobile-First Studio Canvas & Mask Inpaint:** Switch between `View | Letter | Mask` modes on desktop or mobile, paint alpha masks for targeted redraws, drag speech balloons/captions/SFX with automatic face avoidance, and roll back any panel with 1-click Take history.
- **Cast Bible & Character Consistency:** Lock character hair, wardrobe, and multi-reference turnaround sheets so characters stay recognizable from cover to climax.
- **AI Showrunner & Vision QA:** Collaborate with an autonomous director chat (Autonomy Levels 1–5 with plan preview & rollback) backed by automated Vision Critic, Page Critic, and native `512×512` audit crops.
- **4-Format Print & Audio Publishing:** Export Tankobon PDFs (`1280×1816` RGB print canvas tagged at `300 DPI`, 10 dynamic Koma-Wari templates, 14 bundled open-source comic fonts), RTL/LTR CBZ (`ComicInfo.xml`), 800px Webtoon scroll ZIPs, and interactive **Play Comic** audio dramas.
- **Unified-Memory & Multi-Engine Routing:** Automatically evicts co-resident Mac LLMs before Draw Things diffusion renders, shares one Tiiny NPU across Chat/Art/TTS, or routes to ComfyUI and cloud providers.
- **Human-Only Safety Gate:** Protected local GPUs and paid cloud engines stay locked behind fail-closed headroom checks and human-only approval leases with instant stream revocation.

## Supported Engines

| Setup | Image / Diffusion | Writer & Vision QA | Voice / TTS |
| :--- | :--- | :--- | :--- |
| **Zero-GPU Offline** *(default)* | Built-in Blueprint Layout Engine | Optional | Optional |
| **Apple Silicon (Local)** | Draw Things (gRPC), ComfyUI | LM Studio, Ollama, Apple MLX (`--extra mac`) | Kokoro-82M, Qwen3-TTS |
| **Tiiny AI Pocket Lab** | Tiiny NPU (`Z-Image-Turbo`, `Qwen-Image-2.1`, `CharacterDesignSheet`) | Tiiny NPU VLM (`Qwen4-35B`) | Tiiny NPU (`Qwen3-TTS`) |
| **PC GPU Workstation** | ComfyUI | Ollama, LM Studio, OpenAI-compatible | Kokoro-82M, Qwen3-TTS |
| **Cloud BYO-Key** | fal.ai, Gemini Image, OpenAI Image, RunPod Serverless | OpenRouter | Kokoro-82M |

---

## Quickstart

### Local Python (`uv`)

```bash
git clone https://github.com/markdotdigital/panelpress.git
cd panelpress

# Standard setup (Blueprint + Draw Things + ComfyUI + Ollama/LM Studio)
uv sync --dev
uv run panelpress --host 127.0.0.1 --port 8090

# Apple Silicon native extras (MLX LLM/VLM + Kokoro-82M / Qwen3-TTS)
uv sync --dev --extra mac
uv run python -m panelpress --host 127.0.0.1 --port 8090
```

Open `http://127.0.0.1:8090` and click **Load Sample Issue** on the welcome screen (`POST /api/projects/sample`) to explore lettering, masking, and 300 DPI exports immediately with zero GPU hardware. Projects save under `./projects/` by default (pass `--projects-dir /path/to/projects` to store them elsewhere).

> **Security note:** By default, PanelPress runs zero-config with no authentication and permissive local/LAN CORS so local desktop and Tiiny App Farm setups work out of the box. Bind `--host 127.0.0.1` for local use, or expose `--host 0.0.0.0` only behind a firewall or trusted private network. For remote or shared deployments, set optional `PANELPRESS_API_TOKEN` (requires `Authorization: Bearer <token>` on `/api/*` except `/api/health` and `/mcp`) and `PANELPRESS_ALLOWED_ORIGINS` (comma-separated browser CORS / MCP `Origin` allowlist).

### Docker Compose (Zero Node.js Runtime)

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:8090/api/health
```

---

## Drive PanelPress with Your AI Agent (MCP)

Use PanelPress from **Claude Code, Antigravity, Codex, Cursor, OpenClaw, or local agents** over its built-in **Model Context Protocol (MCP)** server (**76 tools + Resources + Prompts** with MCP `2025-03-26` annotations & `Mcp-Session-Id` lifecycle) — either co-directing the built-in Showrunner (`director_chat` / `director_turn` / `cancel_director_turn`) or driving the entire comic, Longform Chapter Engine, Audio Drama, and visual-QA loop directly (`inspect_image` returns rendered panels as compact, size-budgeted JPEG/WebP/PNG image blocks natively, and `inspect_page_panels` returns a labelled contact sheet of every panel on a page). Protected GPUs, engine CRUD, and paid cloud keys remain gated behind human-only UI approval leases (`HTTP 403` for agent callers).

- **Stdio MCP** (proxies a running studio or launches embedded; use `--directory` when launching outside the repo, and forwards `PANELPRESS_API_TOKEN` automatically if set):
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
- **Streamable HTTP MCP & Discovery:** `POST http://127.0.0.1:8090/mcp` (with LAN/Tiiny-safe `Origin` protection and `DELETE /mcp` session close) and `GET http://127.0.0.1:8090/llms.txt`
- **Image-blind clients & the VLM cost guard:** If your MCP client drops image blocks, pass `image_block="resource"` to `inspect_image` / `inspect_page_panels`, or call `ask_vlm_about_image` (`POST /api/projects/{slug}/vlm/ask`) to have the server's own vision model answer one focused question in text. It is read-only but can cost money on paid engines, so each project is limited to **30 accepted calls per rolling 60 minutes** by default (invalid requests and "no vision engine" errors don't count). Over the limit the API returns HTTP `429` with `{error: "vlm_ask_rate_limited", limit, window_s, retry_after_s}` and a `Retry-After` header. Tune it with `server.vlm_ask_hourly_limit` in `studio.local.yaml` or the `PANELPRESS_VLM_ASK_HOURLY_LIMIT` env var (`0` = unlimited). The counter is in-memory and resets on restart.
- **Async parity across slow NPU/GPU ops:** Call `probe_engine` (or `list_engines(probe=true)`) if an enabled engine reads `status: "unknown"`, and pass `async_mode: true` to `render_slot`, `inpaint_slot`, `render_cast_sheet`, `render_location_sheet`, or `run_page_critic` (recommended with `use_vlm=true`) — then poll `get_job_status` (`GET /api/jobs/{job_id}`) or abort anytime with `cancel_job` (`DELETE /api/jobs/{job_id}`).
- **Full Studio, Chapter & Audio Drama parity:** Manage projects (`update_project`, `delete_page`, `delete_project`), orchestrate multi-page chapters (`list_locations` / `upsert_location` / `render_location_sheet`, `put_chapter_outline`, `put_chapter_continuity`, `start_chapter` / `get_chapter_status` / `greenlight_chapter` / `pause_chapter` / `resume_chapter` / `cancel_chapter`, `clone_chapter`), run granular QA (`lint_script`, `run_slot_qa`, `autofix_slot`, `lock_slot`, `crop_slot`), fix lettering surgically (`nudge_lettering`) and reorder panels without re-rendering (`swap_slots`), and synthesize Audio Dramas (`auto_cast_voices`, `get_playback_script`, `synthesize_playback`).
- **Official Agent Skill:** Install or copy [`skills/panelpress/SKILL.md`](skills/panelpress/SKILL.md) so your agent follows the full Cast Sheet -> Render -> `inspect_image` QA -> `300 DPI` export workflow automatically.

---

## Running on Tiiny AI Pocket Lab

PanelPress auto-registers a single-device `tiiny-pocket` engine (`role: both`) when launched with standard environment variables (`tiinyapp.farm` automatically injects `TIINY_BASE` and `TIINY_KEY`; for manual local installs, point `PANELPRESS_TIINY_ENDPOINT` or `TIINY_BASE` at your device's OpenAI-compatible API / broker URL):

```bash
PANELPRESS_TIINY_ENDPOINT=http://127.0.0.1:18800 \
  TIINY_API_KEY=local \
  uv run panelpress --host 127.0.0.1 --port 8090
```

> **Single-device NPU sharing & timing:** Character-locked panels (`panel_type: "character"`) and Cast Sheets temporarily unload co-resident Tiiny chat/turbo models to load `Qwen-Image-2.1` / `CharacterDesignSheet` (~5–6 min per character-locked panel), then automatically restore the chat LLM afterward. Use `--host 0.0.0.0` only if accessing from a phone on a trusted private network.

### Showcase: 100% Local on Tiiny AI Pocket Lab

*SHADOW STATION* (Chapter 1 — *The Midnight Platform*, 6 pages / 22 panels) was scripted, cast-sheeted, multi-reference identity-locked, VLM Page-Critic-verified, and composited in right-to-left `bw_manga` print mode at `300 DPI` entirely on a single Tiiny AI Pocket Lab NPU.

| **Cover** · B&W Tankobon + courier inset | **Scene 3** · Cast-sheet identity lock | **Scene 4** · Shattering clock & insets | **Back Cover** · Monochrome case dossier |
| :---: | :---: | :---: | :---: |
| ![SHADOW STATION Cover](docs/assets/shadow-station-cover.webp) | ![SHADOW STATION Page 4](docs/assets/shadow-station-page4.webp) | ![SHADOW STATION Page 5](docs/assets/shadow-station-page5.webp) | ![SHADOW STATION Back Cover](docs/assets/shadow-station-backcover.webp) |

See [`docs/tiiny-showcase.md`](docs/tiiny-showcase.md) and [`docs/tiinyapp-farm-manifest.json`](docs/tiinyapp-farm-manifest.json) for Tiiny App Farm packaging details.

---

## Reference & Development

<details>
<summary><strong>Architecture & Engine Configuration (<code>studio.local.yaml</code>)</strong></summary>

```mermaid
flowchart LR
    UI["React + TS + Vite SPA\n(Static in src/panelpress/static)"] -->|REST + SSE| API["FastAPI + Pydantic v2\n(src/panelpress/api)"]
    API --> Store["ProjectStore\n(projects/<slug>/project.json)"]
    API --> Director["Showrunner & VLM QA\n(Autonomy L1–L5 + Cast Bible)"]
    API --> Gate["ProtectedNodeGate + MacMemory\n(Headroom, Human Lease, Art/Brain Eviction)"]
    API --> Comp["Koma-Wari Compositor & Exporter\n(300 DPI PDF, CBZ, Webtoon ZIP, 14 Fonts)"]
    Gate --> Adapters["Blueprint · Draw Things · ComfyUI · Tiiny NPU · LM Studio/Ollama/MLX · Cloud · TTS"]
```

- Checked-in defaults live in [`studio.yaml`](studio.yaml); machine-specific endpoints and UI **Add Engine** changes save atomically to `studio.local.yaml` (gitignored), or to an isolated directory via `--local-config /path/to/studio.local.yaml`.
- For Apple Silicon Draw Things, enable **Settings → Advanced → API Server → Server Online** (`7859`).

```yaml
engines:
  - id: workstation-drawthings
    name: Workstation Draw Things
    role: image
    adapter: draw_things_grpc
    endpoint: "workstation.local:7859"
    guard_policy:
      min_free_gb: 6.0
      require_human_approval: true
      max_lease_minutes: 1440

  - id: local-lmstudio
    name: Local LM Studio Showrunner
    role: both
    adapter: lm_studio
    endpoint: "http://127.0.0.1:1234"
```

</details>

<details>
<summary><strong>Development, Verification & Field-Test Dossiers</strong></summary>

```bash
# Backend lint + strict unit/E2E suite + assert-stripped suite
uv run ruff check src tests
PANELPRESS_E2E_STRICT=1 uv run pytest -v
uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py tests/test_mac_memory_orchestration.py tests/test_mlx_and_tts_native.py tests/test_cloud_image_adapters.py tests/test_comfyui_adapter.py tests/test_mcp_server.py

# Frontend typecheck, Vitest unit tests, and production bundle
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

- Architecture & data schemas: [`docs/README.md`](docs/README.md)
- Apple Silicon live field-test benchmarks: [`docs/specs/mac-native-field-test/08-mac-native-launch-field-test.md`](docs/specs/mac-native-field-test/08-mac-native-launch-field-test.md)
- Wave 2 cloud adapter field-test results: [`docs/specs/cloud-field-test/09-wave2-live-cloud-field-test.md`](docs/specs/cloud-field-test/09-wave2-live-cloud-field-test.md)
- Contributor guidelines: [`CONTRIBUTING.md`](CONTRIBUTING.md)

</details>

---

## License & Bundled Fonts

- **Code:** [MIT License](LICENSE)
- **Bundled Fonts** (`src/panelpress/fonts/` & `fonts/`, see [`fonts/NOTICE`](fonts/NOTICE)):
  - **SIL Open Font License 1.1** ([`fonts/OFL.txt`](fonts/OFL.txt)): **Bangers**, **Comic Neue**, **Comic Relief**, **Mouse Memoirs**, **Acme**, **Creepster**, **Bubblegum Sans**, **Mystery Quest**, **McLaren**, **Patrick Hand SC**, **Patrick Hand**, **Dekko**
  - **Apache License 2.0** ([`fonts/APACHE-2.0.txt`](fonts/APACHE-2.0.txt)): **Luckiest Guy**, **Walter Turncoat**
