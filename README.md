# PanelPress

**Mobile-first, open-source comic & manga production studio** built with FastAPI, Pydantic v2, Pillow/OpenCV Koma-Wari print compositing, and a Darkroom Monochrome + Hanko Vermilion (`#E5484D`) React SPA compiled directly into the Python package.

Run **zero-GPU offline** with the built-in Blueprint layout engine, or connect a **Tiiny AI Pocket Lab**, **Draw Things (gRPC)** workstation, or local OpenAI-compatible writer (**LM Studio / Ollama**).

---

## Key Capabilities

- **Mobile-First Canvas & Live Lettering**: Two-mode `Page Canvas | Director Chat` navigation, page thumbnail strip, `View | Letter | Mask` modes, canonical `/projects/{slug}/p/{page}/s/{slot}` URLs, Panel Lock stamp, touch-draggable balloons/captions/SFX in normalized `[0..1]` slot coordinates, **Auto-Avoid Faces** clearance placement, and 1-click **Render Take History** rollback (`Takes (N)`).
- **Autonomous AI Showrunner & Director**:
  - **Autonomy Levels 1–5** with interactive `ActionPlan` preview, per-action approve/edit, cancel mid-plan, and snapshot rollback.
  - **No-Tool Hallucination Guard** with automatic 1-shot retry and `[System Tool Receipt]` verification.
  - **Cast Bible & Turnaround Character Sheets**: Per-character hair locks, wardrobe, multi-LoRA inheritance, and automatic routing to dedicated character-design sheet models (`YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet`).
- **Dialogue-Aware VLM QA & Audit Crops**:
  - Automated 6-point Vision Critic checks hands, facial coherence, face/eye-band bounding boxes, character/species adherence, identity vs. Cast Sheet, and dialogue/caption/SFX composition alignment.
  - Interactive **512×512 native-resolution audit crop** recentering and bounded auto-reroll.
- **Koma-Wari B5 Compositor & 300 DPI Print Export**:
  - 10 dynamic polygon & Tankobon cover templates (`1280×1816` RGB), floating inset mattes, eye-band collision avoidance, 5-column continuity sheets, and 300.0 DPI multi-page Tankobon PDF export.
  - **14 Bundled OSS Comic Fonts** (all SIL OFL 1.1 or Apache-2.0) with per-project **Dialogue / SFX / Title** pickers, live `@font-face` canvas preview, and `/api/fonts` serving.
- **Multi-Engine Adapter Registry & Multi-LoRA Stacking**:
  - **Blueprint** (zero-GPU deterministic test cards enabled by default)
  - **Tiiny AI Pocket Lab** (single-device NPU Art/Chat routing with reentrant mode lock, `npu_cap_pct: 88`, circuit breaker, and VLM deferral)
  - **Draw Things (gRPC)** (native Protobuf 3 + FlatBuffers + CCV tensor client with CAS dedup, multi-LoRA stacking, and toolbar model switching)
  - **LM Studio / Ollama / OpenAI-Compatible** Writers & VLM Critics
- **Protected Node Human-Only Gate & Directive 5 Touch Inpaint**:
  - 7 fail-closed headroom checks + human-only `/api/engines/{id}/approval` boundary (blocks tool/agent callers with HTTP `403`; live revocation aborts active streams in `< 50ms`).
  - Finger-painted HTML5 alpha mask canvas with fail-fast Directive 5 assertion (`>= 100` active pixels before queueing, else HTTP `422`).
- **Real-Time SSE & In-App Activity Drawer**:
  - Per-project `/api/projects/{slug}/stream` with live sampling steps, JPEG previews, and `Last-Event-ID` replay, plus a **Logs** drawer with per-project telemetry opt-out.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TS + Vite SPA\n(Static in src/panelpress/static)"] -->|REST + SSE| API["FastAPI + Pydantic v2\n(src/panelpress/api)"]
    API --> Store["ProjectStore\n(projects/<slug>/project.json)"]
    API --> Director["Showrunner & VLM QA\n(Autonomy L1–L5 + Cast Bible)"]
    API --> Gate["ProtectedNodeGate\n(7 Headroom Checks + Human Lease)"]
    API --> Comp["Koma-Wari Compositor\n(1280x1816 B5 + 14 OSS Fonts + PDF)"]
    Gate --> Adapters["Engine Adapters"]
    Adapters --> BP["Blueprint (Zero-GPU)"]
    Adapters --> DT["Draw Things gRPC"]
    Adapters --> Tiiny["Tiiny AI Pocket Lab NPU"]
    Adapters --> Writer["LM Studio / Ollama / OpenAI"]
```

---

## Quickstart

### Option 1: Local Python (`uv`)

```bash
git clone https://github.com/markdotdigital/panelpress.git
cd panelpress

uv sync --dev
uv run panelpress --host 127.0.0.1 --port 8090
```

Open `http://127.0.0.1:8090` on desktop or mobile. **Blueprint Layout Engine** is enabled by default so you can create projects, test lettering, paint masks, composite B5 pages, and export 300 DPI PDFs immediately with zero GPU hardware.

### Option 2: Docker Compose (Zero Node.js Runtime)

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:8090/api/health
```

The production `Dockerfile` runs on `python:3.12-slim` with the React UI pre-compiled into `src/panelpress/static/` — no Node.js runtime is installed in the container.

---

## Running on Tiiny AI Pocket Lab

PanelPress supports zero-config attachment to a **Tiiny AI Pocket Lab** via standard environment variables (including [`tiinyapp.farm`](https://tiinyapp.farm) launcher env vars `TIINY_BASE`, `TIINY_KEY`, `TIINYAPP_PORT`, and `FARM_DATA_DIR`):

```bash
PANELPRESS_TIINY_ENDPOINT=http://127.0.0.1:8080 \
  TIINY_API_KEY=local \
  uv run panelpress --host 0.0.0.0 --port 8090
```

When `PANELPRESS_TIINY_ENDPOINT` or `TIINY_BASE` is set (and no custom `tiiny_ai` engine is defined in `studio.local.yaml`), PanelPress automatically registers a runtime `tiiny-pocket` engine (`role: both`, `npu_cap_pct: 88`) without writing secrets to disk.

### Tiiny Engineering Highlights
- **Single-Device Art/Chat Coordination**: Reentrant `_ART_MODE_LOCK` + automatic model-slot swapping lets one Pocket Lab act as Showrunner LLM, VLM Art Critic, Diffusion Renderer, and Cast Sheet Generator without colliding.
- **Dedicated Character Sheets**: Cast sheet generation routes to `YeiYeiArt/Z-Image-Turbo-CharacterDesignSheet` when installed, with turnaround prompts.
- **NPU Thermal & Memory Guard**: Honors `npu_cap_pct: 88`, circuit-breaker backoff on `502`/busy states, and pixel/aspect-ratio clamping.

See [`docs/tiiny-showcase.md`](docs/tiiny-showcase.md) and [`docs/tiinyapp-farm-manifest.json`](docs/tiinyapp-farm-manifest.json) for publishing to the Tiiny App Farm catalog.

---

## Engine Configuration (`studio.yaml` / `studio.local.yaml`)

- Checked-in defaults live in [`studio.yaml`](studio.yaml) (safe, OSS-clean, Blueprint enabled).
- Machine-specific endpoints, Protected Node headroom URLs, and UI **Add Engine** mutations are persisted atomically to `studio.local.yaml` (gitignored).

Example `studio.local.yaml`:

```yaml
engines:
  - id: workstation-drawthings
    name: Workstation Draw Things
    role: image
    adapter: draw_things_grpc
    endpoint: "workstation.local:7859"
    secret_env: DRAWTHINGS_SECRET
    guard_policy:
      headroom_url: "http://workstation.local:7865/status"
      min_free_gb: 6.0
      safety_margin_gb: 6.0
      require_ac: true
      require_lid_open: true
      require_human_approval: true
      max_lease_minutes: 1440

  - id: local-ollama
    name: Local Ollama Writer
    role: writer
    adapter: ollama
    endpoint: "http://127.0.0.1:11434"
```

---

## Development & Verification

```bash
# Backend lint + strict unit/E2E suite + assert-stripped suite
uv run ruff check src tests
PANELPRESS_E2E_STRICT=1 uv run pytest -v
uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py tests/test_fonts_and_ux_sprint.py tests/test_launch_prep.py

# Frontend typecheck, Vitest unit tests, and production bundle
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

See [`docs/README.md`](docs/README.md) for architecture references and [`CONTRIBUTING.md`](CONTRIBUTING.md) for contributor guidelines.

---

## License & Bundled Fonts

- **Code**: Licensed under the [MIT License](LICENSE).
- **Bundled Fonts** (`src/panelpress/fonts/` & `fonts/`, see [`fonts/NOTICE`](fonts/NOTICE)):
  - **SIL Open Font License 1.1** ([`fonts/OFL.txt`](fonts/OFL.txt)): **Bangers**, **Comic Neue**, **Comic Relief**, **Mouse Memoirs**, **Acme**, **Creepster**, **Bubblegum Sans**, **Mystery Quest**, **McLaren**, **Patrick Hand SC**, **Patrick Hand**, **Dekko**
  - **Apache License 2.0** ([`fonts/APACHE-2.0.txt`](fonts/APACHE-2.0.txt)): **Luckiest Guy**, **Walter Turncoat**
