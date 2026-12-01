# PanelPress

**Mobile-first, open-source comic & manga production studio** built with FastAPI, Pydantic v2, Pillow/OpenCV Koma-Wari print compositing, and a Darkroom Monochrome + Hanko Vermilion (`#E5484D`) React SPA compiled directly into the Python package.

---

## Highlights (Wave 1: Slices 1 & 2)

- **Mobile-First Canvas & Touch Lettering**: Two-mode `Page Canvas | Director Chat` navigation, persistent page thumbnail strip, `412x760` responsive `View | Letter | Mask` modes, tap-panel Slot Sheet, Panel Lock stamp, and touch-draggable speech balloons, captions, and SFX stored in normalized `[0..1]` slot coordinates.
- **Koma-Wari B5 Compositor & 300 DPI Print Export**: 10 dynamic polygon templates (`1280x1816` B5), eye-band-aware collision avoidance, floating inset mattes, Tankobon front/back covers, 5-column continuity sheets, `512x512` native-resolution audit crops, and 300.0 DPI PDF export.
- **Multi-Engine Adapter Registry**: Declarative `studio.yaml` + gitignored `studio.local.yaml` layering and an in-app **Add Engine** drawer supporting:
  - **Blueprint** (zero-GPU deterministic test cards out of the box)
  - **Draw Things (gRPC)** (native Protobuf 3 + FlatBuffers + CCV tensor client with CAS dedup & per-host cache invalidation)
  - **Tiiny AI** (NPU art/chat routing with circuit breaker & reentrant art-mode lock)
  - **LM Studio / Ollama / OpenAI-Compatible** Writer Brains
- **Protected Node Approval Gate & Directive 5 Touch Inpaint**:
  - 7 fail-closed headroom checks + human-only `/api/engines/{id}/approval` boundary (rejects tool/agent callers with HTTP `403`; live revocation aborts active streams in `< 50ms`).
  - Finger-painted HTML5 alpha mask canvas with fail-fast Directive 5 assertion (`>= 100` active pixels required before queueing, else HTTP `422`).
- **Real-Time SSE Telemetry**: Per-project `/api/projects/{slug}/stream` with live step signposts, preview JPEG frames, and monotonic `Last-Event-ID` replay.

## Roadmap

- **Wave 2 (Slice 3)**: Showrunner Plan-Then-Apply autonomous tool loop, Autonomy Levels 1–5, and VLM automated panel QA/reroll.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TS + Vite SPA\n(Static in src/panelpress/static)"] -->|REST + SSE| API["FastAPI + Pydantic v2\n(src/panelpress/api)"]
    API --> Store["ProjectStore\n(projects/<slug>/project.json)"]
    API --> Gate["ProtectedNodeGate\n(7 Headroom Checks + Human Lease)"]
    API --> Comp["Koma-Wari Compositor\n(1280x1816 B5 + 300 DPI PDF)"]
    Gate --> Adapters["Engine Adapters"]
    Adapters --> BP["Blueprint (Zero-GPU)"]
    Adapters --> DT["Draw Things gRPC"]
    Adapters --> Tiiny["Tiiny AI NPU"]
    Adapters --> Writer["LM Studio / Ollama / OpenAI"]
```

---

## Quickstart

### Option 1: Local Python (`uv`)

```bash
git clone https://github.com/xray-tech/panelpress.git
cd panelpress

uv sync --dev
uv run panelpress --host 127.0.0.1 --port 8090
```

Open `http://127.0.0.1:8090` on desktop or mobile. **Blueprint Layout Engine** is enabled by default so you can create projects, paint masks, composite B5 pages, and export 300 DPI PDFs immediately with zero GPU hardware.

### Option 2: Docker Compose (Zero Node.js Runtime)

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:8090/api/health
```

The production `Dockerfile` runs on `python:3.12-slim` with the React UI pre-compiled into `src/panelpress/static/` — no Node.js runtime is installed in the container.

---

## Engine Configuration (`studio.yaml` / `studio.local.yaml`)

- Checked-in defaults live in [studio.yaml](studio.yaml) (safe, OSS-clean, Blueprint enabled).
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
uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py

# Frontend typecheck, Vitest unit tests, and production bundle
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

See [docs/README.md](docs/README.md) for deep-dive technical references and [CONTRIBUTING.md](CONTRIBUTING.md) for contributor guidelines.

---

## License & Bundled Fonts

- **Code**: Licensed under the [MIT License](LICENSE).
- **Bundled Fonts** (`src/panelpress/fonts/` & `fonts/`):
  - `Bangers-Regular.ttf`, `ComicNeue-Regular.ttf`, `ComicNeue-Bold.ttf` — SIL Open Font License 1.1 ([fonts/OFL.txt](fonts/OFL.txt))
  - `LuckiestGuy-Regular.ttf` — Apache License 2.0 ([fonts/APACHE-2.0.txt](fonts/APACHE-2.0.txt), [fonts/NOTICE](fonts/NOTICE))
