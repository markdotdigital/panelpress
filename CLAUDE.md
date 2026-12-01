# CLAUDE.md

## Project Overview

**PanelPress** is a mobile-first, OSS-clean comic and manga production studio built with FastAPI + Pydantic v2 (Python 3.12+) and a static-bundled React + TypeScript + Vite + Tailwind CSS frontend (`src/panelpress/static/`, zero Node.js at runtime). It supports multi-engine image generation (`Blueprint`, `Draw Things gRPC`, `Tiiny AI`), Writer Brains (`LM Studio`, `Ollama`, `OpenAI-Compatible`), Protected Node human-only approval gating, touch inpaint masking, Koma-Wari B5 (`1280x1816`) page composition, and 300 DPI Tankobon PDF export.

## Repository Layout

- `src/panelpress/` — Backend package (`app.py`, `models.py`, `config.py`, `project_store.py`, `approval_gate.py`, `render_service.py`, `sse.py`, `templates_meta.py`, `api/`, `adapters/`, `compositor/`, `fonts/`, `static/`)
- `frontend/` — React 19 + TypeScript + Vite + Tailwind CSS v4 SPA (builds directly to `src/panelpress/static/`)
- `tests/` — Unit tests, Tier 5 adversarial regression suite, and opaque-box subprocess E2E suite (`tests/e2e/`)
- `studio.yaml` — Checked-in default engine configuration (Blueprint mode enabled)
- `Dockerfile`, `docker-compose.yml` — Host-networked `:8090` container packaging

## Development & Verification Commands

```bash
# Backend deps & lint & strict tests
uv sync --dev
uv run ruff check src tests
PANELPRESS_E2E_STRICT=1 uv run pytest -v
uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py

# Frontend typecheck, unit tests, and static bundle build
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build

# Run local server
uv run panelpress --host 127.0.0.1 --port 8090
```

## Core Invariants

1. **OSS Clean-Room Hygiene**: Never commit personal hostnames, private tailnet IPs, proprietary fonts, or runtime secrets (`studio.local.yaml` is gitignored).
2. **Directive 5 Mask Validation**: Inpaint masks must be `>= 64x64`, 64px-aligned (or `auto_align=True`), and contain `>= 100` active pixels (`alpha/luma > 127`) *before* gate checks or queueing.
3. **Human-Only Protected Node Boundary**: `/api/engines/{id}/approval` must reject any tool/agent caller (`source`, `from_tool`, `X-Agent-Caller`, `X-Tool-Caller`, or `human_confirmed=False`) with HTTP `403`, and revocation must abort active streams immediately.
4. **B5 Print Fidelity**: Composited pages are `1280x1816` RGB PNGs; PDFs export at `300.0` DPI; audit crops are `512x512` native pixels.

## Technical Documentation

Reference docs are in `docs/`. Consult them when working with unfamiliar parts of the stack.

- Stack overview: [docs/README.md](docs/README.md)
- Data schema: [docs/data/schema-overview.md](docs/data/schema-overview.md)
