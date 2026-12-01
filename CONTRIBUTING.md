# Contributing to PanelPress

Thank you for contributing! PanelPress maintains strict clean-room OSS hygiene and multi-tier automated verification.

## Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** and `npm` (only needed when editing `frontend/`; runtime Docker images contain zero Node.js)

## Local Setup

```bash
uv sync --dev
npm --prefix frontend ci
```

## Verification Checklist

Run all checks locally before opening a pull request:

```bash
# 1. Python lint
uv run ruff check src tests

# 2. Full strict suite (unit + Tier 5 + opaque-box E2E, 0 skips allowed)
PANELPRESS_E2E_STRICT=1 uv run pytest -v

# 3. Assert-stripped verification (ensures runtime guards don't rely on assert)
uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py

# 4. Frontend typecheck, unit tests, and static bundle rebuild
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

## Pull Request Standards

1. **Rebuild Static Assets**: Whenever files under `frontend/src/` change, commit the rebuilt `src/panelpress/static/` bundle so Python wheel and Docker builds stay in sync.
2. **Keep Local Configs Local**: Never commit personal hostnames, private tailnet IPs, or `studio.local.yaml`. `tests/test_core_store.py::test_clean_room_hygiene_and_fonts` automatically enforces clean-room hygiene across source, frontend, docs, and workflows.
3. **Permissive Fonts Only**: Only SIL OFL 1.1 or Apache-2.0 fonts with accompanying license files belong in `fonts/` and `src/panelpress/fonts/`.
4. **Update Docs**: When modifying schemas, API routes, or engine adapters, update the corresponding guides in [docs/](docs/README.md).
