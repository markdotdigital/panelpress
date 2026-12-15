# PanelPress Opaque-Box E2E Test Suite (`tests/e2e/`)

This directory contains the requirement-driven, **strictly opaque-box** end-to-end test suite for PanelPress Wave 1 (Slices 1 & 2).

## Design Guarantees
- **Zero internal imports:** Tests never import `panelpress.*` modules. All interactions go through:
  - Ephemeral `python -m panelpress` CLI subprocesses bound to `127.0.0.1:<free_port>`
  - Isolated temporary workspaces (`studio.yaml`, `studio.local.yaml`, `projects/`)
  - Real HTTP REST calls (`httpx.Client`) and real TCP SSE streams (`Last-Event-ID`)
  - Ephemeral `127.0.0.1` mock servers (`MockHeadroomServer`, `MockWriterServer`, `MockTiinyServer`, `MockDrawThingsGrpcServer`)
  - On-disk binary/JSON/Pillow/PDF inspection
- **Pre-M5 vs. M5 Strict Gating:**
  - During parallel development (before M2/M3 routers are merged), `require_endpoint(method, path)` queries `GET /openapi.json` and skips unmounted M2/M3 routes cleanly, while failing loudly if any mounted route returns `404`/`500`.
  - Setting `PANELPRESS_E2E_STRICT=1` fails immediately if any Wave 1 route is unmounted (enforcing 0 skips for M5 final validation).

## Running the Suite

```bash
# Standard run (pre-M5 skips unmounted M2/M3 routes; full M1 runs)
uv run pytest tests/e2e -v

# M5 Strict Gate (0 skips allowed; fails if any Wave 1 route is unmounted)
PANELPRESS_E2E_STRICT=1 uv run pytest tests/e2e -v

# Run by Tier
uv run pytest tests/e2e -m tier1 -v
uv run pytest tests/e2e -m tier2 -v
uv run pytest tests/e2e -m tier3 -v
uv run pytest tests/e2e -m tier4 -v
```

## Coverage Matrix (138 Tests)
- `test_e2e_tier1.py`: **58** primary happy-path tests across Areas A1–A11
- `test_e2e_tier2.py`: **60** boundary, error, and adversarial corner-case tests across Areas A1–A11
- `test_e2e_tier3.py`: **14** cross-feature pairwise combination tests
- `test_e2e_tier4.py`: **6** full end-to-end real-world workflows (`WF1`–`WF6`)
