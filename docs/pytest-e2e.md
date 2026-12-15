# Testing Architecture (`pytest` `9.2.0` + Opaque-Box E2E + `Vitest`)

> Multi-tier verification across white-box unit suites, Tier 5 adversarial tests, strict opaque-box E2E subprocesses, and frontend geometry tests.

## Quick Reference

| Suite | Scope | Command |
| :--- | :--- | :--- |
| Full Strict Suite | All unit + Tier 5 + E2E (0 skips allowed) | `PANELPRESS_E2E_STRICT=1 uv run pytest -v` |
| `python -O` Gate | Assert-stripped unit + Tier 5 checks | `uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py` |
| Opaque-Box E2E Only | Real `python -m panelpress` + HTTP/SSE + mock nodes | `PANELPRESS_E2E_STRICT=1 uv run pytest tests/e2e -v` |
| Lint | Python `ruff` (`E,F,W,I,B,UP`) | `uv run ruff check src tests` |
| Frontend Checks | TypeScript + Vitest + Vite production build | `npm --prefix frontend run typecheck && npm --prefix frontend test && npm --prefix frontend run build` |

## Architecture & Guarantees

- **Unit & Integration Tests (`tests/test_*.py`)**:
  - `test_core_store.py`: Config deep merge, `studio.local.yaml` isolation, atomic concurrent writes, path traversal rejection, SSE replay, clean-room OSS hygiene & font audit.
  - `test_drawthings_grpc.py`: Proto3/FlatBuffers/CCV codecs, CAS dedup, Directive 5 tensor encoding, per-host `_GRPC_ENDPOINT_CACHE` invalidation, GPU mutex, stall watchdog.
  - `test_koma_compositor.py`: All 10 B5 templates (`1280x1816`), collision avoidance, covers, 300 DPI PDF, `512x512` audit crop.
  - `test_tiiny_adapter.py` & `test_protected_node_gate.py`: Circuit breaker, reentrant art-mode lock, 7 headroom checks, human-only `/approval` HTTP `403`, `<50ms` revocation abort, `<100px` mask HTTP `422`.
  - `test_tier5_adversarial.py`: Concurrency, rollback, validation edge cases, and regression coverage.
- **Opaque-Box E2E Suite (`tests/e2e/`)**:
  - Zero `panelpress.*` imports; spawns ephemeral `python -m panelpress` CLI servers bound to `127.0.0.1:<free_port>` with isolated temp configs and local mock servers (`MockHeadroomServer`, `MockWriterServer`, `MockTiinyServer`, `MockDrawThingsGrpcServer`).
  - Covers Tiers 1–4 (`138` tests).
- **Frontend Unit Tests (`frontend/src/utils/geometry.test.ts`)**:
  - Covers `align64`, `clampNormRect`, `rectsIntersect`, `getEyeBands`, default lettering placement, and `countActiveMaskPixels` (`> 127` alpha threshold).

## Gotchas

- Never use `assert` statements for runtime request/data validation that must survive `python -O`; always raise explicit domain exceptions (`ValueError`, `MaskValidationError`, `ApprovalRequiredError`).

## Links

- pytest docs: https://docs.pytest.org/
- Vitest docs: https://vitest.dev/
