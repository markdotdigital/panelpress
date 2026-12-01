# Engineering & Contributor Discipline (`AGENTS.md`)

All contributors and coding agents working in this repository must uphold these invariants:

## 1. Clean-Room Open-Source Hygiene
- Never commit personal machine hostnames, private mesh IPs (`100.x.y.z`), credentials, or local environment endpoints anywhere in source, tests, workflows, or docs (`studio.local.yaml` is gitignored for local overrides).
- Bundle only permissive open-source fonts (SIL OFL 1.1 and Apache-2.0) with full license notices (`fonts/OFL.txt`, `fonts/APACHE-2.0.txt`, `fonts/NOTICE`).
- Keep the runtime container (`Dockerfile`) free of Node.js; `frontend/` compiles to static assets under `src/panelpress/static/`.

## 2. Fail-Fast Tensor & Mask Invariants (Directive 5)
- Inpaint requests (`POST /api/projects/{slug}/slots/{slot_id}/inpaint`) MUST validate mask dimensions (`>= 64x64`, 64px-aligned unless `auto_align=True`) and active pixel count (`>= 100` pixels with alpha/luma `> 127`) **before** checking Protected Node approvals or touching GPU/NPU queues.
- Never silently pass empty or malformed masks to inference adapters; fail fast with HTTP `422`.
- Never use `assert` statements for input validation that must remain enforced under `python -O`; raise explicit domain exceptions (`MaskValidationError`, `ValueError`, etc.).

## 3. Protected Node Human-Only Security Boundary
- `POST/DELETE /api/engines/{engine_id}/approval` is strictly human-only. Any caller identifying as an autonomous/tool/agent source (`from_tool=True`, `human_confirmed=False`, agent `source` tokens, or `X-Agent-Caller` / `X-Tool-Caller` headers) MUST receive HTTP `403`.
- All 7 headroom checks in `ProtectedNodeGate` (`src/panelpress/approval_gate.py`) fail closed when unconfigured or unreachable.
- Approval revocation (`DELETE /api/engines/{id}/approval`) must signal cancellation events and abort in-flight adapter streams immediately (`< 50ms`).

## 4. Print & Canvas Geometry Invariants
- Canonical Koma-Wari pages render at `1280x1816` RGB without aspect-ratio distortion (`ImageOps.fit` with `LANCZOS` and `crop_center`).
- `512x512` audit crops must extract 100% native-resolution pixels and reject source panels smaller than `512x512`.
- Tankobon PDF exports must write `resolution=300.0` DPI.
- Balloon, caption, and SFX positions are persisted in normalized `[0.0, 1.0]` slot coordinates so lettering stays intact across template switches.

## 5. Required Verification Gates Before Merging
Every change must pass all checks below:
- `uv run ruff check src tests`
- `PANELPRESS_E2E_STRICT=1 uv run pytest -v` (zero skips allowed)
- `uv run python -O -m pytest tests/test_core_store.py tests/test_koma_compositor.py tests/test_drawthings_grpc.py tests/test_tiiny_adapter.py tests/test_protected_node_gate.py tests/test_tier5_adversarial.py`
- `npm --prefix frontend run typecheck && npm --prefix frontend test && npm --prefix frontend run build`
