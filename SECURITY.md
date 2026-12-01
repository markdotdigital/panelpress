# Security Policy

## Reporting a Vulnerability

If you discover a security issue in PanelPress, please do **not** open a public issue with exploit details. Instead, report it privately via GitHub Security Advisories or direct maintainer contact with:
- A clear description of the vulnerability and affected component
- Steps or a minimal proof-of-concept to reproduce
- Potential impact

## Built-In Security Boundaries

PanelPress enforces the following defense-in-depth guarantees:

1. **Protected Node Human-Only Approval Gate (`src/panelpress/approval_gate.py`)**:
   - `POST/DELETE /api/engines/{engine_id}/approval` rejects autonomous, agent, or tool callers (`source`, `from_tool=True`, `human_confirmed=False`, `X-Agent-Caller`, `X-Tool-Caller`) with HTTP `403`.
   - Operational headroom checks fail closed when `headroom_url` is unreachable or misconfigured.
   - Revoking an approval aborts active inference streams immediately (`< 50ms`).
2. **Path Traversal & Slug Isolation (`src/panelpress/project_store.py`)**:
   - Project slugs are strictly validated against `^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$`.
   - File serving (`/api/projects/{slug}/files/...`) and SPA fallback paths resolve through `resolve_safe_repo_path`, rejecting directory escapes and external symlinks.
3. **Secret & Config Isolation**:
   - Runtime credentials are referenced indirectly by environment variable name (`secret_env`, `api_key_env`), never stored in `studio.yaml`.
   - Machine-specific endpoints live in gitignored `studio.local.yaml`.
4. **Minimal Container Attack Surface**:
   - The production `Dockerfile` uses `python:3.12-slim` with zero Node.js runtime dependencies.
