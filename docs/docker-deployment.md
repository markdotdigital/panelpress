# Docker & Side-by-Side Deployment

> Container packaging (`python:3.12-slim`, zero Node.js at runtime) and layered `studio.yaml` / `studio.local.yaml` operations.

## Configuration

**Files**: `Dockerfile`, `docker-compose.yml`, `studio.yaml`, `studio.local.yaml` (gitignored)

- `Dockerfile` copies `pyproject.toml`, `studio.yaml`, `fonts/`, `scripts/`, and `src/` (including pre-built `src/panelpress/static/`), installs via `pip install --no-cache-dir .`, and runs `panelpress --host 0.0.0.0 --port 8090`.
- `docker-compose.yml` uses `network_mode: host`, mounts `./projects:/app/projects`, `./config:/app/config:rw`, and `/var/run/tailscale:/run/tailscale:ro` (optional read-only socket for Tailscale peer discovery).

## Common Operations

### Local Development (Zero-GPU Blueprint Mode)

```bash
uv sync --dev
uv run panelpress --host 127.0.0.1 --port 8090
```

### Build & Run with Docker Compose

```bash
npm --prefix frontend run build
docker compose up -d --build
```

### Verify Runtime Health & Zero Node.js Footprint

```bash
curl -fsS http://127.0.0.1:8090/api/health
docker run --rm --entrypoint sh panelpress:latest -c '! command -v node'
```

## Environment Variables

| Variable | Purpose | Default (`Dockerfile`) |
| :--- | :--- | :--- |
| `PANELPRESS_HOST` | Bind interface | `0.0.0.0` |
| `PANELPRESS_PORT` | HTTP listen port | `8090` |
| `PANELPRESS_PROJECTS_DIR` | Root directory for project folders | `/app/projects` |
| `PANELPRESS_CONFIG` | Base read-only YAML config | `/app/studio.yaml` |
| `PANELPRESS_LOCAL_CONFIG` | Writable runtime overrides (`Add Engine` drawer) | `/app/config/studio.local.yaml` |
| `PANELPRESS_TIINY_CALLER` | Caller identifier header sent to Tiiny nodes | `panelpress` |
| `TIINY_API_KEY` | Bearer token fallback for Tiiny endpoints | `local` |
