# Docker & Side-by-Side Deployment

> Container packaging (`python:3.12-slim`, zero Node.js at runtime) and layered `studio.yaml` / `studio.local.yaml` operations.

## Configuration

**Files**: `Dockerfile`, `docker-compose.yml`, `studio.yaml`, `studio.local.yaml` (gitignored)

- `Dockerfile` copies `pyproject.toml`, `studio.yaml`, `fonts/`, `scripts/`, and `src/` (including pre-built `src/panelpress/static/`), installs via `pip install --no-cache-dir .`, and runs `panelpress --host 0.0.0.0 --port 8090`.
- `docker-compose.yml` publishes `8090:8090` (compatible with macOS, Windows, and Linux) and mounts `./projects:/app/projects` and `./config:/app/config:rw`.
- **Optional Linux host networking + Tailscale peer discovery**: if you connect to LAN/mesh peers via host mDNS or Tailscale on Linux, add an override (`docker-compose.override.yml`) with `network_mode: host` and `/var/run/tailscale:/run/tailscale:ro`.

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
| `PANELPRESS_PORT` / `TIINYAPP_PORT` | HTTP listen port (`PANELPRESS_PORT` wins) | `8090` |
| `PANELPRESS_PROJECTS_DIR` | Root directory for project folders | `/app/projects` |
| `FARM_DATA_DIR` / `TIINY_DATA_DIR` | Fallback persistent data directory (`<dir>/projects` & `<dir>/studio.local.yaml`) | _(unset)_ |
| `PANELPRESS_CONFIG` | Base read-only YAML config | `/app/studio.yaml` |
| `PANELPRESS_LOCAL_CONFIG` | Writable runtime overrides (`Add Engine` drawer) | `/app/config/studio.local.yaml` |
| `PANELPRESS_TIINY_ENDPOINT` / `TIINY_BASE` / `TIINY_HOST` | Auto-registers a runtime `tiiny-pocket` engine when no `tiiny_ai` engine is configured | _(unset)_ |
| `PANELPRESS_TIINY_CALLER` | Caller identifier header sent to Tiiny nodes | `panelpress` |
| `TIINY_API_KEY` / `TIINY_KEY` | Bearer token fallback for Tiiny endpoints | `local` |
