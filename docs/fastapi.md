# FastAPI v0.165.0 + Uvicorn v0.55.0

> HTTP API layer, Server-Sent Events (SSE) bus, and static SPA server for PanelPress.

## Key APIs and Patterns

### App Factory & Router Composition

`create_app` (`src/panelpress/app.py`) wires `ConfigManager`, `ProjectStore`, `SSEBus`, and `EngineRegistry` into `app.state`, mounts core and optional routers, and attaches the compiled React SPA from `src/panelpress/static/`.

```python
app = create_app(
    config_path=args.config,
    local_config_path=args.local_config,
    projects_dir=args.projects_dir,
)
```

Router breakdown:
- `src/panelpress/api/health.py`: `GET /api/health` (service readiness, Koma template metadata, optional `?probe=true` engine checks).
- `src/panelpress/api/engines.py`: `GET/POST /api/engines`, `PATCH/DELETE /api/engines/{engine_id}`, `POST .../probe`, `POST .../reset-wedged`, `POST/DELETE .../approval`.
- `src/panelpress/api/projects.py`: `GET/POST /api/projects`, `GET/PATCH /api/projects/{slug}`, page CRUD (`POST/PATCH/DELETE /api/projects/{slug}/pages/{n}`), `POST .../slots/{slot_id}/lock`, `GET .../stream` (SSE), `GET .../files/{rel_path:path}`, `POST .../director/chat`.
- `src/panelpress/api/pages_export.py`: `POST .../pages/{n}/composite`, `POST .../slots/{slot_id}/crop`, `POST .../export/pdf`, `POST .../export/continuity`.
- `src/panelpress/api/slots_render.py`: `POST .../slots/{slot_id}/render`, `POST .../slots/{slot_id}/inpaint`.

### Per-Project SSE Event Bus with Replay

`SSEBus` (`src/panelpress/sse.py`) maintains a thread-safe and async-safe 500-event ring buffer per project slug (`ProjectSSEChannel`), assigning strictly monotonic integer IDs and replaying events with `id > last_event_id` on reconnect (`Last-Event-ID` header or `?last_event_id=` query parameter).

Supported event types: `render.signpost`, `render.preview`, `render.completed`, `render.failed`, `page.composited`, `engine.approval_required`, `engine.status`, `showrunner.thought`, `showrunner.token`, `showrunner.tool_call`, `showrunner.plan_proposed`.

### Non-Finite Float & Validation Error Sanitization

`src/panelpress/app.py` registers exception handlers for both `RequestValidationError` and `ValidationError`, routing through `validation_error_detail` (`src/panelpress/json_utils.py`) so `NaN` or `Inf` values inside malformed requests never crash `JSONResponse` serialization.

### Safe Static & Project File Serving

- SPA fallback (`GET /{full_path:path}`) explicitly rejects `/api` and `/api/...` paths with `404` before checking `STATIC_DIR` via `resolve_safe_repo_path`.
- Project files (`GET /api/projects/{slug}/files/{rel_path:path}`) resolve strictly inside the project root and set `Cache-Control: no-store`.

## Configuration

**File**: `src/panelpress/cli.py`

CLI flags (`--host`, `--port`, `--config`, `--local-config`, `--projects-dir`, `--reload`) override environment variables (`PANELPRESS_*`), which override `studio.local.yaml` and `studio.yaml`.

## Common Pitfalls

- **Router Prefix Differences**: `pages_export.py` defines full `/api/...` paths on routes while `slots_render.py` uses `APIRouter(prefix="/api")`. Check route decorators before adding endpoints.
- **Sync Endpoints vs Thread Locks**: Render/composite endpoints use synchronous FastAPI handlers running in AnyIO worker threads; `SSEBus.publish` uses `loop.call_soon_threadsafe` to bridge safely onto active asyncio SSE subscriber queues.
- **SPA Routing Masking API 404s**: Never remove the `full_path.startswith("api/")` guard in `serve_spa_fallback`, or missing API routes will return `index.html`.

## Links

- Official docs: https://fastapi.tiangolo.com/
- Uvicorn docs: https://www.uvicorn.org/
