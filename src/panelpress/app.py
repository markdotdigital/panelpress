"""FastAPI application factory for PanelPress."""

from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from panelpress import __version__
from panelpress.adapters.registry import EngineRegistry
from panelpress.api import engines, health, projects
from panelpress.config import ConfigManager
from panelpress.project_store import ProjectStore, resolve_safe_repo_path
from panelpress.sse import SSEBus

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _sanitize_for_json(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, dict):
        return {k: _sanitize_for_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_for_json(v) for v in val]
    return val


def create_app(
    config_path: str | Path | None = None,
    local_config_path: str | Path | None = None,
    projects_dir: str | Path | None = None,
) -> FastAPI:
    config_manager = ConfigManager(
        config_path=config_path,
        local_config_path=local_config_path,
        projects_dir_override=projects_dir,
    )
    cfg = config_manager.load()

    project_store = ProjectStore(cfg.server.projects_dir)
    sse_bus = SSEBus()
    engine_registry = EngineRegistry()

    app = FastAPI(
        title="PanelPress",
        version=__version__,
        description="Mobile-first, OSS-clean comic & manga production studio",
    )
    app.state.config_manager = config_manager
    app.state.project_store = project_store
    app.state.sse_bus = sse_bus
    app.state.engine_registry = engine_registry

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        encoded = jsonable_encoder(
            exc.errors(),
            custom_encoder={float: lambda v: v if math.isfinite(v) else str(v)},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": _sanitize_for_json(encoded)},
        )

    app.include_router(health.router)
    app.include_router(engines.router)
    app.include_router(projects.router)

    # Optional M2 & M3 extension routers
    for optional_mod in ("panelpress.api.pages_export", "panelpress.api.slots_render"):
        if importlib.util.find_spec(optional_mod) is not None:
            mod = importlib.import_module(optional_mod)
            if hasattr(mod, "router"):
                app.include_router(mod.router)

    assets_dir = STATIC_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="static-assets")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Static frontend bundle not found",
            )
        return FileResponse(index_path)

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
        if STATIC_DIR.is_dir() and full_path:
            candidate = resolve_safe_repo_path(full_path, STATIC_DIR)
            if candidate is not None and candidate.is_file():
                return FileResponse(candidate)
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Static frontend bundle not found",
            )
        return FileResponse(index_path)

    return app
